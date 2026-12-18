//! Token generation on the ET-SoC-1 with the single-token decoding operators
//! of et-llm (the `decode-rs` kernel image of `et-llm-k-rs`).
//!
//! [`DeviceModel::upload`] converts the weights of a [`ReferenceModel`] to f16
//! and places them in device DRAM, then evaluates one sequence a token at a
//! time, with its key/value cache held on the device. Each layer is the launch
//! sequence of [`et_llm::decode`]:
//!
//! ```text
//! RMS_NORM     x -> h               attention norm
//! MATVEC_F16   h -> qkv  (+ bias)   concatenated Q, K, V rows
//! ROPE_APPEND  qkv -> caches        rotates q in place, appends k and v
//! ATTENTION    q, caches -> a       grouped-query, positions 0 ..= t
//! MATVEC_F16   a -> x    (+ x)      output projection and residual
//! RMS_NORM     x -> h               feed-forward norm
//! MATVEC_F16   h -> gate_up         concatenated gate and up rows
//! SWIGLU       gate_up -> g
//! MATVEC_F16   g -> x    (+ x)      down projection and residual
//! ```
//!
//! after which the final normalisation and the output projection give the
//! logits, which are read back to the host. The embedding of each token is
//! converted on the host and written to `x`.
//!
//! # Precision
//!
//! The weights of the matrix-vector products are rounded to f16, subnormal
//! results being flushed to zero; activations, norm weights, biases and the
//! cache are f32. The host reference with
//! [`WeightRounding::F16`](crate::reference::WeightRounding::F16) rounds the
//! weights identically, so that the two differ only in the order of
//! accumulation and in the evaluation of the exponential function.
//!
//! # Memory
//!
//! Every weight is placed in one region of device DRAM, which is evicted from
//! the device caches once after upload: the operators read weights without
//! invalidating them. The caches, the activations and the attention workspace
//! are allocated after it. The allocator of [`Device`] does not free, so a
//! model occupies its memory for the lifetime of the device handle.

use std::fmt;

use et_llm::abi::{DECODE_BLOCK, f16_matrix_bytes};
use et_llm::decode::{
    DecodeAttentionBuffers, DecodeLauncher, HeadShape, RopeAppendBuffers, RopeStyle,
    pack_f16_matrix, rope_table,
};
use et_soc1::transport::Transport;
use et_soc1::{Device, DeviceBuffer, DeviceRegion, LaunchResult, LoadedKernel};
use rayon::prelude::*;

use crate::reference::{self, ReferenceError, ReferenceModel};
use crate::weights::{Matrix, ModelWeights};

/// Alignment of each tensor within the weight region: one cache line.
const TENSOR_ALIGNMENT: u64 = 64;

/// Rows of a weight matrix converted and written per upload.
const UPLOAD_ROWS: usize = 4096;

/// Failure to place a model on the device or to evaluate a token there.
#[derive(Debug)]
pub enum DeviceError {
    /// The driver, a launch or an argument check of et-llm failed.
    Device(et_soc1::Error),
    /// The host side of the model failed, as for a token outside the
    /// vocabulary.
    Reference(ReferenceError),
    /// The model has a shape that the decoding operators do not support.
    Unsupported(String),
    /// The key/value cache is full.
    ContextFull(usize),
}

impl fmt::Display for DeviceError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Device(error) => write!(formatter, "device: {error}"),
            Self::Reference(error) => write!(formatter, "{error}"),
            Self::Unsupported(feature) => {
                write!(formatter, "not supported on the device: {feature}")
            }
            Self::ContextFull(capacity) => {
                write!(formatter, "the context of {capacity} tokens is full")
            }
        }
    }
}

impl std::error::Error for DeviceError {}

impl From<et_soc1::Error> for DeviceError {
    fn from(error: et_soc1::Error) -> Self {
        Self::Device(error)
    }
}

impl From<ReferenceError> for DeviceError {
    fn from(error: ReferenceError) -> Self {
        Self::Reference(error)
    }
}

/// The operators of a decoding step, for the accounting of device cycles.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Operator {
    RmsNorm,
    MatvecF16,
    RopeAppend,
    Attention,
    Swiglu,
}

impl Operator {
    /// Every operator, in the order of [`LaunchProfile::totals`].
    pub const ALL: [Operator; 5] = [
        Operator::RmsNorm,
        Operator::MatvecF16,
        Operator::RopeAppend,
        Operator::Attention,
        Operator::Swiglu,
    ];

    /// Name of the operator as the kernel image documents it.
    pub fn name(self) -> &'static str {
        match self {
            Operator::RmsNorm => "RMS_NORM",
            Operator::MatvecF16 => "MATVEC_F16",
            Operator::RopeAppend => "ROPE_APPEND",
            Operator::Attention => "ATTENTION",
            Operator::Swiglu => "SWIGLU",
        }
    }

    fn index(self) -> usize {
        self as usize
    }
}

/// Launches and device execution cycles of one operator.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct OperatorTotal {
    pub launches: u64,
    /// Sum of the execution cycles reported by the device for each launch.
    pub cycles: u64,
}

/// Device cycles spent in each operator since the profile was last cleared.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct LaunchProfile {
    /// Totals indexed as [`Operator::ALL`].
    pub totals: [OperatorTotal; 5],
}

impl LaunchProfile {
    /// Totals of `operator`.
    pub fn total(&self, operator: Operator) -> OperatorTotal {
        self.totals[operator.index()]
    }

    /// Launches of every operator.
    pub fn launches(&self) -> u64 {
        self.totals.iter().map(|total| total.launches).sum()
    }

    /// Execution cycles of every operator.
    pub fn cycles(&self) -> u64 {
        self.totals.iter().map(|total| total.cycles).sum()
    }

    fn record(&mut self, operator: Operator, result: LaunchResult) {
        let total = &mut self.totals[operator.index()];
        total.launches += 1;
        total.cycles += result.timing.execute_dur;
    }
}

/// Device addresses of the weights and the cache of one layer.
#[derive(Clone, Copy, Debug)]
struct DeviceLayer {
    attention_norm: u64,
    /// Packed f16 rows of Q, K and V, in that order.
    qkv: u64,
    /// Concatenated Q, K and V biases, zero where a bias is absent.
    qkv_bias: Option<u64>,
    attention_output: u64,
    feed_forward_norm: u64,
    /// Packed f16 rows of the gate and then the up projection.
    gate_up: u64,
    down: u64,
    key_cache: u64,
    value_cache: u64,
}

impl DeviceLayer {
    /// The layer with every weight offset increased by `base`.
    fn rebased(self, base: u64) -> Self {
        Self {
            attention_norm: base + self.attention_norm,
            qkv: base + self.qkv,
            qkv_bias: self.qkv_bias.map(|offset| base + offset),
            attention_output: base + self.attention_output,
            feed_forward_norm: base + self.feed_forward_norm,
            gate_up: base + self.gate_up,
            down: base + self.down,
            ..self
        }
    }
}

/// Offsets of tensors within the weight region, each aligned to
/// [`TENSOR_ALIGNMENT`].
#[derive(Default)]
struct WeightLayout {
    bytes: u64,
}

impl WeightLayout {
    fn reserve(&mut self, bytes: u64) -> u64 {
        let offset = self.bytes;
        self.bytes = (offset + bytes).next_multiple_of(TENSOR_ALIGNMENT);
        offset
    }

    fn reserve_vector(&mut self, length: usize) -> u64 {
        self.reserve(length as u64 * 4)
    }

    fn reserve_matrix(&mut self, rows: usize, cols: usize) -> u64 {
        self.reserve(f16_matrix_bytes(rows as u32, cols as u32))
    }
}

/// Activation buffers shared by every layer.
struct Activations {
    /// The residual stream `x`.
    residual: DeviceBuffer<f32>,
    /// The normalised residual `h`.
    normalised: DeviceBuffer<f32>,
    qkv: DeviceBuffer<f32>,
    /// Attention output `a`, one row of `head_dim` per query head.
    attention: DeviceBuffer<f32>,
    gate_up: DeviceBuffer<f32>,
    /// SwiGLU output `g`.
    gated: DeviceBuffer<f32>,
    logits: DeviceBuffer<f32>,
    workspace: DeviceRegion,
}

/// A model placed on the device, together with the key/value cache of one
/// sequence.
pub struct DeviceModel<'a, Tr: Transport> {
    reference: &'a ReferenceModel,
    device: &'a Device<Tr>,
    launcher: DecodeLauncher<'a, Tr>,
    shape: HeadShape,
    rope_style: RopeStyle,
    rotated_dimensions: u32,
    rope_table: DeviceRegion,
    layers: Vec<DeviceLayer>,
    output_norm: u64,
    output: u64,
    activations: Activations,
    embedding_length: u32,
    qkv_length: u32,
    attention_length: u32,
    feed_forward_length: u32,
    vocabulary_size: u32,
    epsilon: f32,
    scale: f32,
    weight_bytes: u64,
    capacity: usize,
    position: usize,
    embedding: Vec<f32>,
    logits: Vec<f32>,
    profile: LaunchProfile,
}

/// Returns `value` as a u32 if it is a nonzero multiple of [`DECODE_BLOCK`].
fn whole_blocks(name: &str, value: usize) -> Result<u32, DeviceError> {
    u32::try_from(value)
        .ok()
        .filter(|&value| value != 0 && value.is_multiple_of(DECODE_BLOCK))
        .ok_or_else(|| {
            DeviceError::Unsupported(format!(
                "{name} {value} is not a nonzero multiple of {DECODE_BLOCK}"
            ))
        })
}

/// Converts the rows of `matrices`, which share one column count, to the f16
/// layout of the decoding operators and writes them consecutively from
/// `address`. Each matrix has a multiple of [`DECODE_BLOCK`] rows, so that
/// the concatenation of the packed matrices is the packed concatenation.
fn upload_f16_rows<Tr: Transport>(
    device: &Device<Tr>,
    weights: &ModelWeights,
    matrices: &[&Matrix],
    address: u64,
) -> Result<(), DeviceError> {
    let block = DECODE_BLOCK as usize;
    let cols = matrices[0].input_length;
    let mut rows_written = 0;
    for matrix in matrices {
        debug_assert_eq!(matrix.input_length, cols);
        debug_assert!(matrix.output_length.is_multiple_of(block));
        for first_row in (0..matrix.output_length).step_by(UPLOAD_ROWS) {
            let end_row = (first_row + UPLOAD_ROWS).min(matrix.output_length);
            let group_rows: Vec<usize> = (first_row..end_row).step_by(block).collect();
            let groups = group_rows
                .into_par_iter()
                .map(|group_row| {
                    let mut values = vec![0.0_f32; block * cols];
                    for (offset, row_values) in values.chunks_exact_mut(cols).enumerate() {
                        matrix.dequantise_row(weights, group_row + offset, row_values);
                    }
                    pack_f16_matrix(DECODE_BLOCK, cols as u32, &values)
                })
                .collect::<Result<Vec<Vec<u32>>, _>>()?;
            let destination =
                address + f16_matrix_bytes((rows_written + first_row) as u32, cols as u32);
            device.upload_slice(&groups.concat(), destination)?;
        }
        rows_written += matrix.output_length;
    }
    Ok(())
}

impl<'a, Tr: Transport> DeviceModel<'a, Tr> {
    /// Places the weights of `reference` on `device` and allocates a cache
    /// of `capacity` positions (rounded up to a multiple of [`DECODE_BLOCK`]
    /// on the device). `kernel` is the loaded `decode-rs` image, whose
    /// operators run on shires `0 .. n_shires`.
    ///
    /// The weights are converted on the host, in parallel; the model's
    /// [`WeightRounding`](crate::reference::WeightRounding) does not affect
    /// the conversion.
    ///
    /// # Errors
    ///
    /// [`DeviceError::Unsupported`] when the key and value lengths differ or
    /// a dimension of the model is not a multiple of [`DECODE_BLOCK`];
    /// [`DeviceError::Device`] for allocation, transfer and launch failures.
    pub fn upload(
        reference: &'a ReferenceModel,
        device: &'a Device<Tr>,
        kernel: &'a LoadedKernel,
        n_shires: u32,
        capacity: usize,
    ) -> Result<Self, DeviceError> {
        let launcher = DecodeLauncher::new(device, kernel, n_shires)?;
        let config = reference.config();
        let layers = reference.layers();
        let first_layer = layers
            .first()
            .ok_or_else(|| DeviceError::Unsupported("a model without layers".to_owned()))?;
        if config.key_length != config.value_length {
            return Err(DeviceError::Unsupported(format!(
                "key length {} differs from value length {}",
                config.key_length, config.value_length
            )));
        }
        if config.kv_head_count == 0 || !config.head_count.is_multiple_of(config.kv_head_count) {
            return Err(DeviceError::Unsupported(format!(
                "{} query heads over {} key/value heads",
                config.head_count, config.kv_head_count
            )));
        }
        let embedding_length = whole_blocks("embedding length", config.embedding_length as usize)?;
        let head_dim = whole_blocks("head dimension", config.key_length as usize)?;
        let feed_forward_length =
            whole_blocks("feed-forward length", first_layer.gate.output_length)?;
        let vocabulary_size = whole_blocks("vocabulary size", reference.vocabulary_size())?;
        if layers
            .iter()
            .any(|layer| layer.gate.output_length != feed_forward_length as usize)
        {
            return Err(DeviceError::Unsupported(
                "feed-forward lengths that differ between layers".to_owned(),
            ));
        }
        if capacity == 0 {
            return Err(DeviceError::Unsupported("a context of 0 tokens".to_owned()));
        }
        let context = whole_blocks("context", capacity.next_multiple_of(DECODE_BLOCK as usize))?;
        let shape = HeadShape {
            query_heads: config.head_count as u32,
            kv_heads: config.kv_head_count as u32,
            head_dim,
            context,
        };
        let qkv_length = shape.qkv_elements() as u32;
        let attention_length = shape.query_elements() as u32;
        let rope = reference.rope();
        let rope_style = match rope.style {
            reference::RopeStyle::Interleaved => RopeStyle::Interleaved,
            reference::RopeStyle::Halves => RopeStyle::Halves,
        };
        let rotated_dimensions = rope.rotated_dimensions as u32;

        // Lay out every weight in one region.
        let e = embedding_length as usize;
        let f = feed_forward_length as usize;
        let mut layout = WeightLayout::default();
        let rope_values = rope_table(&rope.inverse_frequencies, context);
        let rope_offset = layout.reserve_vector(rope_values.len());
        let output_norm_offset = layout.reserve_vector(e);
        let output_offset = layout.reserve_matrix(vocabulary_size as usize, e);
        let has_bias = |layer: &reference::Layer| {
            layer.query_bias.is_some() || layer.key_bias.is_some() || layer.value_bias.is_some()
        };
        let layer_offsets: Vec<DeviceLayer> = layers
            .iter()
            .map(|layer| DeviceLayer {
                attention_norm: layout.reserve_vector(e),
                qkv: layout.reserve_matrix(qkv_length as usize, e),
                qkv_bias: has_bias(layer).then(|| layout.reserve_vector(qkv_length as usize)),
                attention_output: layout.reserve_matrix(e, attention_length as usize),
                feed_forward_norm: layout.reserve_vector(e),
                gate_up: layout.reserve_matrix(2 * f, e),
                down: layout.reserve_matrix(e, f),
                key_cache: 0,
                value_cache: 0,
            })
            .collect();
        let weight_region = device.alloc(layout.bytes)?;
        let base = weight_region.addr;

        // Convert and write the weights.
        let weights = reference.weights();
        device.upload_slice(&rope_values, base + rope_offset)?;
        device.upload_slice(reference.output_norm(), base + output_norm_offset)?;
        upload_f16_rows(device, weights, &[reference.output()], base + output_offset)?;
        let mut device_layers = Vec::with_capacity(layers.len());
        for (layer, offsets) in layers.iter().zip(&layer_offsets) {
            let mut placed = offsets.rebased(base);
            device.upload_slice(&layer.attention_norm, placed.attention_norm)?;
            upload_f16_rows(
                device,
                weights,
                &[&layer.query, &layer.key, &layer.value],
                placed.qkv,
            )?;
            if let Some(address) = placed.qkv_bias {
                let mut bias = Vec::with_capacity(qkv_length as usize);
                for (vector, length) in [
                    (&layer.query_bias, layer.query.output_length),
                    (&layer.key_bias, layer.key.output_length),
                    (&layer.value_bias, layer.value.output_length),
                ] {
                    match vector {
                        Some(values) => bias.extend_from_slice(values),
                        None => bias.resize(bias.len() + length, 0.0),
                    }
                }
                device.upload_slice(&bias, address)?;
            }
            upload_f16_rows(
                device,
                weights,
                &[&layer.attention_output],
                placed.attention_output,
            )?;
            device.upload_slice(&layer.feed_forward_norm, placed.feed_forward_norm)?;
            upload_f16_rows(device, weights, &[&layer.gate, &layer.up], placed.gate_up)?;
            upload_f16_rows(device, weights, &[&layer.down], placed.down)?;
            placed.key_cache = device.alloc(shape.cache_bytes())?.addr;
            placed.value_cache = device.alloc(shape.cache_bytes())?.addr;
            device_layers.push(placed);
        }
        launcher.evict(weight_region.addr, layout.bytes)?;

        let activations = Activations {
            residual: device.alloc_array(e)?,
            normalised: device.alloc_array(e)?,
            qkv: device.alloc_array(qkv_length as usize)?,
            attention: device.alloc_array(attention_length as usize)?,
            gate_up: device.alloc_array(2 * f)?,
            gated: device.alloc_array(f)?,
            logits: device.alloc_array(vocabulary_size as usize)?,
            workspace: device.alloc(shape.attention_workspace_bytes())?,
        };

        Ok(Self {
            reference,
            device,
            launcher,
            shape,
            rope_style,
            rotated_dimensions,
            rope_table: DeviceRegion {
                addr: base + rope_offset,
                size: rope_values.len() as u64 * 4,
            },
            layers: device_layers,
            output_norm: base + output_norm_offset,
            output: base + output_offset,
            activations,
            embedding_length,
            qkv_length,
            attention_length,
            feed_forward_length,
            vocabulary_size,
            epsilon: reference.rms_norm_epsilon(),
            scale: 1.0 / (head_dim as f32).sqrt(),
            weight_bytes: layout.bytes,
            capacity,
            position: 0,
            embedding: vec![0.0; e],
            logits: Vec::new(),
            profile: LaunchProfile::default(),
        })
    }

    /// Bytes of device DRAM holding the weights and the rotary table.
    pub fn weight_bytes(&self) -> u64 {
        self.weight_bytes
    }

    /// Bytes of device DRAM holding the key/value cache of every layer.
    pub fn cache_bytes(&self) -> u64 {
        2 * self.shape.cache_bytes() * self.layers.len() as u64
    }

    /// Number of shires on which each operator runs.
    pub fn n_shires(&self) -> u32 {
        self.launcher.n_shires()
    }

    /// Number of positions evaluated so far.
    pub fn position(&self) -> usize {
        self.position
    }

    /// Capacity of the key/value cache, in positions.
    pub fn capacity(&self) -> usize {
        self.capacity
    }

    /// Starts a new sequence. The cache is not cleared: attention reads only
    /// the positions written since.
    pub fn reset(&mut self) {
        self.position = 0;
    }

    /// Device cycles per operator since the model was uploaded or the profile
    /// was last cleared.
    pub fn profile(&self) -> &LaunchProfile {
        &self.profile
    }

    /// Clears the cycle totals.
    pub fn clear_profile(&mut self) {
        self.profile = LaunchProfile::default();
    }

    /// Evaluates `token` at the next position, extending the cache, without
    /// computing logits.
    pub fn evaluate(&mut self, token: u32) -> Result<(), DeviceError> {
        self.advance(token)
    }

    /// Evaluates `token` at the next position and returns the logits that
    /// predict the following token.
    pub fn evaluate_with_logits(&mut self, token: u32) -> Result<&[f32], DeviceError> {
        self.advance(token)?;
        let activations = &self.activations;
        let launcher = &self.launcher;
        let profile = &mut self.profile;
        profile.record(
            Operator::RmsNorm,
            launcher.rms_norm(
                activations.residual.addr(),
                self.output_norm,
                activations.normalised.addr(),
                self.embedding_length,
                self.epsilon,
            )?,
        );
        profile.record(
            Operator::MatvecF16,
            launcher.matvec_f16(
                self.output,
                activations.normalised.addr(),
                None,
                activations.logits.addr(),
                self.vocabulary_size,
                self.embedding_length,
            )?,
        );
        self.logits = self.device.download(&activations.logits)?;
        Ok(&self.logits)
    }

    fn advance(&mut self, token: u32) -> Result<(), DeviceError> {
        if self.position >= self.capacity {
            return Err(DeviceError::ContextFull(self.capacity));
        }
        self.reference.embed(token, &mut self.embedding)?;
        let activations = &self.activations;
        self.device
            .write_buffer(&activations.residual, &self.embedding)?;
        let position = self.position as u32;
        let launcher = &self.launcher;
        let profile = &mut self.profile;
        let residual = activations.residual.addr();
        let normalised = activations.normalised.addr();
        let qkv = activations.qkv.addr();
        let attention = activations.attention.addr();
        for layer in &self.layers {
            profile.record(
                Operator::RmsNorm,
                launcher.rms_norm(
                    residual,
                    layer.attention_norm,
                    normalised,
                    self.embedding_length,
                    self.epsilon,
                )?,
            );
            profile.record(
                Operator::MatvecF16,
                launcher.matvec_f16(
                    layer.qkv,
                    normalised,
                    layer.qkv_bias,
                    qkv,
                    self.qkv_length,
                    self.embedding_length,
                )?,
            );
            profile.record(
                Operator::RopeAppend,
                launcher.rope_append(
                    &self.shape,
                    self.rope_style,
                    self.rotated_dimensions,
                    &RopeAppendBuffers {
                        qkv,
                        rope_table: self.rope_table,
                        key_cache: layer.key_cache,
                        value_cache: layer.value_cache,
                    },
                    position,
                )?,
            );
            profile.record(
                Operator::Attention,
                launcher.attention(
                    &self.shape,
                    position + 1,
                    self.scale,
                    &DecodeAttentionBuffers {
                        query: qkv,
                        key_cache: layer.key_cache,
                        value_cache: layer.value_cache,
                        output: attention,
                        workspace: activations.workspace,
                    },
                )?,
            );
            profile.record(
                Operator::MatvecF16,
                launcher.matvec_f16(
                    layer.attention_output,
                    attention,
                    Some(residual),
                    residual,
                    self.embedding_length,
                    self.attention_length,
                )?,
            );
            profile.record(
                Operator::RmsNorm,
                launcher.rms_norm(
                    residual,
                    layer.feed_forward_norm,
                    normalised,
                    self.embedding_length,
                    self.epsilon,
                )?,
            );
            profile.record(
                Operator::MatvecF16,
                launcher.matvec_f16(
                    layer.gate_up,
                    normalised,
                    None,
                    activations.gate_up.addr(),
                    2 * self.feed_forward_length,
                    self.embedding_length,
                )?,
            );
            profile.record(
                Operator::Swiglu,
                launcher.swiglu(
                    activations.gate_up.addr(),
                    activations.gated.addr(),
                    self.feed_forward_length,
                )?,
            );
            profile.record(
                Operator::MatvecF16,
                launcher.matvec_f16(
                    layer.down,
                    activations.gated.addr(),
                    Some(residual),
                    residual,
                    self.embedding_length,
                    self.feed_forward_length,
                )?,
            );
        }
        self.position += 1;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn lays_out_aligned_tensors() {
        let mut layout = WeightLayout::default();
        assert_eq!(layout.reserve_vector(3), 0);
        assert_eq!(layout.reserve_matrix(16, 16), 64);
        assert_eq!(layout.reserve_vector(16), 64 + 512);
        assert_eq!(layout.bytes, 64 + 512 + 64);
    }

    #[test]
    fn requires_whole_blocks() {
        assert_eq!(whole_blocks("x", 896).unwrap(), 896);
        assert!(matches!(
            whole_blocks("head dimension", 8),
            Err(DeviceError::Unsupported(_))
        ));
        assert!(whole_blocks("x", 0).is_err());
    }

    #[test]
    fn rebasing_moves_weights_only() {
        let layer = DeviceLayer {
            attention_norm: 0,
            qkv: 64,
            qkv_bias: Some(128),
            attention_output: 192,
            feed_forward_norm: 256,
            gate_up: 320,
            down: 384,
            key_cache: 7,
            value_cache: 9,
        };
        let placed = layer.rebased(0x1000);
        assert_eq!(placed.qkv_bias, Some(0x1080));
        assert_eq!(placed.down, 0x1000 + 384);
        assert_eq!((placed.key_cache, placed.value_cache), (7, 9));
    }
}
