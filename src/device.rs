//! Token generation on the ET-SoC-1 with the single-token decoding operators
//! of et-llm (the `decode-rs` kernel image of `et-llm-k-rs`).
//!
//! [`DeviceModel::upload`] places the weights of a [`ReferenceModel`] in
//! device DRAM, quantised matrices as stored and others converted to f16
//! (see [`MatrixStorage`]), then evaluates one sequence a token at a
//! time, with its key/value cache held on the device. The launches of each
//! token are those of an [`et_llm::decoder::Decoder`]: in every layer, RMS
//! normalisation, the QKV product, the rotary embedding with the cache
//! append, attention, the output projection with the residual, the
//! feed-forward normalisation, the gate/up product, SwiGLU and the down
//! projection with the residual; then, when logits are required, the final
//! normalisation and the output projection. The embedding of each token is
//! converted on the host and written to the residual stream, and the logits
//! are read back to the host.
//!
//! By default the operators of a token run as the phases of one program
//! ([`DecodeSchedule::Program`]), separated by device-wide barriers, rather
//! than as one launch each ([`DecodeSchedule::Launches`]); see
//! [`DeviceModel::set_schedule`].
//!
//! # Precision
//!
//! The weights of a product whose matrices share one quantised format,
//! Q8_0, Q4_K or Q6_K ([`shared_quantised_format`]), are kept in that
//! format and used exactly (the operators `MATVEC_Q8_0`, `MATVEC_Q4_K` and
//! `MATVEC_Q6_K`); the weights of every other product are rounded to f16,
//! subnormal results being flushed to zero. The query, key and value
//! matrices are products of their own in this sense: each keeps its format,
//! and consecutive matrices of one format are packed as their concatenation
//! and computed as one product, so that a layer of a Q4_K_M model whose
//! value matrix is Q6_K and whose query and key matrices are Q4_K costs two
//! products ([`et_llm::decoder::qkv_products`]). The gate and up matrices
//! form one product, as f16 when their formats differ. Activations, norm
//! weights, biases and the cache are f32. The host reference with
//! [`WeightRounding::F16ExceptQuantised`](crate::reference::WeightRounding::F16ExceptQuantised)
//! treats the weights of each product identically (and with
//! [`WeightRounding::F16`](crate::reference::WeightRounding::F16) when every
//! matrix is converted, [`MatrixStorage::F16`]), so that the two differ
//! only in the order of accumulation and in the evaluation of the
//! exponential function.
//!
//! # Memory
//!
//! Every weight is placed in one region of device DRAM, which is evicted from
//! the device caches once after upload: the operators read weights without
//! invalidating them. The caches, the activations and the attention workspace
//! are allocated after it. The allocator of [`Device`] does not free, so a
//! model occupies its memory for the lifetime of the device handle.

use std::fmt;

use et_llm::abi::DECODE_BLOCK;
use et_llm::decode::{
    DecodeLauncher, DeviceMatrix, HeadShape, LaunchProfile, MatrixFormat, MatvecSplitPolicy,
    RopeStyle, pack_f16_matrix, pack_q4_k_matrix, pack_q6_k_matrix, pack_q8_0_matrix, rope_table,
};
use et_llm::decoder::{
    DecodeSchedule, Decoder, DecoderLayer, DecoderShape, DecoderWeights, StepPhaseTotal,
};
use et_soc1::transport::Transport;
use et_soc1::{Device, DeviceRegion, LoadedKernel};
use rayon::prelude::*;

use crate::quantisation::HostFormat;
use crate::reference::{self, ReferenceError, ReferenceModel, TokenMixer};
use crate::weights::{Matrix, ModelWeights, shared_quantised_format};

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

/// Storage of the weight matrices on the device.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum MatrixStorage {
    /// The matrices of a product are kept as stored when they share one
    /// quantised format (Q8_0, Q4_K or Q6_K) in the model file
    /// ([`shared_quantised_format`]); the others are converted to f16.
    #[default]
    QuantisedWherePossible,
    /// Every matrix is converted to f16.
    F16,
}

impl MatrixStorage {
    /// The device format of the product of the concatenation of
    /// `matrices`.
    fn format(self, matrices: &[&Matrix]) -> MatrixFormat {
        match (self, shared_quantised_format(matrices)) {
            (MatrixStorage::QuantisedWherePossible, Some(HostFormat::Q8_0)) => MatrixFormat::Q8_0,
            (MatrixStorage::QuantisedWherePossible, Some(HostFormat::Q4_K)) => MatrixFormat::Q4_K,
            (MatrixStorage::QuantisedWherePossible, Some(HostFormat::Q6_K)) => MatrixFormat::Q6_K,
            _ => MatrixFormat::F16,
        }
    }
}

/// `layer` with every weight offset increased by `base`; the cache
/// addresses are unchanged.
fn rebased(layer: DecoderLayer, base: u64) -> DecoderLayer {
    DecoderLayer {
        attention_norm: base + layer.attention_norm,
        query: layer.query.offset(base),
        key: layer.key.offset(base),
        value: layer.value.offset(base),
        qkv_bias: layer.qkv_bias.map(|offset| base + offset),
        query_norm: layer.query_norm.map(|offset| base + offset),
        key_norm: layer.key_norm.map(|offset| base + offset),
        attention_output: layer.attention_output.offset(base),
        feed_forward_norm: base + layer.feed_forward_norm,
        gate_up: layer.gate_up.offset(base),
        down: layer.down.offset(base),
        ..layer
    }
}

/// Offsets of tensors within the weight region, each aligned to
/// [`TENSOR_ALIGNMENT`].
#[derive(Default)]
struct WeightLayout {
    bytes: u64,
    /// Bytes of the matrices held in a quantised format.
    quantised_bytes: u64,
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

    /// Reserves a `rows x cols` matrix in `format`; returns it at its
    /// offset.
    fn reserve_matrix(&mut self, format: MatrixFormat, rows: usize, cols: usize) -> DeviceMatrix {
        let bytes = format.matrix_bytes(rows as u32, cols as u32);
        if format != MatrixFormat::F16 {
            self.quantised_bytes += bytes;
        }
        DeviceMatrix {
            address: self.reserve(bytes),
            format,
        }
    }

    /// Reserves consecutive matrices of `cols` columns, given by their
    /// formats and rows, every maximal run of matrices of one format as one
    /// packed matrix, so that each matrix of a run begins where the packed
    /// rows of its predecessor end; returns the matrices at their offsets.
    fn reserve_runs(
        &mut self,
        matrices: &[(MatrixFormat, usize)],
        cols: usize,
    ) -> Vec<DeviceMatrix> {
        let mut placed = Vec::with_capacity(matrices.len());
        for run in matrices.chunk_by(|left, right| left.0 == right.0) {
            let format = run[0].0;
            let run_rows = run.iter().map(|&(_, rows)| rows).sum();
            let packed = self.reserve_matrix(format, run_rows, cols);
            let mut first_row = 0;
            for &(_, rows) in run {
                placed.push(packed.offset(format.matrix_bytes(first_row as u32, cols as u32)));
                first_row += rows;
            }
        }
        placed
    }
}

/// A model placed on the device, together with the key/value cache of one
/// sequence.
pub struct DeviceModel<'a, Tr: Transport> {
    reference: &'a ReferenceModel,
    device: &'a Device<Tr>,
    decoder: Decoder<'a, Tr>,
    weight_bytes: u64,
    quantised_bytes: u64,
    capacity: usize,
    position: usize,
    embedding: Vec<f32>,
    logits: Vec<f32>,
}

/// The token mixers of `layers`, if every one is an attention that the
/// decoding step evaluates: without head norms, which
/// [`DeviceModel::upload`] does not place, and without an output gate.
fn supported_attentions(
    layers: &[reference::Layer],
) -> Result<Vec<&reference::Attention>, DeviceError> {
    layers
        .iter()
        .enumerate()
        .map(|(index, layer)| match &layer.mixer {
            TokenMixer::DeltaNet(_) => Err(DeviceError::Unsupported(format!(
                "layer {index} is recurrent (Gated DeltaNet); the host evaluates this model"
            ))),
            TokenMixer::Attention(attention)
                if attention.output_gated
                    || attention.query_norm.is_some()
                    || attention.key_norm.is_some() =>
            {
                Err(DeviceError::Unsupported(format!(
                    "the attention of layer {index} has head norms or an output gate"
                )))
            }
            TokenMixer::Attention(attention) => Ok(attention),
        })
        .collect()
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

/// Writes the rows of `matrices`, which share one column count, in the
/// layout of `destination`'s format, consecutively from its address: the
/// blocks as stored, rearranged by the packing function of the format, for
/// quantised matrices of that format, or converted to f16. Each matrix has
/// a multiple of [`DECODE_BLOCK`] rows, and every layout places each group
/// of [`DECODE_BLOCK`] rows contiguously, so that the concatenation of the
/// packed matrices is the packed concatenation.
fn upload_rows<Tr: Transport>(
    device: &Device<Tr>,
    weights: &ModelWeights,
    matrices: &[&Matrix],
    destination: DeviceMatrix,
) -> Result<(), DeviceError> {
    let block = DECODE_BLOCK as usize;
    let format = destination.format;
    let cols = matrices[0].input_length;
    let mut rows_written = 0;
    for matrix in matrices {
        debug_assert_eq!(matrix.input_length, cols);
        debug_assert!(matrix.output_length.is_multiple_of(block));
        debug_assert!(
            format == MatrixFormat::F16 || shared_quantised_format(&[matrix]).is_some(),
            "{format:?} product of a {:?} matrix",
            matrix.format
        );
        for first_row in (0..matrix.output_length).step_by(UPLOAD_ROWS) {
            let end_row = (first_row + UPLOAD_ROWS).min(matrix.output_length);
            let group_rows: Vec<usize> = (first_row..end_row).step_by(block).collect();
            let groups = group_rows
                .into_par_iter()
                .map(|group_row| match format {
                    MatrixFormat::F16 => {
                        let mut values = vec![0.0_f32; block * cols];
                        for (offset, row_values) in values.chunks_exact_mut(cols).enumerate() {
                            matrix.dequantise_row(weights, group_row + offset, row_values);
                        }
                        let words = pack_f16_matrix(DECODE_BLOCK, cols as u32, &values)?;
                        Ok(words.iter().flat_map(|word| word.to_le_bytes()).collect())
                    }
                    quantised => {
                        let pack = match quantised {
                            MatrixFormat::Q8_0 => pack_q8_0_matrix,
                            MatrixFormat::Q4_K => pack_q4_k_matrix,
                            MatrixFormat::Q6_K => pack_q6_k_matrix,
                            other => {
                                unreachable!("MatrixStorage::format chooses no {other:?} matrices")
                            }
                        };
                        let tensor: Vec<u8> = (group_row..group_row + block)
                            .flat_map(|row| matrix.row(weights, row).iter().copied())
                            .collect();
                        pack(DECODE_BLOCK, cols as u32, &tensor)
                    }
                })
                .collect::<Result<Vec<Vec<u8>>, _>>()?;
            let offset = format.matrix_bytes((rows_written + first_row) as u32, cols as u32);
            device.upload_slice(&groups.concat(), destination.address + offset)?;
        }
        rows_written += matrix.output_length;
    }
    Ok(())
}

impl<'a, Tr: Transport> DeviceModel<'a, Tr> {
    /// Places the weights of `reference` on `device`, the matrices stored as
    /// `storage` specifies, and allocates a cache of `capacity` positions
    /// (rounded up to a multiple of [`DECODE_BLOCK`] on the device) in the
    /// reference's
    /// [`cache_format`](crate::reference::ReferenceModel::cache_format).
    /// `kernel` is the loaded `decode-rs` image, whose operators run on
    /// shires `0 .. n_shires`.
    ///
    /// The weights are converted on the host, in parallel; the model's
    /// [`WeightRounding`](crate::reference::WeightRounding) does not affect
    /// the conversion.
    ///
    /// # Errors
    ///
    /// [`DeviceError::Unsupported`] when a layer is not a plain attention
    /// layer, the key and value lengths differ or
    /// a dimension of the model is not a multiple of [`DECODE_BLOCK`];
    /// [`DeviceError::Device`] for allocation, transfer and launch failures.
    pub fn upload(
        reference: &'a ReferenceModel,
        device: &'a Device<Tr>,
        kernel: &'a LoadedKernel,
        n_shires: u32,
        capacity: usize,
        storage: MatrixStorage,
    ) -> Result<Self, DeviceError> {
        let config = reference.config();
        let layers = reference.layers();
        let attentions = supported_attentions(layers)?;
        let launcher = DecodeLauncher::new(device, kernel, n_shires)?;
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
            cache_format: reference.cache_format(),
        };
        let qkv_length = shape.qkv_elements() as u32;
        let attention_length = shape.query_elements() as u32;
        let rope = reference.rope();
        let rope_style = match rope.style {
            reference::RopeStyle::Interleaved => RopeStyle::Interleaved,
            reference::RopeStyle::Halves => RopeStyle::Halves,
        };
        let decoder_shape = DecoderShape {
            heads: shape,
            embedding_length,
            feed_forward_length,
            vocabulary_size,
            rope_style,
            rotated_dimensions: rope.rotated_dimensions as u32,
            rms_norm_epsilon: reference.rms_norm_epsilon(),
            attention_scale: 1.0 / (head_dim as f32).sqrt(),
        };
        decoder_shape.validate()?;

        // Lay out every weight in one region.
        let e = embedding_length as usize;
        let f = feed_forward_length as usize;
        let mut layout = WeightLayout::default();
        let rope_values = rope_table(&rope.inverse_frequencies, context);
        let rope_offset = layout.reserve_vector(rope_values.len());
        let output_norm_offset = layout.reserve_vector(e);
        let output = layout.reserve_matrix(
            storage.format(&[reference.output()]),
            vocabulary_size as usize,
            e,
        );
        let has_bias = |attention: &reference::Attention| {
            attention.query_bias.is_some()
                || attention.key_bias.is_some()
                || attention.value_bias.is_some()
        };
        let layer_offsets: Vec<DecoderLayer> = layers
            .iter()
            .zip(&attentions)
            .map(|(layer, attention)| {
                let attention_norm = layout.reserve_vector(e);
                let projections = [&attention.query, &attention.key, &attention.value]
                    .map(|matrix| (storage.format(&[matrix]), matrix.output_length));
                let qkv = layout.reserve_runs(&projections, e);
                DecoderLayer {
                    attention_norm,
                    query: qkv[0],
                    key: qkv[1],
                    value: qkv[2],
                    qkv_bias: has_bias(attention)
                        .then(|| layout.reserve_vector(qkv_length as usize)),
                    // supported_attentions admits no head norms.
                    query_norm: None,
                    key_norm: None,
                    attention_output: layout.reserve_matrix(
                        storage.format(&[&attention.output]),
                        e,
                        attention_length as usize,
                    ),
                    feed_forward_norm: layout.reserve_vector(e),
                    gate_up: layout.reserve_matrix(
                        storage.format(&[&layer.gate, &layer.up]),
                        2 * f,
                        e,
                    ),
                    down: layout.reserve_matrix(storage.format(&[&layer.down]), e, f),
                    key_cache: 0,
                    value_cache: 0,
                }
            })
            .collect();
        let weight_region = device.alloc(layout.bytes)?;
        let base = weight_region.addr;

        // Convert and write the weights.
        let weights = reference.weights();
        device.upload_slice(&rope_values, base + rope_offset)?;
        device.upload_slice(reference.output_norm(), base + output_norm_offset)?;
        let output = output.offset(base);
        upload_rows(device, weights, &[reference.output()], output)?;
        let mut device_layers = Vec::with_capacity(layers.len());
        for ((layer, attention), offsets) in layers.iter().zip(&attentions).zip(&layer_offsets) {
            let mut placed = rebased(*offsets, base);
            device.upload_slice(&layer.mixer_norm, placed.attention_norm)?;
            for (matrix, destination) in [
                (&attention.query, placed.query),
                (&attention.key, placed.key),
                (&attention.value, placed.value),
            ] {
                upload_rows(device, weights, &[matrix], destination)?;
            }
            if let Some(address) = placed.qkv_bias {
                let mut bias = Vec::with_capacity(qkv_length as usize);
                for (vector, length) in [
                    (&attention.query_bias, attention.query.output_length),
                    (&attention.key_bias, attention.key.output_length),
                    (&attention.value_bias, attention.value.output_length),
                ] {
                    match vector {
                        Some(values) => bias.extend_from_slice(values),
                        None => bias.resize(bias.len() + length, 0.0),
                    }
                }
                device.upload_slice(&bias, address)?;
            }
            upload_rows(
                device,
                weights,
                &[&attention.output],
                placed.attention_output,
            )?;
            device.upload_slice(&layer.feed_forward_norm, placed.feed_forward_norm)?;
            upload_rows(device, weights, &[&layer.gate, &layer.up], placed.gate_up)?;
            upload_rows(device, weights, &[&layer.down], placed.down)?;
            placed.key_cache = device.alloc(shape.cache_bytes())?.addr;
            placed.value_cache = device.alloc(shape.cache_bytes())?.addr;
            device_layers.push(placed);
        }
        launcher.evict(weight_region.addr, layout.bytes)?;
        launcher.clear_profile()?;

        let weights = DecoderWeights {
            rope_table: DeviceRegion {
                addr: base + rope_offset,
                size: rope_values.len() as u64 * 4,
            },
            layers: device_layers,
            output_norm: base + output_norm_offset,
            output,
        };
        let mut decoder = Decoder::new(launcher, decoder_shape, weights)?;
        decoder.set_schedule(DecodeSchedule::Program);
        Ok(Self {
            reference,
            device,
            decoder,
            weight_bytes: layout.bytes,
            quantised_bytes: layout.quantised_bytes,
            capacity,
            position: 0,
            embedding: vec![0.0; e],
            logits: Vec::new(),
        })
    }

    /// Bytes of device DRAM holding the weights and the rotary table.
    pub fn weight_bytes(&self) -> u64 {
        self.weight_bytes
    }

    /// Bytes of device DRAM holding the matrices kept in a quantised format
    /// (Q8_0, Q4_K or Q6_K).
    pub fn quantised_bytes(&self) -> u64 {
        self.quantised_bytes
    }

    /// Bytes of device DRAM holding the key/value cache of every layer.
    pub fn cache_bytes(&self) -> u64 {
        2 * self.decoder.shape().heads.cache_bytes() * self.decoder.weights().layers.len() as u64
    }

    /// Number of shires on which each operator runs.
    pub fn n_shires(&self) -> u32 {
        self.decoder.launcher().n_shires()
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

    /// How the operators of each token are issued.
    pub fn schedule(&self) -> DecodeSchedule {
        self.decoder.schedule()
    }

    /// Sets how the operators of each token are issued; the default is
    /// [`DecodeSchedule::Program`].
    pub fn set_schedule(&mut self, schedule: DecodeSchedule) {
        self.decoder.set_schedule(schedule);
    }

    /// Lead, in bytes, of the rolling L2 prefetch of the matrix-vector
    /// weights; zero (the default) disables it.
    pub fn matvec_prefetch_lead_bytes(&self) -> u32 {
        self.decoder.launcher().matvec_prefetch_lead_bytes()
    }

    /// Sets the lead of the rolling L2 prefetch of the matrix-vector
    /// weights for the products of later tokens; zero disables it (see
    /// `DecodeLauncher::set_matvec_prefetch_lead_bytes` of et-llm).
    pub fn set_matvec_prefetch_lead_bytes(&mut self, lead_bytes: u32) {
        self.decoder
            .launcher()
            .set_matvec_prefetch_lead_bytes(lead_bytes);
    }

    /// Sets the column split of the `rows x cols` matrix-vector products of
    /// later tokens, in every format, in place of et-llm's policy; `None`
    /// restores it (see `DecodeLauncher::set_matvec_split_override` of
    /// et-llm).
    pub fn set_matvec_split_override(
        &mut self,
        rows: u32,
        cols: u32,
        policy: Option<MatvecSplitPolicy>,
    ) {
        self.decoder
            .launcher()
            .set_matvec_split_override(rows, cols, policy);
    }

    /// Lead, in bytes, of the L2 prefetch of the keys and values in
    /// attention; zero (the default) disables it.
    pub fn attention_prefetch_lead_bytes(&self) -> u32 {
        self.decoder.launcher().attention_prefetch_lead_bytes()
    }

    /// Sets the lead of the L2 prefetch of the keys and values for the
    /// attentions of later tokens; zero disables it (see
    /// `DecodeLauncher::set_attention_prefetch_lead_bytes` of et-llm).
    pub fn set_attention_prefetch_lead_bytes(&mut self, lead_bytes: u32) {
        self.decoder
            .launcher()
            .set_attention_prefetch_lead_bytes(lead_bytes);
    }

    /// Launches and device cycles per operator, and phases and cycles per
    /// operator within programs, since the model was uploaded or the profile
    /// was last cleared.
    ///
    /// # Errors
    ///
    /// [`DeviceError::Device`] when the program record cannot be read.
    pub fn profile(&self) -> Result<LaunchProfile, DeviceError> {
        Ok(self.decoder.profile()?)
    }

    /// Sets whether the programs of later tokens record the cycles of each
    /// phase (see `Decoder::set_phase_profile` of et-llm); off by default.
    pub fn set_phase_profile(&mut self, enabled: bool) {
        self.decoder.set_phase_profile(enabled);
    }

    /// Phases and cycles of each phase of the token programs run with the
    /// phase record, with the operator and matrix of each phase, since the
    /// model was uploaded or the profile was last cleared.
    ///
    /// # Errors
    ///
    /// [`DeviceError::Device`] when the phase record cannot be read.
    pub fn phase_profile(&self) -> Result<Vec<StepPhaseTotal>, DeviceError> {
        Ok(self.decoder.phase_profile()?)
    }

    /// Clears the cycle totals.
    ///
    /// # Errors
    ///
    /// [`DeviceError::Device`] when the program record cannot be cleared.
    pub fn clear_profile(&mut self) -> Result<(), DeviceError> {
        Ok(self.decoder.clear_profile()?)
    }

    /// Evaluates `token` at the next position, extending the cache, without
    /// computing logits.
    pub fn evaluate(&mut self, token: u32) -> Result<(), DeviceError> {
        self.advance(token, false)
    }

    /// Evaluates `token` at the next position and returns the logits that
    /// predict the following token.
    pub fn evaluate_with_logits(&mut self, token: u32) -> Result<&[f32], DeviceError> {
        self.advance(token, true)?;
        self.logits = self.device.download(&self.decoder.activations().logits)?;
        Ok(&self.logits)
    }

    /// Runs the layers for `token` at the next position and, if `logits`,
    /// the output projection.
    fn advance(&mut self, token: u32, logits: bool) -> Result<(), DeviceError> {
        if self.position >= self.capacity {
            return Err(DeviceError::ContextFull(self.capacity));
        }
        self.reference.embed(token, &mut self.embedding)?;
        self.device
            .write_buffer(&self.decoder.activations().residual, &self.embedding)?;
        self.decoder.step(self.position as u32, logits)?;
        self.position += 1;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::reference::tests::{hybrid_model, load, one_layer_model};

    #[test]
    fn refuses_layers_without_device_operators() {
        let plain = load(one_layer_model("qwen2")).unwrap();
        assert_eq!(supported_attentions(plain.layers()).unwrap().len(), 1);

        let hybrid = load(hybrid_model()).unwrap();
        for (layers, reason) in [
            (hybrid.layers(), "recurrent"),
            (&hybrid.layers()[1..], "output gate"),
        ] {
            match supported_attentions(layers) {
                Err(DeviceError::Unsupported(feature)) => {
                    assert!(feature.contains(reason), "{feature}");
                }
                _ => panic!("a model with a layer that is unsupported ({reason}) was accepted"),
            }
        }
    }

    #[test]
    fn lays_out_aligned_tensors() {
        let mut layout = WeightLayout::default();
        assert_eq!(layout.reserve_vector(3), 0);
        assert_eq!(
            layout.reserve_matrix(MatrixFormat::F16, 16, 16),
            DeviceMatrix::f16(64)
        );
        assert_eq!(layout.reserve_vector(16), 64 + 512);
        // 16 x 32 in Q8_0: 544 bytes, padded to 576.
        assert_eq!(
            layout.reserve_matrix(MatrixFormat::Q8_0, 16, 32),
            DeviceMatrix::q8_0(64 + 512 + 64)
        );
        assert_eq!(layout.reserve_vector(1), 64 + 512 + 64 + 576);
        assert_eq!(layout.bytes, 64 + 512 + 64 + 576 + 64);
        assert_eq!(layout.quantised_bytes, 544);
        // 16 x 256 in Q4_K and in Q6_K: one group of super-blocks each.
        assert_eq!(
            layout.reserve_matrix(MatrixFormat::Q4_K, 16, 256),
            DeviceMatrix::q4_k(1280)
        );
        assert_eq!(
            layout.reserve_matrix(MatrixFormat::Q6_K, 16, 256),
            DeviceMatrix::q6_k(1280 + 2304)
        );
        assert_eq!(layout.quantised_bytes, 544 + 2304 + 3360);
    }

    #[test]
    fn reserves_runs_of_one_format_contiguously() {
        let mut layout = WeightLayout::default();
        layout.reserve_vector(1);
        // Q4_K query and key, Q6_K value, of 256 columns: 16 rows take 2304
        // bytes in Q4_K and 3360 in Q6_K.
        let placed = layout.reserve_runs(
            &[
                (MatrixFormat::Q4_K, 32),
                (MatrixFormat::Q4_K, 16),
                (MatrixFormat::Q6_K, 16),
            ],
            256,
        );
        assert_eq!(
            placed,
            [
                DeviceMatrix::q4_k(64),
                DeviceMatrix::q4_k(64 + 2 * 2304),
                DeviceMatrix::q6_k(64 + 3 * 2304)
            ]
        );
        assert_eq!(layout.bytes, 64 + 3 * 2304 + 3392);
        assert_eq!(layout.quantised_bytes, 3 * 2304 + 3360);
        // One format: one run, packed as the concatenation.
        let mut layout = WeightLayout::default();
        let placed = layout.reserve_runs(&[(MatrixFormat::F16, 32), (MatrixFormat::F16, 16)], 16);
        assert_eq!(placed, [DeviceMatrix::f16(0), DeviceMatrix::f16(1024)]);
        assert_eq!(layout.bytes, 1536);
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
        let layer = DecoderLayer {
            attention_norm: 0,
            query: DeviceMatrix::q4_k(64),
            key: DeviceMatrix::q4_k(80),
            value: DeviceMatrix::q6_k(96),
            qkv_bias: Some(128),
            query_norm: Some(160),
            key_norm: None,
            attention_output: DeviceMatrix::f16(192),
            feed_forward_norm: 256,
            gate_up: DeviceMatrix::q8_0(320),
            down: DeviceMatrix::q8_0(384),
            key_cache: 7,
            value_cache: 9,
        };
        let placed = rebased(layer, 0x1000);
        assert_eq!(placed.qkv_bias, Some(0x1080));
        assert_eq!(
            (placed.query, placed.key, placed.value),
            (
                DeviceMatrix::q4_k(0x1000 + 64),
                DeviceMatrix::q4_k(0x1000 + 80),
                DeviceMatrix::q6_k(0x1000 + 96)
            )
        );
        assert_eq!((placed.query_norm, placed.key_norm), (Some(0x10A0), None));
        assert_eq!(placed.down, DeviceMatrix::q8_0(0x1000 + 384));
        assert_eq!(placed.attention_output, DeviceMatrix::f16(0x1000 + 192));
        assert_eq!((placed.key_cache, placed.value_cache), (7, 9));
    }
}
