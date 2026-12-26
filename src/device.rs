//! Token generation on the ET-SoC-1 with the single-token decoding operators
//! of et-llm (the `decode-rs` kernel image of `et-llm-k-rs`).
//!
//! [`DeviceModel::upload`] places the weights of a [`ReferenceModel`] in
//! device DRAM, quantised matrices as stored and others converted to f16
//! (see [`MatrixStorage`]), then evaluates one sequence a token at a
//! time, with its key/value cache held on the device. The launches of each
//! token are those of an [`et_llm::decoder::Decoder`]: in every layer, RMS
//! normalisation, the token mixer, its output projection with the residual,
//! the feed-forward normalisation, the gate/up product, SwiGLU and the down
//! projection with the residual; then, when logits are required, the final
//! normalisation and the output projection. The mixer of a layer is an
//! attention (the QKV product, the head norms of models that have them, the
//! rotary embedding with the cache append, attention and, in Qwen3.5, the
//! output gate) or a Gated DeltaNet (the projections, the short convolution,
//! the delta rule and the output gate). In a model with mixtures of experts
//! the router and the selection of the experts precede the gate/up products,
//! which, like the down products, are computed for the chosen experts and the
//! shared expert, and the outputs are added with the routing weights. The
//! embedding of each token is converted on the host and written to the
//! residual stream, and the logits are read back to the host.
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
//! subnormal results being flushed to zero. The projections of a token mixer
//! (the query, key, value and gate matrices of an attention; the QKV, gate,
//! alpha and beta matrices of a Gated DeltaNet) are products of their own in
//! this sense: each keeps its format,
//! and consecutive matrices of one format are packed as their concatenation
//! and computed as one product, so that a layer of a Q4_K_M model whose
//! value matrix is Q6_K and whose query and key matrices are Q4_K costs two
//! products ([`et_llm::decoder::adjacent_products`]). The gate and up matrices
//! form one product, as f16 when their formats differ. Activations, norm
//! weights, convolution weights, biases and the recurrent state are f32, the
//! key/value cache f16 or f32. The host reference with
//! [`WeightRounding::F16ExceptQuantised`](crate::reference::WeightRounding::F16ExceptQuantised)
//! treats the weights of each product identically (and with
//! [`WeightRounding::F16`](crate::reference::WeightRounding::F16) when every
//! matrix is converted, [`MatrixStorage::F16`]), so that the two differ
//! only in the order of accumulation and in the evaluation of the
//! exponential function.
//!
//! The query matrix of a gated attention holds the rows of the queries and of
//! the output gate, alternating by head; on the device the two are separate
//! matrices, of the same rows.
//!
//! The gate and up matrices of all the experts of a mixture share one format,
//! as do their down matrices, since the device addresses each kind as an array
//! of constant stride. The rows of the router and the gate of the shared
//! expert form one matrix, always in f16.
//!
//! # Memory
//!
//! Every weight is placed in one region of device DRAM, which is evicted from
//! the device caches once after upload: the operators read weights without
//! invalidating them. The caches, the activations and the attention workspace
//! are allocated after it, and the recurrent state of the Gated DeltaNet
//! layers (the latest projections and the state matrices), in one region that
//! is likewise evicted once. The allocator of [`Device`] does not free, so a
//! model occupies its memory for the lifetime of the device handle.

use std::fmt;

use et_llm::abi::DECODE_BLOCK;
use et_llm::decode::{
    DecodeLauncher, DeltaRuleShape, DeviceMatrix, GateActivation, HeadShape, LaunchProfile,
    MatrixArray, MatrixFormat, MatvecSplitPolicy, RopeStyle, pack_convolution_kernel,
    pack_f16_matrix, pack_q4_k_matrix, pack_q6_k_matrix, pack_q8_0_matrix, rope_table,
};
use et_llm::decoder::{
    AttentionLayer, DecodeSchedule, Decoder, DecoderLayer, DecoderShape, DecoderWeights,
    DeltaNetLayer, DeltaNetShape, FeedForward, MixtureLayer, MixtureShape, SharedExpert,
    StepPhaseTotal, TokenMixer,
};
use et_soc1::transport::Transport;
use et_soc1::{Device, DeviceRegion, LoadedKernel};
use rayon::prelude::*;

use crate::quantisation::HostFormat;
use crate::reference::{self, ReferenceError, ReferenceModel};
use crate::weights::{Matrix, ModelWeights, shared_quantised_format};

/// Alignment of each tensor within the weight region: one cache line.
const TENSOR_ALIGNMENT: u64 = 64;

/// Rows of a weight matrix converted and written per upload.
const UPLOAD_ROWS: usize = 4096;

/// Greatest size, in bytes, of the packed matrices of experts written per
/// upload, unless one matrix alone exceeds it.
const EXPERT_UPLOAD_BYTES: u64 = 64 << 20;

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

/// Consecutive rows of a matrix, of all its rows or of every second run of
/// them.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct RowSelection {
    /// First row selected.
    first: usize,
    /// Rows of each run.
    run: usize,
    /// Distance between the first rows of consecutive runs.
    stride: usize,
    /// Rows selected in total.
    count: usize,
}

impl RowSelection {
    /// Every row of a matrix of `rows` rows.
    fn all(rows: usize) -> Self {
        Self {
            first: 0,
            run: rows,
            stride: rows,
            count: rows,
        }
    }

    /// The rows of the queries and those of the output gate in the query
    /// matrix of a gated attention, of `rows` rows, whose heads are each
    /// `head_length` rows of queries followed by as many of the gate.
    fn queries_and_gates(rows: usize, head_length: usize) -> [Self; 2] {
        [0, head_length].map(|first| Self {
            first,
            run: head_length,
            stride: 2 * head_length,
            count: rows / 2,
        })
    }

    /// The row of the matrix that is row `index` of the selection.
    fn row(&self, index: usize) -> usize {
        self.first + index / self.run * self.stride + index % self.run
    }

    /// The elements of `vector`, one for each row of the matrix, of the rows
    /// selected.
    fn select<'v>(&self, vector: &'v [f32]) -> impl Iterator<Item = f32> + use<'v> {
        let selection = *self;
        (0..selection.count).map(move |index| vector[selection.row(index)])
    }
}

/// The rows of the queries and, if the attention has one, of its output gate
/// in the query matrix of `attention`.
fn query_rows(
    attention: &reference::Attention,
    head_length: usize,
) -> (RowSelection, Option<RowSelection>) {
    let rows = attention.query.output_length;
    if attention.output_gated {
        let [queries, gates] = RowSelection::queries_and_gates(rows, head_length);
        (queries, Some(gates))
    } else {
        (RowSelection::all(rows), None)
    }
}

/// The biases of the projections of `attention` in the order of the device's
/// rows, zero where a bias is absent, or `None` when it has none.
fn projection_bias(attention: &reference::Attention, head_length: usize) -> Option<Vec<f32>> {
    if attention.query_bias.is_none()
        && attention.key_bias.is_none()
        && attention.value_bias.is_none()
    {
        return None;
    }
    let (queries, gates) = query_rows(attention, head_length);
    let mut concatenated = Vec::new();
    for (bias, rows) in [
        (&attention.query_bias, Some(queries)),
        (
            &attention.key_bias,
            Some(RowSelection::all(attention.key.output_length)),
        ),
        (
            &attention.value_bias,
            Some(RowSelection::all(attention.value.output_length)),
        ),
        (&attention.query_bias, gates),
    ] {
        let Some(rows) = rows else { continue };
        match bias {
            Some(values) => concatenated.extend(rows.select(values)),
            None => concatenated.resize(concatenated.len() + rows.count, 0.0),
        }
    }
    Some(concatenated)
}

/// Device addresses of the sequence state of one layer: of the key and value
/// caches of an attention, or of the ring and the state matrices of a Gated
/// DeltaNet.
type SequenceState = [u64; 2];

/// Placement of tensors in the weight region, each aligned to
/// [`TENSOR_ALIGNMENT`].
#[derive(Default)]
struct WeightLayout {
    /// Address of the region.
    base: u64,
    /// Bytes placed so far.
    bytes: u64,
    /// Bytes of the matrices held in a quantised format.
    quantised_bytes: u64,
}

impl WeightLayout {
    fn new(base: u64) -> Self {
        Self {
            base,
            ..Self::default()
        }
    }

    fn reserve(&mut self, bytes: u64) -> u64 {
        let offset = self.bytes;
        self.bytes = (offset + bytes).next_multiple_of(TENSOR_ALIGNMENT);
        self.base + offset
    }

    fn reserve_vector(&mut self, length: usize) -> u64 {
        self.reserve(length as u64 * 4)
    }

    /// Reserves a `rows x cols` matrix in `format`.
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
    /// rows of its predecessor end.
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

    /// Reserves the weights of `layer`, whose attention heads have
    /// `head_length` elements and whose sequence state is at `state`.
    fn reserve_layer(
        &mut self,
        storage: MatrixStorage,
        layer: &reference::Layer,
        head_length: usize,
        state: SequenceState,
    ) -> DecoderLayer {
        let embedding_length = layer.mixer_norm.len();
        let mixer_norm = self.reserve_vector(embedding_length);
        let mixer = match &layer.mixer {
            reference::TokenMixer::Attention(attention) => {
                let (queries, gates) = query_rows(attention, head_length);
                let query_format = storage.format(&[&attention.query]);
                let mut projections = vec![
                    (query_format, queries.count),
                    (
                        storage.format(&[&attention.key]),
                        attention.key.output_length,
                    ),
                    (
                        storage.format(&[&attention.value]),
                        attention.value.output_length,
                    ),
                ];
                projections.extend(gates.map(|gates| (query_format, gates.count)));
                let placed = self.reserve_runs(&projections, embedding_length);
                let [key_cache, value_cache] = state;
                TokenMixer::Attention(AttentionLayer {
                    query: placed[0],
                    key: placed[1],
                    value: placed[2],
                    output_gate: placed.get(3).copied(),
                    qkv_bias: projection_bias(attention, head_length)
                        .map(|bias| self.reserve_vector(bias.len())),
                    query_norm: attention
                        .query_norm
                        .as_ref()
                        .map(|norm| self.reserve_vector(norm.len())),
                    key_norm: attention
                        .key_norm
                        .as_ref()
                        .map(|norm| self.reserve_vector(norm.len())),
                    output: self.reserve_product(storage, &[&attention.output]),
                    key_cache,
                    value_cache,
                })
            }
            reference::TokenMixer::DeltaNet(delta_net) => {
                let projections = [
                    &delta_net.query_key_value,
                    &delta_net.output_gate,
                    &delta_net.alpha,
                    &delta_net.beta,
                ]
                .map(|matrix| (storage.format(&[matrix]), matrix.output_length));
                let placed = self.reserve_runs(&projections, embedding_length);
                let [ring, state] = state;
                TokenMixer::DeltaNet(DeltaNetLayer {
                    qkv: placed[0],
                    gate: placed[1],
                    alpha: placed[2],
                    beta: placed[3],
                    convolution: self.reserve_vector(delta_net.convolution.len()),
                    decay_rate: self.reserve_vector(delta_net.decay_rate.len()),
                    decay_offset: self.reserve_vector(delta_net.alpha_bias.len()),
                    output_norm: self.reserve_vector(delta_net.output_norm.len()),
                    output: self.reserve_product(storage, &[&delta_net.output]),
                    ring,
                    state,
                })
            }
        };
        DecoderLayer {
            mixer_norm,
            mixer,
            feed_forward_norm: self.reserve_vector(layer.feed_forward_norm.len()),
            feed_forward: match &layer.feed_forward {
                reference::FeedForwardNetwork::Dense(network) => {
                    let [gate_up, down] = self.reserve_network(storage, network);
                    FeedForward::Dense { gate_up, down }
                }
                reference::FeedForwardNetwork::Experts(mixture) => {
                    FeedForward::Mixture(self.reserve_mixture(storage, mixture, embedding_length))
                }
            },
        }
    }

    /// Reserves the gate/up and the down matrix of `network`.
    fn reserve_network(
        &mut self,
        storage: MatrixStorage,
        network: &reference::GatedNetwork,
    ) -> [DeviceMatrix; 2] {
        [
            self.reserve_product(storage, &[&network.gate, &network.up]),
            self.reserve_product(storage, &[&network.down]),
        ]
    }

    /// Reserves the weights of `mixture`, whose input has `embedding_length`
    /// elements.
    fn reserve_mixture(
        &mut self,
        storage: MatrixStorage,
        mixture: &reference::MixtureOfExperts,
        embedding_length: usize,
    ) -> MixtureLayer {
        let shape = mixture_shape(mixture).expect("decoder_shape has checked the mixture");
        let router = self.reserve_matrix(
            MatrixFormat::F16,
            shape.router_rows() as usize,
            embedding_length,
        );
        let (gate_up_matrices, down_matrices) = expert_matrices(mixture);
        let [gate_up, down] = [
            (gate_up_matrices, MixtureShape::gate_up_array as ExpertArray),
            (down_matrices, MixtureShape::down_array),
        ]
        .map(|(matrices, array)| {
            // The dimensions and the format determine the size, and the
            // address follows from it.
            let mut matrix = DeviceMatrix {
                address: 0,
                format: storage.format(&matrices.concat()),
            };
            let array = array(&shape, matrix, embedding_length as u32);
            if matrix.format != MatrixFormat::F16 {
                self.quantised_bytes +=
                    matrix.format.matrix_bytes(array.rows, array.columns) * u64::from(array.count);
            }
            matrix.address = self.reserve(array.bytes());
            matrix
        });
        let [shared_gate_up, shared_down] = self.reserve_network(storage, &mixture.shared);
        MixtureLayer {
            router,
            gate_up,
            down,
            shared: Some(SharedExpert {
                gate_up: shared_gate_up,
                down: shared_down,
            }),
        }
    }

    /// Reserves the concatenation of `matrices`, computed as one product.
    fn reserve_product(&mut self, storage: MatrixStorage, matrices: &[&Matrix]) -> DeviceMatrix {
        let rows = matrices.iter().map(|matrix| matrix.output_length).sum();
        self.reserve_matrix(storage.format(matrices), rows, matrices[0].input_length)
    }

    /// Reserves every weight of `reference` and a rotary table of
    /// `rope_elements` elements; `states` holds the sequence state of each
    /// layer.
    fn reserve_model(
        &mut self,
        storage: MatrixStorage,
        reference: &ReferenceModel,
        rope_elements: usize,
        states: &[SequenceState],
    ) -> DecoderWeights {
        let head_length = reference.config().key_length as usize;
        DecoderWeights {
            rope_table: DeviceRegion {
                addr: self.reserve_vector(rope_elements),
                size: rope_elements as u64 * 4,
            },
            output_norm: self.reserve_vector(reference.output_norm().len()),
            output: self.reserve_product(storage, &[reference.output()]),
            layers: reference
                .layers()
                .iter()
                .zip(states)
                .map(|(layer, &state)| self.reserve_layer(storage, layer, head_length, state))
                .collect(),
        }
    }
}

/// A model placed on the device, together with the key/value cache and the
/// recurrent state of one sequence.
pub struct DeviceModel<'a, Tr: Transport> {
    reference: &'a ReferenceModel,
    device: &'a Device<Tr>,
    decoder: Decoder<'a, Tr>,
    weight_bytes: u64,
    quantised_bytes: u64,
    recurrent_state_bytes: u64,
    capacity: usize,
    position: usize,
    embedding: Vec<f32>,
    logits: Vec<f32>,
}

/// [`MixtureShape::gate_up_array`] or [`MixtureShape::down_array`].
type ExpertArray = fn(&MixtureShape, DeviceMatrix, u32) -> MatrixArray;

/// The matrices of each expert of `mixture` that form its gate/up product,
/// and those that form its down product.
fn expert_matrices(
    mixture: &reference::MixtureOfExperts,
) -> (Vec<Vec<&Matrix>>, Vec<Vec<&Matrix>>) {
    mixture
        .experts
        .iter()
        .map(|expert| (vec![&expert.gate, &expert.up], vec![&expert.down]))
        .unzip()
}

/// The dimensions of `mixture` on the device.
fn mixture_shape(mixture: &reference::MixtureOfExperts) -> Result<MixtureShape, DeviceError> {
    let expert_length = mixture
        .experts
        .first()
        .map_or(0, |expert| expert.gate.output_length);
    let count = |value: usize| {
        u32::try_from(value)
            .map_err(|_| DeviceError::Unsupported(format!("a mixture of {value} experts")))
    };
    Ok(MixtureShape {
        experts: count(mixture.experts.len())?,
        used: count(mixture.used_count)?,
        expert_length: whole_blocks("feed-forward length of an expert", expert_length)?,
        shared_length: Some(whole_blocks(
            "feed-forward length of the shared expert",
            mixture.shared.gate.output_length,
        )?),
    })
}

/// The feed-forward length of the dense networks of `layers`, zero if every
/// network is a mixture, and the shape of the mixtures, if there are any.
fn feed_forward_shape(
    layers: &[reference::Layer],
) -> Result<(u32, Option<MixtureShape>), DeviceError> {
    if layers.is_empty() {
        return Err(DeviceError::Unsupported(
            "a model without layers".to_owned(),
        ));
    }
    let mut dense_length = None;
    let mut mixture = None;
    for layer in layers {
        let uniform = match &layer.feed_forward {
            reference::FeedForwardNetwork::Dense(network) => {
                let length = whole_blocks("feed-forward length", network.gate.output_length)?;
                *dense_length.get_or_insert(length) == length
            }
            reference::FeedForwardNetwork::Experts(experts) => {
                let shape = mixture_shape(experts)?;
                *mixture.get_or_insert(shape) == shape
            }
        };
        if !uniform {
            return Err(DeviceError::Unsupported(
                "feed-forward dimensions that differ between layers".to_owned(),
            ));
        }
    }
    Ok((dense_length.unwrap_or(0), mixture))
}

/// The dimensions of `reference` on the device, with a cache of `capacity`
/// positions, rounded up to a multiple of [`DECODE_BLOCK`].
fn decoder_shape(reference: &ReferenceModel, capacity: usize) -> Result<DecoderShape, DeviceError> {
    let config = reference.config();
    if !config.is_device_architecture() {
        return Err(DeviceError::Unsupported(format!(
            "the architecture {}, which only the host reference evaluates",
            config.architecture
        )));
    }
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
    let (feed_forward_length, mixture) = feed_forward_shape(reference.layers())?;
    let vocabulary_size = whole_blocks("vocabulary size", reference.vocabulary_size())?;
    if capacity == 0 {
        return Err(DeviceError::Unsupported("a context of 0 tokens".to_owned()));
    }
    let context = whole_blocks("context", capacity.next_multiple_of(DECODE_BLOCK as usize))?;
    let heads = HeadShape {
        query_heads: config.head_count as u32,
        kv_heads: config.kv_head_count as u32,
        head_dim,
        context,
        cache_format: reference.cache_format(),
    };
    let rope = reference.rope();
    let rope_style = match rope.style {
        reference::RopeStyle::Interleaved => RopeStyle::Interleaved,
        reference::RopeStyle::Halves => RopeStyle::Halves,
    };
    let delta_net = config.recurrent.as_ref().map(|recurrent| {
        let shape = &recurrent.shape;
        DeltaNetShape {
            heads: DeltaRuleShape {
                key_heads: shape.key_heads as u32,
                value_heads: shape.value_heads as u32,
                head_length: shape.head_length as u32,
            },
            convolution_length: shape.convolution_length as u32,
            epsilon: reference.rms_norm_epsilon(),
            gate_activation: GateActivation::Silu,
        }
    });
    let shape = DecoderShape {
        heads,
        embedding_length,
        feed_forward_length,
        vocabulary_size,
        rope_style,
        rotated_dimensions: rope.rotated_dimensions as u32,
        rms_norm_epsilon: reference.rms_norm_epsilon(),
        attention_scale: 1.0 / (head_dim as f32).sqrt(),
        delta_net,
        mixture,
    };
    shape.validate()?;
    Ok(shape)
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

/// The [`DECODE_BLOCK`] rows of `matrix` that `rows` selects from its row
/// `first_row`, in the layout of `format`: as stored, rearranged by the
/// packing function of the format, for a quantised format, which is that of
/// the matrix, or converted to f16.
fn pack_block(
    weights: &ModelWeights,
    matrix: &Matrix,
    rows: RowSelection,
    first_row: usize,
    format: MatrixFormat,
) -> et_soc1::Result<Vec<u8>> {
    let block = DECODE_BLOCK as usize;
    let cols = matrix.input_length;
    let block_rows = (first_row..first_row + block).map(|index| rows.row(index));
    let pack = match format {
        MatrixFormat::F16 => {
            let mut values = vec![0.0_f32; block * cols];
            for (row, row_values) in block_rows.zip(values.chunks_exact_mut(cols)) {
                matrix.dequantise_row(weights, row, row_values);
            }
            let words = pack_f16_matrix(DECODE_BLOCK, cols as u32, &values)?;
            return Ok(words.iter().flat_map(|word| word.to_le_bytes()).collect());
        }
        MatrixFormat::Q8_0 => pack_q8_0_matrix,
        MatrixFormat::Q4_K => pack_q4_k_matrix,
        MatrixFormat::Q6_K => pack_q6_k_matrix,
        other => unreachable!("MatrixStorage::format chooses no {other:?} matrices"),
    };
    let tensor: Vec<u8> = block_rows
        .flat_map(|row| matrix.row(weights, row).iter().copied())
        .collect();
    pack(DECODE_BLOCK, cols as u32, &tensor)
}

/// Writes the rows of `matrix` that `rows` selects, a multiple of
/// [`DECODE_BLOCK`], at `destination`, in its format. Every layout places
/// each group of [`DECODE_BLOCK`] rows contiguously, so that matrices written
/// one after another form the packed concatenation.
fn upload_rows<Tr: Transport>(
    device: &Device<Tr>,
    weights: &ModelWeights,
    matrix: &Matrix,
    rows: RowSelection,
    destination: DeviceMatrix,
) -> Result<(), DeviceError> {
    let block = DECODE_BLOCK as usize;
    let format = destination.format;
    debug_assert!(rows.count.is_multiple_of(block));
    debug_assert!(
        format == MatrixFormat::F16 || shared_quantised_format(&[matrix]).is_some(),
        "{format:?} product of a {:?} matrix",
        matrix.format
    );
    for first_row in (0..rows.count).step_by(UPLOAD_ROWS) {
        let end_row = (first_row + UPLOAD_ROWS).min(rows.count);
        let block_rows: Vec<usize> = (first_row..end_row).step_by(block).collect();
        let blocks = block_rows
            .into_par_iter()
            .map(|block_row| pack_block(weights, matrix, rows, block_row, format))
            .collect::<Result<Vec<Vec<u8>>, _>>()?;
        let offset = format.matrix_bytes(first_row as u32, matrix.input_length as u32);
        device.upload_slice(&blocks.concat(), destination.address + offset)?;
    }
    Ok(())
}

/// Writes the concatenation of `matrices`, which share one column count, at
/// `destination`.
fn upload_product<Tr: Transport>(
    device: &Device<Tr>,
    weights: &ModelWeights,
    matrices: &[&Matrix],
    destination: DeviceMatrix,
) -> Result<(), DeviceError> {
    let mut first_row = 0;
    for matrix in matrices {
        let offset = destination
            .format
            .matrix_bytes(first_row as u32, matrix.input_length as u32);
        upload_rows(
            device,
            weights,
            matrix,
            RowSelection::all(matrix.output_length),
            destination.offset(offset),
        )?;
        first_row += matrix.output_length;
    }
    Ok(())
}

/// Writes the gate/up and down matrices of `network`.
fn upload_network<Tr: Transport>(
    device: &Device<Tr>,
    weights: &ModelWeights,
    network: &reference::GatedNetwork,
    gate_up: DeviceMatrix,
    down: DeviceMatrix,
) -> Result<(), DeviceError> {
    upload_product(device, weights, &[&network.gate, &network.up], gate_up)?;
    upload_product(device, weights, &[&network.down], down)
}

/// The router of `mixture` in f16, as the device multiplies it: the rows of
/// the experts, the gate of the shared expert, and rows of zeros up to
/// `rows`.
fn pack_router(
    weights: &ModelWeights,
    mixture: &reference::MixtureOfExperts,
    rows: u32,
) -> et_soc1::Result<Vec<u32>> {
    let cols = mixture.router.input_length;
    let mut values = vec![0.0_f32; rows as usize * cols];
    let stored_rows = [&mixture.router, &mixture.shared_gate]
        .into_iter()
        .flat_map(|matrix| (0..matrix.output_length).map(move |row| (matrix, row)));
    for ((matrix, row), row_values) in stored_rows.zip(values.chunks_exact_mut(cols)) {
        matrix.dequantise_row(weights, row, row_values);
    }
    pack_f16_matrix(rows, cols as u32, &values)
}

/// Packs the products of consecutive experts, each the concatenation of the
/// matrices of one element of `experts`, in `format`, each at a multiple of
/// `stride` bytes and followed by zeros.
fn pack_experts(
    weights: &ModelWeights,
    experts: &[Vec<&Matrix>],
    format: MatrixFormat,
    stride: usize,
) -> et_soc1::Result<Vec<u8>> {
    let block = DECODE_BLOCK as usize;
    let mut packed = vec![0_u8; experts.len() * stride];
    packed
        .par_chunks_exact_mut(stride)
        .zip(experts)
        .try_for_each(|(expert_bytes, matrices)| {
            let mut offset = 0;
            for matrix in matrices {
                let rows = RowSelection::all(matrix.output_length);
                for first_row in (0..matrix.output_length).step_by(block) {
                    let bytes = pack_block(weights, matrix, rows, first_row, format)?;
                    expert_bytes[offset..offset + bytes.len()].copy_from_slice(&bytes);
                    offset += bytes.len();
                }
            }
            Ok(())
        })?;
    Ok(packed)
}

/// Writes the products of the experts, given as for [`pack_experts`], at the
/// addresses of `array`, several experts per transfer.
fn upload_experts<Tr: Transport>(
    device: &Device<Tr>,
    weights: &ModelWeights,
    experts: &[Vec<&Matrix>],
    array: &MatrixArray,
) -> Result<(), DeviceError> {
    let experts_per_upload = (EXPERT_UPLOAD_BYTES / array.stride).max(1) as usize;
    let mut address = array.matrix.address;
    for batch in experts.chunks(experts_per_upload) {
        let packed = pack_experts(weights, batch, array.matrix.format, array.stride as usize)?;
        device.upload_slice(&packed, address)?;
        address += packed.len() as u64;
    }
    Ok(())
}

/// Writes the weights of `mixture` at the addresses of `placed`.
fn upload_mixture<Tr: Transport>(
    device: &Device<Tr>,
    weights: &ModelWeights,
    mixture: &reference::MixtureOfExperts,
    placed: &MixtureLayer,
) -> Result<(), DeviceError> {
    let shape = mixture_shape(mixture)?;
    let embedding_length = mixture.router.input_length as u32;
    let router = pack_router(weights, mixture, shape.router_rows())?;
    device.upload_slice(&router, placed.router.address)?;
    let (gate_up, down) = expert_matrices(mixture);
    for (experts, array) in [
        (
            gate_up,
            shape.gate_up_array(placed.gate_up, embedding_length),
        ),
        (down, shape.down_array(placed.down, embedding_length)),
    ] {
        upload_experts(device, weights, &experts, &array)?;
    }
    let shared = placed
        .shared
        .expect("reserve_mixture places the shared expert");
    upload_network(
        device,
        weights,
        &mixture.shared,
        shared.gate_up,
        shared.down,
    )
}

/// Writes the weights of `layer`, whose attention heads have `head_length`
/// elements, at the addresses of `placed`.
fn upload_layer<Tr: Transport>(
    device: &Device<Tr>,
    weights: &ModelWeights,
    layer: &reference::Layer,
    head_length: usize,
    placed: &DecoderLayer,
) -> Result<(), DeviceError> {
    device.upload_slice(&layer.mixer_norm, placed.mixer_norm)?;
    match (&layer.mixer, &placed.mixer) {
        (reference::TokenMixer::Attention(attention), TokenMixer::Attention(placed)) => {
            let (queries, gates) = query_rows(attention, head_length);
            upload_rows(device, weights, &attention.query, queries, placed.query)?;
            if let (Some(gates), Some(destination)) = (gates, placed.output_gate) {
                upload_rows(device, weights, &attention.query, gates, destination)?;
            }
            let bias = projection_bias(attention, head_length);
            for (vector, address) in [
                (&bias, placed.qkv_bias),
                (&attention.query_norm, placed.query_norm),
                (&attention.key_norm, placed.key_norm),
            ] {
                if let (Some(vector), Some(address)) = (vector, address) {
                    device.upload_slice(vector, address)?;
                }
            }
            for (matrix, destination) in [
                (&attention.key, placed.key),
                (&attention.value, placed.value),
                (&attention.output, placed.output),
            ] {
                upload_product(device, weights, &[matrix], destination)?;
            }
        }
        (reference::TokenMixer::DeltaNet(delta_net), TokenMixer::DeltaNet(placed)) => {
            for (matrix, destination) in [
                (&delta_net.query_key_value, placed.qkv),
                (&delta_net.output_gate, placed.gate),
                (&delta_net.alpha, placed.alpha),
                (&delta_net.beta, placed.beta),
                (&delta_net.output, placed.output),
            ] {
                upload_product(device, weights, &[matrix], destination)?;
            }
            let convolution = pack_convolution_kernel(
                &delta_net.convolution,
                delta_net.shape.convolution_length as u32,
            )?;
            for (vector, address) in [
                (&convolution, placed.convolution),
                (&delta_net.decay_rate, placed.decay_rate),
                (&delta_net.alpha_bias, placed.decay_offset),
                (&delta_net.output_norm, placed.output_norm),
            ] {
                device.upload_slice(vector, address)?;
            }
        }
        _ => unreachable!("reserve_layer keeps the kind of each token mixer"),
    }
    device.upload_slice(&layer.feed_forward_norm, placed.feed_forward_norm)?;
    match (&layer.feed_forward, &placed.feed_forward) {
        (reference::FeedForwardNetwork::Dense(network), &FeedForward::Dense { gate_up, down }) => {
            upload_network(device, weights, network, gate_up, down)
        }
        (reference::FeedForwardNetwork::Experts(mixture), FeedForward::Mixture(placed)) => {
            upload_mixture(device, weights, mixture, placed)
        }
        _ => unreachable!("reserve_layer keeps the kind of each feed-forward network"),
    }
}

/// Bytes of the ring and of the state matrices of one Gated DeltaNet layer,
/// each padded to whole cache lines.
fn recurrent_layer_bytes(shape: &DeltaNetShape) -> (u64, u64) {
    (
        shape.ring_bytes().next_multiple_of(TENSOR_ALIGNMENT),
        shape.state_bytes().next_multiple_of(TENSOR_ALIGNMENT),
    )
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
    /// [`DeviceError::Unsupported`] when the key and value lengths differ or
    /// a dimension of the model is not a multiple of [`DECODE_BLOCK`];
    /// [`DeviceError::Device`] for dimensions of the Gated DeltaNet layers
    /// or of the mixtures of experts that et-llm does not support, and for
    /// allocation, transfer and launch failures.
    pub fn upload(
        reference: &'a ReferenceModel,
        device: &'a Device<Tr>,
        kernel: &'a LoadedKernel,
        n_shires: u32,
        capacity: usize,
        storage: MatrixStorage,
    ) -> Result<Self, DeviceError> {
        let shape = decoder_shape(reference, capacity)?;
        let launcher = DecodeLauncher::new(device, kernel, n_shires)?;
        let layers = reference.layers();
        let head_length = reference.config().key_length as usize;
        let rope_values = rope_table(&reference.rope().inverse_frequencies, shape.heads.context);

        // The layout at address zero gives the size of the region.
        let mut layout = WeightLayout::default();
        layout.reserve_model(
            storage,
            reference,
            rope_values.len(),
            &vec![SequenceState::default(); layers.len()],
        );
        let weight_region = device.alloc(layout.bytes)?;

        // Evicted once, so that no dirty line left at its addresses by an
        // earlier process is written back over the recurrent state.
        let (ring_bytes, state_bytes) = shape
            .delta_net
            .map_or((0, 0), |delta_net| recurrent_layer_bytes(&delta_net));
        let recurrent_layers = layers
            .iter()
            .filter(|layer| matches!(layer.mixer, reference::TokenMixer::DeltaNet(_)))
            .count() as u64;
        let recurrent_bytes = recurrent_layers * (ring_bytes + state_bytes);
        let mut next_recurrent = 0;
        if recurrent_bytes > 0 {
            next_recurrent = device.alloc(recurrent_bytes)?.addr;
            launcher.evict(next_recurrent, recurrent_bytes)?;
        }
        let mut states: Vec<SequenceState> = Vec::with_capacity(layers.len());
        for layer in layers {
            states.push(match layer.mixer {
                reference::TokenMixer::Attention(_) => [
                    device.alloc(shape.heads.cache_bytes())?.addr,
                    device.alloc(shape.heads.cache_bytes())?.addr,
                ],
                reference::TokenMixer::DeltaNet(_) => {
                    let ring = next_recurrent;
                    next_recurrent += ring_bytes + state_bytes;
                    [ring, ring + ring_bytes]
                }
            });
        }

        // Convert and write the weights.
        let mut layout = WeightLayout::new(weight_region.addr);
        let placed = layout.reserve_model(storage, reference, rope_values.len(), &states);
        let weights = reference.weights();
        device.upload_slice(&rope_values, placed.rope_table.addr)?;
        device.upload_slice(reference.output_norm(), placed.output_norm)?;
        upload_product(device, weights, &[reference.output()], placed.output)?;
        for (layer, placed) in layers.iter().zip(&placed.layers) {
            upload_layer(device, weights, layer, head_length, placed)?;
        }
        launcher.evict(weight_region.addr, layout.bytes)?;
        launcher.clear_profile()?;

        let mut decoder = Decoder::new(launcher, shape, placed)?;
        decoder.set_schedule(DecodeSchedule::Program);
        Ok(Self {
            reference,
            device,
            decoder,
            weight_bytes: layout.bytes,
            quantised_bytes: layout.quantised_bytes,
            recurrent_state_bytes: recurrent_bytes,
            capacity,
            position: 0,
            embedding: vec![0.0; shape.embedding_length as usize],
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

    /// Bytes of device DRAM holding the key/value caches of the attention
    /// layers.
    pub fn cache_bytes(&self) -> u64 {
        let attention_layers = self
            .decoder
            .weights()
            .layers
            .iter()
            .filter(|layer| matches!(layer.mixer, TokenMixer::Attention(_)))
            .count();
        2 * self.decoder.shape().heads.cache_bytes() * attention_layers as u64
    }

    /// Bytes of device DRAM holding the recurrent state of the Gated
    /// DeltaNet layers: the latest projections and the state matrices.
    pub fn recurrent_state_bytes(&self) -> u64 {
        self.recurrent_state_bytes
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

    /// Starts a new sequence. Neither the cache nor the recurrent state is
    /// cleared: attention reads only the positions written since, and the
    /// operators of a Gated DeltaNet disregard the earlier state at position
    /// zero.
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

    /// Evaluates `token` at the next position, extending the cache and
    /// advancing the recurrent state, without computing logits.
    ///
    /// # Errors
    ///
    /// [`DeviceError::ContextFull`] when the cache is full, and
    /// [`DeviceError::Reference`] for a token outside the vocabulary; both
    /// leave the sequence unchanged. [`DeviceError::Device`] for transfer and
    /// launch failures, after which a model with recurrent layers must be
    /// [`reset`](Self::reset): their state may have been advanced in part.
    pub fn evaluate(&mut self, token: u32) -> Result<(), DeviceError> {
        self.advance(token, false)
    }

    /// Evaluates `token` at the next position and returns the logits that
    /// predict the following token.
    ///
    /// # Errors
    ///
    /// As [`evaluate`](Self::evaluate).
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
    use crate::reference::tests::{
        experts_model, hybrid_model, load, one_layer_model, randomise_tensor,
    };
    use et_llm::decoder::adjacent_products;

    #[test]
    fn separates_queries_and_gates() {
        // Three heads of two rows of queries and two of the gate.
        let [queries, gates] = RowSelection::queries_and_gates(12, 2);
        let rows = |selection: RowSelection| -> Vec<usize> {
            (0..selection.count)
                .map(|index| selection.row(index))
                .collect()
        };
        assert_eq!(rows(queries), [0, 1, 4, 5, 8, 9]);
        assert_eq!(rows(gates), [2, 3, 6, 7, 10, 11]);
        assert_eq!(rows(RowSelection::all(3)), [0, 1, 2]);
    }

    #[test]
    fn orders_biases_as_the_projections() {
        let mut model = load(hybrid_model()).unwrap();
        let reference::TokenMixer::Attention(attention) = &mut model.layers_mut()[1].mixer else {
            panic!("layer 1 is an attention layer");
        };
        assert_eq!(projection_bias(attention, 16), None);
        // Two heads of 16 queries and 16 gate elements; no key bias.
        attention.query_bias = Some((0..64).map(|row| row as f32).collect());
        attention.value_bias = Some(vec![-1.0; 16]);
        let bias = projection_bias(attention, 16).unwrap();
        assert_eq!(bias.len(), 32 + 16 + 16 + 32);
        assert_eq!((bias[15], bias[16]), (15.0, 32.0));
        assert_eq!((bias[32], bias[48]), (0.0, -1.0));
        assert_eq!((bias[64], bias[79], bias[80]), (16.0, 31.0, 48.0));
    }

    #[test]
    fn places_a_mixture_of_experts() {
        let model = load(experts_model()).unwrap();
        let shape = decoder_shape(&model, 8).unwrap();
        assert_eq!(shape.feed_forward_length, 0);
        let mixture = shape.mixture.unwrap();
        assert_eq!(
            mixture,
            MixtureShape {
                experts: 4,
                used: 2,
                expert_length: 32,
                shared_length: Some(48),
            }
        );
        assert_eq!(mixture.router_rows(), 16);

        let states = [[0x100, 0x200], [0x300, 0x400]];
        let mut layout = WeightLayout::new(0x1000);
        let placed = layout.reserve_model(MatrixStorage::default(), &model, 8, &states);
        for layer in &placed.layers {
            let FeedForward::Mixture(experts) = layer.feed_forward else {
                panic!("the feed-forward network is a mixture of experts");
            };
            let shared = experts.shared.unwrap();
            // In f16: the router of 16 rows, four gate and up matrices of 64
            // rows, four down matrices of 16 rows of 32, then the shared
            // expert.
            let router = experts.router.address;
            assert_eq!(router, layer.feed_forward_norm + 64);
            assert_eq!(experts.gate_up.address, router + 512);
            assert_eq!(experts.down.address, router + 512 + 4 * 2048);
            assert_eq!(shared.gate_up.address, router + 512 + 4 * (2048 + 1024));
            assert_eq!(shared.down.address, shared.gate_up.address + 2 * 1536);
        }
        let FeedForward::Mixture(MixtureLayer {
            shared: Some(last), ..
        }) = placed.layers[1].feed_forward
        else {
            panic!("the last layer has a shared expert");
        };
        assert_eq!(layout.base + layout.bytes, last.down.address + 1536);
    }

    #[test]
    fn refuses_mixtures_that_differ_between_layers() {
        let mut model = load(experts_model()).unwrap();
        let reference::FeedForwardNetwork::Experts(mixture) =
            &mut model.layers_mut()[1].feed_forward
        else {
            panic!("the feed-forward network is a mixture of experts");
        };
        mixture.used_count = 1;
        match decoder_shape(&model, 8) {
            Err(DeviceError::Unsupported(reason)) => {
                assert!(reason.contains("differ between layers"), "{reason}");
            }
            Err(error) => panic!("{error}"),
            Ok(_) => panic!("mixtures of different shapes were accepted"),
        }
    }

    /// The packed experts and router hold the weights of the file, each
    /// expert at its multiple of the stride.
    #[test]
    fn packs_a_mixture_of_experts() {
        let mut bytes = experts_model().build();
        let mut seed = 0;
        let mut tensor = |suffix: &str| -> Vec<f32> {
            seed += 1;
            randomise_tensor(&mut bytes, &format!("blk.0.{suffix}.weight"), seed)
                .into_iter()
                .map(|value| value as f32)
                .collect()
        };
        let mut router = tensor("ffn_gate_inp");
        router.extend(tensor("ffn_gate_inp_shexp"));
        let gates = tensor("ffn_gate_exps");
        let ups = tensor("ffn_up_exps");
        let downs = tensor("ffn_down_exps");

        let model = ReferenceModel::load(ModelWeights::from_bytes(&bytes)).unwrap();
        let weights = model.weights();
        let reference::FeedForwardNetwork::Experts(mixture) = &model.layers()[0].feed_forward
        else {
            panic!("the feed-forward network is a mixture of experts");
        };

        router.resize(16 * 16, 0.0);
        assert_eq!(
            pack_router(weights, mixture, 16).unwrap(),
            pack_f16_matrix(16, 16, &router).unwrap()
        );

        let packed_bytes = |rows: u32, cols: u32, values: &[f32]| -> Vec<u8> {
            pack_f16_matrix(rows, cols, values)
                .unwrap()
                .iter()
                .flat_map(|word| word.to_le_bytes())
                .collect()
        };
        let (gate_up, down) = expert_matrices(mixture);
        // A stride beyond the 2048 bytes of a gate and up matrix, so that the
        // padding is seen.
        let packed = pack_experts(weights, &gate_up, MatrixFormat::F16, 2112).unwrap();
        assert_eq!(packed.len(), 4 * 2112);
        for (expert, packed) in packed.as_chunks::<2112>().0.iter().enumerate() {
            let range = expert * 32 * 16..(expert + 1) * 32 * 16;
            let rows = [&gates[range.clone()], &ups[range]].concat();
            assert_eq!(
                packed[..2048],
                packed_bytes(64, 16, &rows),
                "expert {expert}"
            );
            assert_eq!(packed[2048..], [0; 64]);
        }
        // Beginning at the second expert, as a later transfer does.
        let packed = pack_experts(weights, &down[1..], MatrixFormat::F16, 1024).unwrap();
        for (index, packed) in packed.as_chunks::<1024>().0.iter().enumerate() {
            let expert = index + 1;
            let rows = &downs[expert * 16 * 32..(expert + 1) * 16 * 32];
            assert_eq!(packed[..], packed_bytes(16, 32, rows), "expert {expert}");
        }
    }

    #[test]
    fn places_a_hybrid_model() {
        let model = load(hybrid_model()).unwrap();
        let shape = decoder_shape(&model, 20).unwrap();
        assert_eq!(shape.heads.context, 32);
        assert_eq!(shape.rotated_dimensions, 4);
        let delta_net = shape.delta_net.unwrap();
        assert_eq!(delta_net.projection_length(), 512 + 256 + 32);

        let states = [[0x100, 0x200], [0x300, 0x400]];
        let storage = MatrixStorage::default();
        let mut sizing = WeightLayout::default();
        sizing.reserve_model(storage, &model, 8, &states);
        let mut layout = WeightLayout::new(0x1000);
        let placed = layout.reserve_model(storage, &model, 8, &states);
        assert_eq!(layout.bytes, sizing.bytes);
        assert_eq!(placed.rope_table.addr, 0x1000);

        // The projections of each mixer form one product.
        let TokenMixer::DeltaNet(recurrent) = placed.layers[0].mixer else {
            panic!("layer 0 is recurrent");
        };
        assert_eq!([recurrent.ring, recurrent.state], states[0]);
        let products = adjacent_products(
            &[
                (recurrent.qkv, 512),
                (recurrent.gate, 256),
                (recurrent.alpha, 16),
                (recurrent.beta, 16),
            ],
            16,
        );
        assert_eq!((products.len(), products[0].rows), (1, 800));

        let TokenMixer::Attention(attention) = placed.layers[1].mixer else {
            panic!("layer 1 is an attention layer");
        };
        assert_eq!([attention.key_cache, attention.value_cache], states[1]);
        assert!(attention.query_norm.is_some() && attention.key_norm.is_some());
        assert_eq!(attention.qkv_bias, None);
        let products = adjacent_products(
            &[
                (attention.query, 32),
                (attention.key, 16),
                (attention.value, 16),
                (attention.output_gate.unwrap(), 32),
            ],
            16,
        );
        assert_eq!((products.len(), products[0].rows), (1, 96));
    }

    #[test]
    fn refuses_dimensions_that_are_not_whole_blocks() {
        // An embedding length of 8.
        let model = load(one_layer_model("qwen2")).unwrap();
        assert!(matches!(
            decoder_shape(&model, 8),
            Err(DeviceError::Unsupported(_))
        ));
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
    fn refuses_an_architecture_of_the_host_only() {
        let model = load(crate::reference::qwen4::tests::qwen4_model(true)).unwrap();
        match decoder_shape(&model, 8) {
            Err(DeviceError::Unsupported(reason)) => {
                assert!(reason.contains("qwen4exp"), "{reason}");
            }
            _ => panic!("the architecture is refused"),
        }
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
}
