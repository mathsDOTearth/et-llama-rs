//! Token generation on the ET-SoC-1 with the decoding operators of et-llm (the
//! `decode-rs` kernel image of `et-llm-k-rs`).
//!
//! [`DeviceModel::upload`] places the weights of a [`ReferenceModel`] in device
//! DRAM, quantised matrices as stored and others converted to f16 (see
//! [`MatrixStorage`]), then evaluates one sequence, a token or a batch of
//! prompt tokens at a time, with its key/value cache held on the device. The
//! launches of each token are those of an [`et_llm::decoder::Decoder`]: in
//! every layer, RMS normalisation, the token mixer, its output projection with
//! the residual, the feed-forward normalisation, the gate/up product, SwiGLU
//! and the down projection with the residual; then, when logits are required,
//! the final normalisation and the output projection. The mixer of a layer is
//! an attention (the QKV product, the head norms of models that have them, the
//! rotary embedding with the cache append, attention and, in Qwen3.5, the
//! output gate) or a Gated DeltaNet (the projections, the short convolution,
//! the delta rule and the output gate). In a model with mixtures of experts the
//! router and the selection of the experts precede the gate/up products, which,
//! like the down products, are computed for the chosen experts and the shared
//! expert, and the outputs are added with the routing weights. In a model with
//! hyper-connections (Qwen 4) a mixer of the residual streams takes the place
//! of each normalisation, and one layer begins with the injection of an n-gram
//! embedding. The embedding of each token is converted on the host and written
//! to every residual stream, the rows of the n-gram table that the token
//! selects are converted likewise and written beside it, and the logits are
//! read back to the host.
//!
//! By default the operators of a token run as the phases of one program
//! ([`DecodeSchedule::Program`]), separated by device-wide barriers, rather
//! than as one launch each ([`DecodeSchedule::Launches`]); see
//! [`DeviceModel::set_schedule`]. In a batch the matrix-vector products become
//! matrix-matrix products, which read each weight once for all tokens, those of
//! a routed expert for the tokens that select it; the other operators are one
//! phase for all tokens ([`DeviceModel::evaluate_batch`]).
//!
//! # Prediction
//!
//! The multi-token prediction layer of Qwen 4 ([`crate::reference::prediction`]),
//! placed on request ([`DeviceCapacity::draft_length`]), proposes the tokens
//! that follow the next one ([`DeviceModel::draft`]). The model evaluates the
//! next token and the proposals in one step ([`DeviceModel::evaluate_trial`]),
//! whose logits show how many of them it would have chosen; the others are
//! withdrawn ([`DeviceModel::withdraw`]). The step costs less than one step for
//! each of its tokens, since every weight is read once.
//!
//! Tokens copied from repeated text ([`crate::repetition`]) are evaluated
//! likewise ([`DeviceCapacity::copy_length`]), with any model.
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
//! expert form one matrix, always in f16. The bottleneck of a stream mixer
//! and the logits of the weights of the streams form one product, followed by
//! rows of zeros up to a whole block of rows.
//!
//! # Context
//!
//! The indexer of sparse attention is evaluated only when the capacity
//! exceeds the context in which attention reads every earlier token
//! ([`IndexerShape::is_effective`](crate::model::IndexerShape::is_effective)).
//! Within it the result does not depend on the indexer, whose weights are then
//! not placed on the device. The projections of the indexer form one product.
//!
//! # Several cards
//!
//! A model may be divided by layers between several cards
//! ([`DeviceModel::upload_parts`]), each of which holds the weights, the caches
//! and the recurrent state of its own layers. The parts of a step run one after
//! the other; the residual of every token passes from one card to the next
//! through the host, 4 bytes for each element of each stream. The logits are
//! those of the undivided model bit for bit, when each card has the same number
//! of shires. The division adds the memory of the cards and does not shorten the
//! evaluation of a token. The n-gram embedding is written to the card that has
//! the layer of its injection; the output projection and the prediction layer are
//! on the last card. [`divide_layers`] chooses the division from the memory of
//! each card. Two parts may be placed on one card, which serves for tests.
//!
//! # Several sequences
//!
//! The device holds the state of one sequence. [`DeviceModel::select_sequence`]
//! exchanges it for that of another, which the host keeps meanwhile: the
//! recurrent state, and the caches as far as they are occupied. The time of an
//! exchange is that of the transfers, small against the evaluation of a long
//! prompt, and neither the programs nor the device memory depend on the number
//! of sequences.
//!
//! # Memory
//!
//! Every weight of a part is placed in one region of device DRAM, which is
//! evicted from the device caches once after upload: the operators read weights
//! without invalidating them. The caches, the activations and the attention
//! workspace are allocated after it, and the recurrent state of the Gated
//! DeltaNet layers (the latest projections and the state matrices) and of the
//! n-gram injection (its latest gated values), and the keys of the indexers, in
//! one region that is likewise evicted once. The table of the n-gram embedding
//! remains in the mapped file on the host. The allocator of [`Device`] does not
//! free, so a model occupies its memory for the lifetime of the device handle.

use std::fmt;
use std::ops::Range;

use et_llm::abi::{DECODE_BLOCK, MATMUL_MAX_TOKENS};
use et_llm::decode::{
    DecodeLauncher, DeltaRuleShape, DeviceMatrix, GateActivation, HeadShape, IndexerShape,
    LaunchProfile, MatrixArray, MatrixFormat, MatvecSplitPolicy, RopeStyle,
    pack_convolution_kernel, pack_f16_matrix, pack_q4_k_matrix, pack_q6_k_matrix, pack_q8_0_matrix,
    rope_table,
};
use et_llm::decoder::{
    AttentionLayer, DecodeSchedule, Decoder, DecoderCapacity, DecoderLayer, DecoderShape,
    DecoderWeights, DeltaNetLayer, DeltaNetShape, FeedForward, IndexerLayer, MixtureLayer,
    MixtureShape, NgramInjection, NgramShape, OutputWeights, PrecedingResidual,
    PredictionActivations, PredictionWeights, ResidualInput, SharedExpert, StepPhaseTotal,
    StreamMixer, StreamShape, TokenMixer,
};
use et_soc1::transport::Transport;
use et_soc1::{Device, DeviceBuffer, DeviceRegion, LoadedKernel};
use rayon::prelude::*;

use crate::quantisation::HostFormat;
use crate::reference::prediction::PredictionLayer;
use crate::reference::qwen4::{self, NgramEmbedding};
use crate::reference::{self, ReferenceError, ReferenceModel};
use crate::weights::{Matrix, ModelWeights, shared_quantised_format};

/// Alignment of each tensor within the weight region: one cache line.
const TENSOR_ALIGNMENT: u64 = 64;

/// Rows of a weight matrix converted and written per upload.
const UPLOAD_ROWS: usize = 4096;

/// Greatest size, in bytes, of the packed matrices of experts written per
/// upload, unless one matrix alone exceeds it.
const EXPERT_UPLOAD_BYTES: u64 = 64 << 20;

/// Memory of a card that [`divide_layers`] leaves free in each part, for the
/// activations, the workspaces of attention and the programs, which grow with
/// the batch and not with the number of layers.
pub const WORKING_MEMORY_BYTES: u64 = 1 << 30;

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

    /// Every row of a matrix of `rows` rows, then rows beyond its end, which
    /// are packed as zeros, up to a multiple of [`DECODE_BLOCK`].
    fn padded(rows: usize) -> Self {
        Self::all(rows.next_multiple_of(DECODE_BLOCK as usize))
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

/// Device addresses of the sequence state of one layer.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct LayerState {
    /// The key and value caches of an attention, or the ring and the state
    /// matrices of a Gated DeltaNet.
    mixer: [u64; 2],
    /// The open keys and the block keys of the indexer of an attention; `None`
    /// when it is not evaluated.
    indexer: Option<[u64; 2]>,
}

/// Device addresses of the state of a sequence in one part of a model.
struct SequenceState {
    /// The state of each layer of the part.
    layers: Vec<LayerState>,
    /// The state of the prediction layer, `None` when it is not evaluated.
    prediction: Option<LayerState>,
    /// The ring of the n-gram injection; unused in a model without one.
    ngram_ring: u64,
}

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

    /// Reserves the weights with which one part of a model reads the residual:
    /// `norm` and, in a model with hyper-connections, the matrices of `mixer`.
    fn reserve_input(
        &mut self,
        storage: MatrixStorage,
        norm: &[f32],
        mixer: Option<&qwen4::StreamMixer>,
    ) -> ResidualInput {
        let norm = self.reserve_vector(norm.len());
        let Some(mixer) = mixer else {
            return ResidualInput::Norm(norm);
        };
        let down = down_matrices(mixer);
        let down_rows: usize = down.iter().map(|matrix| matrix.output_length).sum();
        ResidualInput::Streams(StreamMixer {
            norm,
            down: self.reserve_matrix(
                storage.format(&down),
                RowSelection::padded(down_rows).count,
                mixer.down.input_length,
            ),
            up: self.reserve_product(storage, &[&mixer.up]),
        })
    }

    /// Reserves the weights of `ngram`, whose ring is at `ring`.
    fn reserve_injection(
        &mut self,
        storage: MatrixStorage,
        ngram: &NgramEmbedding,
        ring: u64,
    ) -> NgramInjection {
        let projections = [&ngram.key, &ngram.value]
            .map(|matrix| (storage.format(&[matrix]), matrix.output_length));
        let placed = self.reserve_runs(&projections, ngram.key.input_length);
        NgramInjection {
            key: placed[0],
            value: placed[1],
            key_norm: self.reserve_vector(ngram.key_norm.len()),
            query_norm: self.reserve_vector(ngram.query_norm.len()),
            convolution_norm: self.reserve_vector(ngram.convolution_norm.len()),
            convolution: self.reserve_vector(ngram.convolution.len()),
            ring,
        }
    }

    /// Reserves the weights of `indexer`, the state of which is at
    /// `[open_keys, block_keys]`.
    fn reserve_indexer(
        &mut self,
        storage: MatrixStorage,
        indexer: &qwen4::Indexer,
        [open_keys, block_keys]: [u64; 2],
    ) -> IndexerLayer {
        let projections = [&indexer.key, &indexer.query]
            .map(|matrix| (storage.format(&[matrix]), matrix.output_length));
        let placed = self.reserve_runs(&projections, indexer.key.input_length);
        IndexerLayer {
            key: placed[0],
            query: placed[1],
            key_norm: self.reserve_vector(indexer.key_norm.len()),
            query_norm: self.reserve_vector(indexer.query_norm.len()),
            open_keys,
            block_keys,
        }
    }

    /// Reserves the weights of `layer` of `reference`, whose sequence state is
    /// at `state`; `injection` is that at the beginning of the layer.
    fn reserve_layer(
        &mut self,
        storage: MatrixStorage,
        reference: &ReferenceModel,
        layer: &reference::Layer,
        injection: Option<NgramInjection>,
        state: LayerState,
    ) -> DecoderLayer {
        let embedding_length = reference.config().embedding_length as usize;
        let head_length = reference.config().key_length as usize;
        let mixer_input =
            self.reserve_input(storage, &layer.mixer_norm, layer.mixer_streams.as_ref());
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
                let [key_cache, value_cache] = state.mixer;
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
                    indexer: attention
                        .indexer
                        .as_ref()
                        .zip(state.indexer)
                        .map(|(indexer, keys)| self.reserve_indexer(storage, indexer, keys)),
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
                let [ring, state] = state.mixer;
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
            injection,
            mixer_input,
            mixer,
            feed_forward_input: self.reserve_input(
                storage,
                &layer.feed_forward_norm,
                layer.feed_forward_streams.as_ref(),
            ),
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

    /// Reserves the weights of the prediction layer of `reference`, whose
    /// sequence state is at `state`.
    fn reserve_prediction(
        &mut self,
        storage: MatrixStorage,
        reference: &ReferenceModel,
        prediction: &PredictionLayer,
        state: LayerState,
    ) -> PredictionWeights {
        let [embedding_projection, residual_projection] = projection_halves(prediction)
            .expect("decoder_shape has checked the projection")
            .map(|matrix| self.reserve_product(storage, &[&matrix]));
        PredictionWeights {
            embedding_norm: self.reserve_vector(prediction.embedding_norm.len()),
            residual_norm: self.reserve_vector(prediction.residual_norm.len()),
            embedding_projection,
            residual_projection,
            layer: self.reserve_layer(storage, reference, &prediction.layer, None, state),
            output_input: self.reserve_input(
                storage,
                &prediction.output_norm,
                Some(&prediction.output_streams),
            ),
        }
    }

    /// Reserves the weights of the output projection of `reference` and of the
    /// normalisation that precedes it.
    fn reserve_output(
        &mut self,
        storage: MatrixStorage,
        reference: &ReferenceModel,
    ) -> OutputWeights {
        OutputWeights {
            input: self.reserve_input(storage, reference.output_norm(), reference.output_streams()),
            projection: self.reserve_product(storage, &[reference.output()]),
        }
    }

    /// Reserves the weights of the layers `range` of `reference`, those of the
    /// output projection if the last layer is among them, and a rotary table
    /// of `rope_elements` elements; `state` holds the addresses of the sequence
    /// state of these layers. The weights of the prediction layer are reserved
    /// only if it has a state.
    fn reserve_part(
        &mut self,
        storage: MatrixStorage,
        reference: &ReferenceModel,
        range: &Range<usize>,
        rope_elements: usize,
        state: &SequenceState,
    ) -> (DecoderWeights, Option<PredictionWeights>) {
        let weights = DecoderWeights {
            rope_table: DeviceRegion {
                addr: self.reserve_vector(rope_elements),
                size: rope_elements as u64 * 4,
            },
            output: (range.end == reference.layers().len())
                .then(|| self.reserve_output(storage, reference)),
            layers: range
                .clone()
                .zip(&state.layers)
                .map(|(index, &layer_state)| {
                    let layer = &reference.layers()[index];
                    let injection = injection_at(reference, index)
                        .map(|ngram| self.reserve_injection(storage, ngram, state.ngram_ring));
                    self.reserve_layer(storage, reference, layer, injection, layer_state)
                })
                .collect(),
        };
        let prediction = reference
            .prediction()
            .zip(state.prediction)
            .map(|(layer, state)| self.reserve_prediction(storage, reference, layer, state));
        (weights, prediction)
    }
}

/// The numbers of tokens for which a [`DeviceModel`] has room.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DeviceCapacity {
    /// Positions of the context.
    pub positions: usize,
    /// Tokens evaluated in one step, from 1 to [`MATMUL_MAX_TOKENS`].
    pub batch_length: usize,
    /// Tokens that the prediction layer of the model proposes for one step
    /// ([`DeviceModel::draft`]), below `batch_length`; zero to evaluate no
    /// prediction layer.
    pub draft_length: usize,
    /// Tokens copied from repeated text that may be evaluated in one step with
    /// the token before them, below `batch_length`; zero for none. Requires no
    /// prediction layer.
    pub copy_length: usize,
    /// Tokens of the vocabulary, from the first, that the prediction layer may
    /// propose, rounded up to a multiple of [`DECODE_BLOCK`] and limited to the
    /// vocabulary. The output projection of a proposal reads only their rows.
    /// The tokens that byte-pair encoding adds late, which are the rarer ones,
    /// have the highest indices.
    pub draft_vocabulary: usize,
}

impl DeviceCapacity {
    /// Room for `positions` positions, evaluated in steps of up to
    /// `batch_length` tokens, none of them proposed; if a number of proposals
    /// is set, they are of the whole vocabulary.
    pub const fn new(positions: usize, batch_length: usize) -> Self {
        Self {
            positions,
            batch_length,
            draft_length: 0,
            copy_length: 0,
            draft_vocabulary: usize::MAX,
        }
    }

    /// Tokens of a step that may be withdrawn: those proposed, and that which
    /// they follow.
    fn trial_length(&self) -> usize {
        match self.draft_length.max(self.copy_length) {
            0 => 0,
            count => count + 1,
        }
    }
}

/// The progress of the prediction layer, which evaluates each token with the
/// residual that the model computed for the token before it. A token can
/// therefore be evaluated once the model has evaluated its predecessor, and must
/// be before the next step of the model replaces the residuals.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
struct PredictionProgress {
    /// Positions evaluated from the residuals of the model.
    evaluated: usize,
    /// Index, within the last step of the model, of the token at the position
    /// before `evaluated`.
    preceding_row: u32,
    /// Tokens that the model has evaluated and the layer has not, from position
    /// `evaluated` onwards.
    pending: Vec<u32>,
    /// The token at position `evaluated - 1` where the layer is one token ahead
    /// of the model, and has thus evaluated a token that the model may not be
    /// given.
    ahead: Option<u32>,
}

impl PredictionProgress {
    /// The tokens to evaluate so that the layer has evaluated `next` after
    /// those of the model, and the residuals to evaluate them with, if there
    /// are any. An earlier evaluation at the position of `next` is repeated if
    /// it was of another token, or if `repeat`.
    fn outstanding(
        &mut self,
        next: Option<u32>,
        repeat: bool,
    ) -> Option<(Vec<u32>, PrecedingResidual)> {
        if let (Some(ahead), Some(next)) = (self.ahead, next) {
            if ahead == next && !repeat {
                return None;
            }
            self.ahead = None;
            self.evaluated -= 1;
            self.preceding_row = self.preceding_row.saturating_sub(1);
        }
        let mut tokens = self.pending.clone();
        tokens.extend(next);
        if tokens.is_empty() {
            return None;
        }
        let preceding = match self.evaluated {
            0 => PrecedingResidual::Zero,
            _ => PrecedingResidual::Model(self.preceding_row),
        };
        Some((tokens, preceding))
    }

    /// Records the evaluation of the `count` tokens of
    /// [`outstanding`](Self::outstanding) for `next`.
    fn record_prediction(&mut self, count: usize, next: Option<u32>) {
        // The first token of a sequence has no preceding residual.
        let rows = count - usize::from(self.evaluated == 0);
        self.preceding_row += rows as u32;
        self.evaluated += count;
        self.pending.clear();
        self.ahead = next;
    }

    /// Records a step of the model over `tokens`, the first of which the layer
    /// has evaluated.
    fn record_step(&mut self, tokens: &[u32]) {
        self.preceding_row = 0;
        self.pending.clear();
        self.pending.extend_from_slice(&tokens[1..]);
        self.ahead = None;
    }

    /// Records the withdrawal of the last `count` tokens of the model.
    fn withdraw(&mut self, count: usize) {
        self.pending.truncate(self.pending.len() - count);
    }
}

/// The last step of a model in which tokens can be withdrawn.
#[derive(Clone, Debug, Default)]
struct TrialStep {
    tokens: Vec<u32>,
    /// [`DeviceModel::preceding_tokens`] before the step.
    preceding_tokens: Vec<u32>,
}

/// The placement of consecutive layers of a model on one card.
pub struct PartPlacement<'a, Tr: Transport> {
    /// The card.
    pub device: &'a Device<Tr>,
    /// The `decode-rs` image loaded on it.
    pub kernel: &'a LoadedKernel,
    /// The operators run on shires `0 .. n_shires`.
    pub n_shires: u32,
    /// Number of layers, at least one, which follow those of the placement
    /// before.
    pub layer_count: usize,
}

/// Consecutive layers of a model on one card, with their caches and their
/// recurrent state. The last part also holds the output projection and the
/// prediction layer, if one is evaluated.
pub struct ModelPart<'a, Tr: Transport> {
    device: &'a Device<Tr>,
    decoder: Decoder<'a, Tr>,
    layers: Range<usize>,
    weight_bytes: u64,
    quantised_bytes: u64,
    cache_bytes: u64,
    recurrent_state_bytes: u64,
    indexer_state_bytes: u64,
    /// The regions `(address, bytes)` of the state that a later token
    /// overwrites as a whole: the state matrices, which are contiguous, and the
    /// open keys of the indexers.
    overwritten_regions: Vec<(u64, usize)>,
    /// The rings of the convolutions, of which a later token overwrites a row.
    rings: Vec<HistoryRing>,
    /// The regions of the state to which each position adds: the keys and the
    /// values of each head, and the block keys of the indexers.
    appended_regions: Vec<AppendedRegion>,
}

/// A region of the state of a sequence of which the first `n` positions occupy
/// the beginning, in units of several positions.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct AppendedRegion {
    address: u64,
    /// Positions of one unit.
    unit_positions: usize,
    /// Bytes of one unit.
    unit_bytes: usize,
}

impl AppendedRegion {
    /// Bytes that hold the first `positions` positions.
    fn occupied_bytes(&self, positions: usize) -> usize {
        positions.div_ceil(self.unit_positions) * self.unit_bytes
    }
}

/// A ring of the state that holds the row of the token at position `p` in row
/// `p % row_count`, and of which later tokens read those of the latest.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct HistoryRing {
    address: u64,
    row_count: usize,
    row_bytes: usize,
    /// Number of tokens before a token whose rows it reads, below `row_count`.
    history_length: usize,
}

impl HistoryRing {
    /// The regions `(address, bytes)` that hold the rows read by the token at
    /// `position` and by those after it, except the rows that these write
    /// themselves: one region, or two about the end of the ring.
    fn history(&self, position: usize) -> impl Iterator<Item = (u64, usize)> + use<> {
        let ring = *self;
        let count = position.min(ring.history_length);
        let first = (position - count) % ring.row_count;
        let before_end = count.min(ring.row_count - first);
        [(first, before_end), (0, count - before_end)]
            .into_iter()
            .filter(|&(_, rows)| rows > 0)
            .map(move |(row, rows)| {
                (
                    ring.address + (row * ring.row_bytes) as u64,
                    rows * ring.row_bytes,
                )
            })
    }
}

/// The regions of a key or value cache at `address`, one for each head: both
/// layouts keep the positions of a head in blocks of [`DECODE_BLOCK`].
fn head_cache_regions(shape: &HeadShape, address: u64) -> impl Iterator<Item = AppendedRegion> {
    let head_bytes = shape.cache_bytes() / u64::from(shape.kv_heads);
    let unit_bytes = head_bytes / u64::from(shape.context / DECODE_BLOCK);
    (0..u64::from(shape.kv_heads)).map(move |head| AppendedRegion {
        address: address + head * head_bytes,
        unit_positions: DECODE_BLOCK as usize,
        unit_bytes: unit_bytes as usize,
    })
}

/// A model placed on one card or divided by layers between several, together
/// with the key/value cache and the recurrent state of one sequence. Those of
/// other sequences are held on the host
/// ([`select_sequence`](DeviceModel::select_sequence)).
pub struct DeviceModel<'a, Tr: Transport> {
    reference: &'a ReferenceModel,
    /// The parts in the order of their layers, at least one.
    parts: Vec<ModelPart<'a, Tr>>,
    capacity: DeviceCapacity,
    position: usize,
    /// The most recent tokens, the latest last, as far as the n-gram embedding
    /// of the next one depends on them.
    preceding_tokens: Vec<u32>,
    /// The embeddings of the tokens of the current step, each once for each
    /// residual stream.
    embedding: Vec<f32>,
    /// The n-gram embeddings of the tokens of the current step; empty in a
    /// model without one.
    ngram_embedding: Vec<f32>,
    /// The residuals of the current step on their way from one part to the
    /// next, as stored on the device.
    residual_bytes: Vec<u8>,
    logits: Vec<f32>,
    /// The encoding of `logits` read from the device.
    logit_bytes: Vec<u8>,
    /// Progress of the prediction layer; `None` when none is evaluated.
    prediction: Option<PredictionProgress>,
    /// The tokens of the last step that remain and may be withdrawn.
    trial: TrialStep,
    /// See [`set_draft_threshold`](Self::set_draft_threshold).
    draft_threshold: f32,
    saved: Option<SavedState>,
    /// The index of the sequence on the device.
    selected: usize,
    /// The other sequences by index; `None` for one without evaluated tokens.
    detached: Vec<Option<DetachedSequence>>,
}

/// A sequence that [`DeviceModel::select_sequence`] has moved to the host.
struct DetachedSequence {
    /// The state at its last position.
    present: SavedState,
    /// The state to which [`DeviceModel::restore`] returns.
    saved: Option<SavedState>,
    /// The contents of the appended regions up to the last position, those of
    /// the first part first.
    appended: Vec<Vec<u8>>,
}

/// A copy of the state of a sequence but for the regions to which later tokens
/// only append, made by [`DeviceModel::save`].
struct SavedState {
    position: usize,
    preceding_tokens: Vec<u32>,
    /// The residual that the model computed for the last token, on which the
    /// evaluation of the next by the prediction layer depends; empty at
    /// position zero and without a prediction layer.
    residual: Vec<u8>,
    /// The contents of each of the regions that later tokens overwrite, those
    /// of the first part first.
    regions: Vec<Vec<u8>>,
}

/// The projections of the embedding and of a residual stream that the
/// projection of `prediction` joins, or `None` when its format does not divide
/// between them.
fn projection_halves(prediction: &PredictionLayer) -> Option<[Matrix; 2]> {
    let (embedding, residual) = prediction
        .projection
        .split_columns(prediction.projection.output_length)?;
    Some([embedding, residual])
}

/// The matrices of the product of the normalised streams in `mixer`: the
/// bottleneck and, for a part of a layer, the logits of the weights with which
/// its output is added to the streams.
fn down_matrices(mixer: &qwen4::StreamMixer) -> Vec<&Matrix> {
    [Some(&mixer.down), mixer.inject.as_ref()]
        .into_iter()
        .flatten()
        .collect()
}

/// The n-gram embedding of `reference` if it enters at layer `index`.
fn injection_at(reference: &ReferenceModel, index: usize) -> Option<&NgramEmbedding> {
    reference
        .ngram()
        .filter(|ngram| ngram.shape.layer == index as u64)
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

/// The feed-forward length of the dense networks of `layers` and of the
/// prediction layer `prediction`, zero if every network is a mixture, and the
/// shape of the mixtures, if there are any.
fn feed_forward_shape(
    layers: &[reference::Layer],
    prediction: Option<&reference::Layer>,
) -> Result<(u32, Option<MixtureShape>), DeviceError> {
    if layers.is_empty() {
        return Err(DeviceError::Unsupported(
            "a model without layers".to_owned(),
        ));
    }
    let mut dense_length = None;
    let mut mixture = None;
    for layer in layers.iter().chain(prediction) {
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

/// The dimensions of `reference` on the device, with a cache of the positions
/// of `capacity`, rounded up to a multiple of [`DECODE_BLOCK`].
fn decoder_shape(
    reference: &ReferenceModel,
    capacity: DeviceCapacity,
) -> Result<DecoderShape, DeviceError> {
    let batch_length = capacity.batch_length as u32;
    // Tokens that a step may repeat after they are withdrawn.
    let repeated = capacity.trial_length().saturating_sub(1) as u32;
    let prediction = if capacity.draft_length == 0 {
        None
    } else {
        let prediction = reference.prediction().ok_or_else(|| {
            DeviceError::Unsupported("proposals by a model without a prediction layer".to_owned())
        })?;
        if projection_halves(prediction).is_none() {
            return Err(DeviceError::Unsupported(format!(
                "a prediction layer with a projection in {:?}",
                prediction.projection.format
            )));
        }
        Some(&prediction.layer)
    };
    let capacity = capacity.positions;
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
    let (feed_forward_length, mixture) = feed_forward_shape(reference.layers(), prediction)?;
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
    let sigmoid_gate = reference.layers().iter().any(|layer| {
        matches!(&layer.mixer, reference::TokenMixer::DeltaNet(delta_net) if delta_net.sigmoid_gate)
    });
    let delta_net = config.recurrent.as_ref().map(|recurrent| {
        let shape = &recurrent.shape;
        DeltaNetShape {
            heads: DeltaRuleShape {
                key_heads: shape.key_heads as u32,
                value_heads: shape.value_heads as u32,
                head_length: shape.head_length as u32,
            },
            convolution_length: shape.convolution_length as u32,
            // A multiple of the batch, so that batches in sequence from
            // position zero do not pass the end of the ring.
            ring_rows: (shape.convolution_length as u32 + batch_length - 1)
                .next_multiple_of(batch_length),
            epsilon: reference.rms_norm_epsilon(),
            gate_activation: if sigmoid_gate {
                GateActivation::Sigmoid
            } else {
                GateActivation::Silu
            },
        }
    });
    let streams = match &config.hyper_connections {
        None => None,
        Some(shape) => Some(StreamShape {
            count: shape.stream_count as u32,
            rank: whole_blocks("rank of the stream mixers", shape.rank as usize)?,
        }),
    };
    let ngram = match reference.ngram().map(|ngram| &ngram.shape) {
        None => None,
        Some(shape) => {
            let kernel_length = shape.convolution_length as u32;
            let dilation = shape.ngram_length() as u32;
            Some(NgramShape {
                input_length: whole_blocks("n-gram embedding length", shape.embedding_length())?,
                kernel_length,
                dilation,
                ring_rows: (kernel_length - 1) * dilation + 1 + repeated,
            })
        }
    };
    let indexer = config
        .indexer
        .filter(|indexer| indexer.is_effective(capacity as u64))
        .map(|indexer| -> Result<IndexerShape, DeviceError> {
            let dimension = |name: &str, value: u64| {
                u32::try_from(value)
                    .map_err(|_| DeviceError::Unsupported(format!("{name} {value} of the indexer")))
            };
            let block_length = dimension("block length", indexer.block_length)?;
            Ok(IndexerShape {
                query_heads: dimension("head count", indexer.head_count)?,
                key_length: whole_blocks("indexer key length", indexer.key_length as usize)?,
                block_length,
                open_blocks: 1 + repeated.div_ceil(block_length),
                block_count: dimension("block count", indexer.block_count)?,
                context,
            })
        })
        .transpose()?;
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
        streams,
        ngram,
        indexer,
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
/// the matrix, or converted to f16. Rows beyond the end of the matrix are
/// zero, which every format represents by zero bytes.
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
                if row < matrix.output_length {
                    matrix.dequantise_row(weights, row, row_values);
                }
            }
            let words = pack_f16_matrix(DECODE_BLOCK, cols as u32, &values)?;
            return Ok(words.iter().flat_map(|word| word.to_le_bytes()).collect());
        }
        MatrixFormat::Q8_0 => pack_q8_0_matrix,
        MatrixFormat::Q4_K => pack_q4_k_matrix,
        MatrixFormat::Q6_K => pack_q6_k_matrix,
        other => unreachable!("MatrixStorage::format chooses no {other:?} matrices"),
    };
    let row_bytes = matrix.row(weights, 0).len();
    let mut tensor = vec![0_u8; block * row_bytes];
    for (row, bytes) in block_rows.zip(tensor.chunks_exact_mut(row_bytes)) {
        if row < matrix.output_length {
            bytes.copy_from_slice(matrix.row(weights, row));
        }
    }
    pack(DECODE_BLOCK, cols as u32, &tensor)
}

/// Writes the rows of `matrix` that `rows` selects, a multiple of
/// [`DECODE_BLOCK`], at `destination`, in its format, those beyond the end of
/// the matrix as zeros. Every layout places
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
/// `destination`, the last followed by rows of zeros up to a multiple of
/// [`DECODE_BLOCK`]; the others have whole blocks of rows.
fn upload_product<Tr: Transport>(
    device: &Device<Tr>,
    weights: &ModelWeights,
    matrices: &[&Matrix],
    destination: DeviceMatrix,
) -> Result<(), DeviceError> {
    let mut first_row = 0_usize;
    for matrix in matrices {
        debug_assert!(first_row.is_multiple_of(DECODE_BLOCK as usize));
        let offset = destination
            .format
            .matrix_bytes(first_row as u32, matrix.input_length as u32);
        upload_rows(
            device,
            weights,
            matrix,
            RowSelection::padded(matrix.output_length),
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

/// Writes `norm` and the matrices of `mixer`, given as for
/// [`WeightLayout::reserve_input`], at the addresses of `placed`.
fn upload_input<Tr: Transport>(
    device: &Device<Tr>,
    weights: &ModelWeights,
    norm: &[f32],
    mixer: Option<&qwen4::StreamMixer>,
    placed: &ResidualInput,
) -> Result<(), DeviceError> {
    match (mixer, placed) {
        (None, &ResidualInput::Norm(address)) => Ok(device.upload_slice(norm, address)?),
        (Some(mixer), ResidualInput::Streams(placed)) => {
            device.upload_slice(norm, placed.norm)?;
            upload_product(device, weights, &down_matrices(mixer), placed.down)?;
            upload_product(device, weights, &[&mixer.up], placed.up)
        }
        _ => unreachable!("reserve_input keeps the kind of the residual"),
    }
}

/// Writes the weights of `ngram` at the addresses of `placed`.
fn upload_injection<Tr: Transport>(
    device: &Device<Tr>,
    weights: &ModelWeights,
    ngram: &NgramEmbedding,
    placed: &NgramInjection,
) -> Result<(), DeviceError> {
    upload_product(device, weights, &[&ngram.key], placed.key)?;
    upload_product(device, weights, &[&ngram.value], placed.value)?;
    let convolution =
        pack_convolution_kernel(&ngram.convolution, ngram.shape.convolution_length as u32)?;
    for (vector, address) in [
        (&ngram.key_norm, placed.key_norm),
        (&ngram.query_norm, placed.query_norm),
        (&ngram.convolution_norm, placed.convolution_norm),
        (&convolution, placed.convolution),
    ] {
        device.upload_slice(vector, address)?;
    }
    Ok(())
}

/// Writes the weights of `indexer` at the addresses of `placed`.
fn upload_indexer<Tr: Transport>(
    device: &Device<Tr>,
    weights: &ModelWeights,
    indexer: &qwen4::Indexer,
    placed: &IndexerLayer,
) -> Result<(), DeviceError> {
    upload_product(device, weights, &[&indexer.key], placed.key)?;
    upload_product(device, weights, &[&indexer.query], placed.query)?;
    device.upload_slice(&indexer.key_norm, placed.key_norm)?;
    device.upload_slice(&indexer.query_norm, placed.query_norm)?;
    Ok(())
}

/// Writes the weights of `prediction`, the prediction layer of `reference`, at
/// the addresses of `placed`.
fn upload_prediction<Tr: Transport>(
    device: &Device<Tr>,
    reference: &ReferenceModel,
    prediction: &PredictionLayer,
    placed: &PredictionWeights,
) -> Result<(), DeviceError> {
    let weights = reference.weights();
    let [embedding, residual] =
        projection_halves(prediction).expect("decoder_shape has checked the projection");
    upload_product(device, weights, &[&embedding], placed.embedding_projection)?;
    upload_product(device, weights, &[&residual], placed.residual_projection)?;
    device.upload_slice(&prediction.embedding_norm, placed.embedding_norm)?;
    device.upload_slice(&prediction.residual_norm, placed.residual_norm)?;
    upload_layer(device, reference, &prediction.layer, &placed.layer)?;
    upload_input(
        device,
        weights,
        &prediction.output_norm,
        Some(&prediction.output_streams),
        &placed.output_input,
    )
}

/// Writes the weights of `layer` of `reference`, except those of an injection,
/// at the addresses of `placed`.
fn upload_layer<Tr: Transport>(
    device: &Device<Tr>,
    reference: &ReferenceModel,
    layer: &reference::Layer,
    placed: &DecoderLayer,
) -> Result<(), DeviceError> {
    let weights = reference.weights();
    let head_length = reference.config().key_length as usize;
    upload_input(
        device,
        weights,
        &layer.mixer_norm,
        layer.mixer_streams.as_ref(),
        &placed.mixer_input,
    )?;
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
            if let (Some(indexer), Some(placed)) = (&attention.indexer, &placed.indexer) {
                upload_indexer(device, weights, indexer, placed)?;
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
    upload_input(
        device,
        weights,
        &layer.feed_forward_norm,
        layer.feed_forward_streams.as_ref(),
        &placed.feed_forward_input,
    )?;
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

/// The tokens of a step whose logits are computed.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum StepLogits {
    None,
    LastToken,
    EveryToken,
}

/// The index of the greatest of `logits`, the first of several.
fn most_probable(logits: &[f32]) -> u32 {
    let greatest =
        logits
            .iter()
            .enumerate()
            .fold((0, f32::NEG_INFINITY), |greatest, (index, &logit)| {
                if logit > greatest.1 {
                    (index, logit)
                } else {
                    greatest
                }
            });
    greatest.0 as u32
}

/// The probability of the token `most_probable`, whose logit is the greatest
/// of `logits`.
fn greatest_probability(logits: &[f32], most_probable: u32) -> f32 {
    /// A logit further below the greatest contributes less than 1e-13 of it,
    /// and all those of a vocabulary less than the rounding of f32.
    const NEGLIGIBLE_DIFFERENCE: f32 = 30.0;
    let greatest = logits[most_probable as usize];
    let sum: f32 = logits
        .iter()
        .map(|&logit| logit - greatest)
        .filter(|&difference| difference > -NEGLIGIBLE_DIFFERENCE)
        .map(f32::exp)
        .sum();
    sum.recip()
}

/// Bytes of the open keys and of the block keys of one indexer, each padded to
/// whole cache lines.
fn indexer_state_bytes(shape: &IndexerShape) -> (u64, u64) {
    (
        shape.open_key_bytes().next_multiple_of(TENSOR_ALIGNMENT),
        shape.block_key_bytes().next_multiple_of(TENSOR_ALIGNMENT),
    )
}

/// Bytes of the ring of the n-gram injection, padded to whole cache lines; zero
/// without one.
fn ngram_ring_bytes(shape: &DecoderShape) -> u64 {
    shape.ngram.map_or(0, |ngram| {
        ngram
            .ring_bytes(shape.residual_length())
            .next_multiple_of(TENSOR_ALIGNMENT)
    })
}

/// Bytes of the ring and of the state matrices of one Gated DeltaNet layer,
/// each padded to whole cache lines.
fn recurrent_layer_bytes(shape: &DeltaNetShape) -> (u64, u64) {
    (
        shape.ring_bytes().next_multiple_of(TENSOR_ALIGNMENT),
        shape.state_bytes().next_multiple_of(TENSOR_ALIGNMENT),
    )
}

/// The ranges of `layer_counts` consecutive layers, which must make up the
/// `total` layers of a model.
fn layer_ranges(layer_counts: &[usize], total: usize) -> Result<Vec<Range<usize>>, DeviceError> {
    let mut end = 0;
    let ranges: Vec<Range<usize>> = layer_counts
        .iter()
        .map(|&count| {
            let start = end;
            end += count;
            start..end
        })
        .collect();
    if end != total || layer_counts.is_empty() || layer_counts.contains(&0) {
        return Err(DeviceError::Unsupported(format!(
            "a division of {total} layers into {layer_counts:?}"
        )));
    }
    Ok(ranges)
}

/// Bytes of the state of a sequence in `layer` on the device.
fn layer_state_bytes(shape: &DecoderShape, layer: &reference::Layer) -> u64 {
    match layer.mixer {
        reference::TokenMixer::Attention(_) => {
            let indexer_bytes = shape.indexer.map_or(0, |indexer| {
                let (open_key_bytes, block_key_bytes) = indexer_state_bytes(&indexer);
                open_key_bytes + block_key_bytes
            });
            2 * shape.heads.cache_bytes() + indexer_bytes
        }
        reference::TokenMixer::DeltaNet(_) => shape.delta_net.map_or(0, |delta_net| {
            let (ring_bytes, state_bytes) = recurrent_layer_bytes(&delta_net);
            ring_bytes + state_bytes
        }),
    }
}

/// Divides the layers of `reference` between cards with `available_bytes` of
/// free memory, one part for each: the number of layers of each part, in order,
/// for [`PartPlacement::layer_count`].
///
/// The weights read for a token bound the time of a part, so that the greatest
/// weight of a part is as small as possible, among the divisions in which every
/// part, with its caches and [`WORKING_MEMORY_BYTES`], fits its card.
///
/// # Errors
///
/// [`DeviceError::Unsupported`] when the model cannot be placed with
/// `capacity`, or no division fits.
pub fn divide_layers(
    reference: &ReferenceModel,
    capacity: DeviceCapacity,
    storage: MatrixStorage,
    available_bytes: &[u64],
) -> Result<Vec<usize>, DeviceError> {
    let shape = decoder_shape(reference, capacity)?;
    let layers = reference.layers();
    let unplaced = LayerState {
        mixer: [0; 2],
        indexer: shape.indexer.map(|_| [0; 2]),
    };
    // The bytes of the weights and of the state of the layers before each.
    let mut layout = WeightLayout::default();
    let mut state_bytes = 0;
    let mut preceding = vec![(0, 0)];
    for (index, layer) in layers.iter().enumerate() {
        let injection =
            injection_at(reference, index).map(|ngram| layout.reserve_injection(storage, ngram, 0));
        if injection.is_some() {
            state_bytes += ngram_ring_bytes(&shape);
        }
        layout.reserve_layer(storage, reference, layer, injection, unplaced);
        state_bytes += layer_state_bytes(&shape, layer);
        preceding.push((layout.bytes, state_bytes));
    }
    let mut last = WeightLayout::default();
    let mut last_state_bytes = 0;
    last.reserve_output(storage, reference);
    if let Some(prediction) = reference.prediction().filter(|_| capacity.draft_length > 0) {
        last.reserve_prediction(storage, reference, prediction, unplaced);
        last_state_bytes = layer_state_bytes(&shape, &prediction.layer);
    }
    let rope_bytes =
        4 * rope_table(&reference.rope().inverse_frequencies, shape.heads.context).len() as u64;

    // The weights of the layers `start..end`, if they fit a card.
    let part_weight = |start: usize, end: usize, available: u64| -> Option<u64> {
        let mut weight = preceding[end].0 - preceding[start].0;
        let mut state = preceding[end].1 - preceding[start].1;
        if end == layers.len() {
            weight += last.bytes;
            state += last_state_bytes;
        }
        (weight + state + rope_bytes + WORKING_MEMORY_BYTES <= available).then_some(weight)
    };
    // For each number of layers placed so far, the greatest weight of a part
    // and the layers of each part.
    let mut divisions: Vec<Option<(u64, Vec<usize>)>> = vec![None; layers.len() + 1];
    divisions[0] = Some((0, Vec::new()));
    for &available in available_bytes {
        divisions = (0..=layers.len())
            .map(|end| {
                (0..end)
                    .filter_map(|start| {
                        let (greatest, counts) = divisions[start].as_ref()?;
                        let weight = part_weight(start, end, available)?;
                        Some((weight.max(*greatest), start, counts))
                    })
                    .min_by_key(|&(greatest, ..)| greatest)
                    .map(|(greatest, start, counts)| {
                        let mut counts = counts.clone();
                        counts.push(end - start);
                        (greatest, counts)
                    })
            })
            .collect();
    }
    match divisions.pop().flatten() {
        Some((_, counts)) if !counts.is_empty() => Ok(counts),
        _ => {
            let gigabytes = |bytes: u64| bytes as f64 / 1.0e9;
            let (weights, state) = preceding[layers.len()];
            Err(DeviceError::Unsupported(format!(
                "a division of {} layers, {:.2} GB of weights and {:.2} GB of state, between \
                 cards with {:.2?} GB available, of which {:.2} GB each are kept for activations",
                layers.len(),
                gigabytes(weights + last.bytes),
                gigabytes(state + last_state_bytes),
                available_bytes
                    .iter()
                    .map(|&bytes| gigabytes(bytes))
                    .collect::<Vec<_>>(),
                gigabytes(WORKING_MEMORY_BYTES)
            )))
        }
    }
}

impl<'a, Tr: Transport> ModelPart<'a, Tr> {
    /// Places the layers `range` of `reference`, whose dimensions are `shape`,
    /// as `placement` specifies.
    fn upload(
        reference: &ReferenceModel,
        placement: &PartPlacement<'a, Tr>,
        range: Range<usize>,
        mut shape: DecoderShape,
        rope_values: &[f32],
        capacity: DeviceCapacity,
        storage: MatrixStorage,
    ) -> Result<Self, DeviceError> {
        if !range
            .clone()
            .any(|index| injection_at(reference, index).is_some())
        {
            shape.ngram = None;
        }
        let device = placement.device;
        let launcher = DecodeLauncher::new(device, placement.kernel, placement.n_shires)?;
        let layers = &reference.layers()[range.clone()];
        let is_last = range.end == reference.layers().len();
        let prediction = reference
            .prediction()
            .filter(|_| is_last && capacity.draft_length > 0);

        // The layout at address zero gives the size of the region.
        let mut layout = WeightLayout::default();
        let unplaced = LayerState {
            mixer: [0; 2],
            indexer: shape.indexer.map(|_| [0; 2]),
        };
        layout.reserve_part(
            storage,
            reference,
            &range,
            rope_values.len(),
            &SequenceState {
                layers: vec![unplaced; layers.len()],
                prediction: prediction.map(|_| unplaced),
                ngram_ring: 0,
            },
        );
        let weight_region = device.alloc(layout.bytes)?;

        // Evicted once, so that no dirty line left at its addresses by an
        // earlier process is written back over the recurrent state or the
        // keys of the indexers.
        let (ring_bytes, state_bytes) = shape
            .delta_net
            .map_or((0, 0), |delta_net| recurrent_layer_bytes(&delta_net));
        let recurrent_layers = layers
            .iter()
            .filter(|layer| matches!(layer.mixer, reference::TokenMixer::DeltaNet(_)))
            .count() as u64;
        let recurrent_bytes =
            recurrent_layers * (ring_bytes + state_bytes) + ngram_ring_bytes(&shape);
        let (open_key_bytes, block_key_bytes) = shape
            .indexer
            .map_or((0, 0), |indexer| indexer_state_bytes(&indexer));
        let attention_layers =
            layers.len() as u64 - recurrent_layers + u64::from(prediction.is_some());
        let indexer_bytes = attention_layers * (open_key_bytes + block_key_bytes);
        let evicted_bytes = recurrent_bytes + indexer_bytes;
        let mut evicted = 0;
        if evicted_bytes > 0 {
            evicted = device.alloc(evicted_bytes)?.addr;
            launcher.evict(evicted, evicted_bytes)?;
        }
        // The matrices of all layers, then the rings, then the indexers.
        let matrix_bytes = recurrent_layers * state_bytes;
        let mut next_matrices = evicted;
        let mut next_ring = evicted + matrix_bytes;
        let mut next_indexer = evicted + recurrent_bytes;
        let mut overwritten_regions = Vec::new();
        let mut appended_regions = Vec::new();
        let mut rings = Vec::new();
        if matrix_bytes > 0 {
            overwritten_regions.push((next_matrices, matrix_bytes as usize));
        }
        let mut place_state = |layer: &reference::Layer| -> Result<LayerState, DeviceError> {
            Ok(match layer.mixer {
                reference::TokenMixer::Attention(_) => {
                    let mixer = [
                        device.alloc(shape.heads.cache_bytes())?.addr,
                        device.alloc(shape.heads.cache_bytes())?.addr,
                    ];
                    for cache in mixer {
                        appended_regions.extend(head_cache_regions(&shape.heads, cache));
                    }
                    let indexer = shape.indexer.map(|indexer| {
                        let open_keys = next_indexer;
                        let block_keys = open_keys + open_key_bytes;
                        next_indexer += open_key_bytes + block_key_bytes;
                        overwritten_regions.push((open_keys, open_key_bytes as usize));
                        // The keys of 16 consecutive blocks are interleaved.
                        let unit_positions = DECODE_BLOCK * indexer.block_length;
                        appended_regions.push(AppendedRegion {
                            address: block_keys,
                            unit_positions: unit_positions as usize,
                            unit_bytes: et_llm::abi::block_key_bytes(
                                unit_positions,
                                indexer.block_length,
                                indexer.key_length,
                            ) as usize,
                        });
                        [open_keys, block_keys]
                    });
                    LayerState { mixer, indexer }
                }
                reference::TokenMixer::DeltaNet(_) => {
                    let mixer = [next_ring, next_matrices];
                    next_ring += ring_bytes;
                    next_matrices += state_bytes;
                    rings.extend(shape.delta_net.map(|delta_net| {
                        let convolution = delta_net.convolution();
                        HistoryRing {
                            address: mixer[0],
                            row_count: convolution.ring_rows as usize,
                            row_bytes: convolution.stride as usize * size_of::<f32>(),
                            history_length: convolution.kernel_length.saturating_sub(1) as usize,
                        }
                    }));
                    LayerState {
                        mixer,
                        indexer: None,
                    }
                }
            })
        };
        let layer_states = layers
            .iter()
            .map(&mut place_state)
            .collect::<Result<Vec<_>, _>>()?;
        let prediction_state = prediction
            .map(|prediction| place_state(&prediction.layer))
            .transpose()?;
        rings.extend(shape.ngram.map(|ngram| {
            let convolution = ngram.convolution();
            HistoryRing {
                address: next_ring,
                row_count: convolution.ring_rows as usize,
                row_bytes: shape.residual_length() as usize * size_of::<f32>(),
                history_length: convolution.span() as usize - 1,
            }
        }));
        let state = SequenceState {
            layers: layer_states,
            prediction: prediction_state,
            ngram_ring: next_ring,
        };

        // Convert and write the weights.
        let mut layout = WeightLayout::new(weight_region.addr);
        let (placed, placed_prediction) =
            layout.reserve_part(storage, reference, &range, rope_values.len(), &state);
        let weights = reference.weights();
        device.upload_slice(rope_values, placed.rope_table.addr)?;
        if let Some(placed) = &placed.output {
            upload_input(
                device,
                weights,
                reference.output_norm(),
                reference.output_streams(),
                &placed.input,
            )?;
            upload_product(device, weights, &[reference.output()], placed.projection)?;
        }
        for (index, (layer, placed)) in range.clone().zip(layers.iter().zip(&placed.layers)) {
            if let (Some(ngram), Some(placed)) = (injection_at(reference, index), &placed.injection)
            {
                upload_injection(device, weights, ngram, placed)?;
            }
            upload_layer(device, reference, layer, placed)?;
        }
        if let (Some(prediction), Some(placed)) = (prediction, &placed_prediction) {
            upload_prediction(device, reference, prediction, placed)?;
        }
        launcher.evict(weight_region.addr, layout.bytes)?;
        launcher.clear_profile()?;

        let decoder_capacity = DecoderCapacity {
            batch_tokens: capacity.batch_length as u32,
            trial_tokens: capacity.trial_length() as u32,
        };
        let mut decoder = Decoder::with_capacity(launcher, shape, placed, decoder_capacity)?;
        if let Some(weights) = placed_prediction {
            let proposed = capacity
                .draft_vocabulary
                .min(shape.vocabulary_size as usize)
                .next_multiple_of(DECODE_BLOCK as usize);
            decoder = decoder.with_prediction(weights, proposed as u32)?;
        }
        decoder.set_schedule(DecodeSchedule::Program);
        Ok(Self {
            device,
            decoder,
            layers: range,
            weight_bytes: layout.bytes,
            quantised_bytes: layout.quantised_bytes,
            cache_bytes: 2 * shape.heads.cache_bytes() * attention_layers,
            recurrent_state_bytes: recurrent_bytes,
            indexer_state_bytes: indexer_bytes,
            overwritten_regions,
            rings,
            appended_regions,
        })
    }

    /// The layers of the model that this part evaluates.
    pub fn layers(&self) -> Range<usize> {
        self.layers.clone()
    }

    /// As [`DeviceModel::weight_bytes`], for this part.
    pub fn weight_bytes(&self) -> u64 {
        self.weight_bytes
    }

    /// Bytes of device DRAM holding the state of a sequence: the key/value
    /// caches, the recurrent state and the keys of the indexers.
    pub fn state_bytes(&self) -> u64 {
        self.cache_bytes + self.recurrent_state_bytes + self.indexer_state_bytes
    }

    /// Number of shires on which each operator runs.
    pub fn n_shires(&self) -> u32 {
        self.decoder.launcher().n_shires()
    }
}

impl<'a, Tr: Transport> DeviceModel<'a, Tr> {
    /// Places the weights of `reference` on `device`, the matrices stored as
    /// `storage` specifies, and allocates a cache of the positions of
    /// `capacity` (rounded up to a multiple of [`DECODE_BLOCK`] on the device)
    /// in the reference's
    /// [`cache_format`](crate::reference::ReferenceModel::cache_format).
    /// `kernel` is the loaded `decode-rs` image, whose operators run on
    /// shires `0 .. n_shires`. [`evaluate_batch`](Self::evaluate_batch)
    /// evaluates up to `capacity.batch_length` tokens in one step; the rings of
    /// Gated DeltaNet layers, which a saved state includes, grow with it. The
    /// prediction layer of the model is placed only if `capacity.draft_length`
    /// is not zero.
    ///
    /// The weights are converted on the host, in parallel; the model's
    /// [`WeightRounding`](crate::reference::WeightRounding) does not affect
    /// the conversion.
    ///
    /// # Errors
    ///
    /// [`DeviceError::Unsupported`] when the key and value lengths differ or
    /// a dimension of the model is not a multiple of [`DECODE_BLOCK`], or
    /// `capacity.batch_length` is not from 1 to [`MATMUL_MAX_TOKENS`], or
    /// `capacity.draft_length` or `capacity.copy_length` is neither zero nor
    /// below it, or `capacity.draft_length` is not zero for a model without a
    /// prediction layer;
    /// [`DeviceError::Device`] for dimensions of the Gated DeltaNet layers,
    /// of the mixtures of experts or of the indexers that et-llm does not
    /// support, and for allocation, transfer and launch failures.
    pub fn upload(
        reference: &'a ReferenceModel,
        device: &'a Device<Tr>,
        kernel: &'a LoadedKernel,
        n_shires: u32,
        capacity: DeviceCapacity,
        storage: MatrixStorage,
    ) -> Result<Self, DeviceError> {
        let placement = PartPlacement {
            device,
            kernel,
            n_shires,
            layer_count: reference.layers().len(),
        };
        Self::upload_parts(reference, &[placement], capacity, storage)
    }

    /// [`upload`](Self::upload) of a model divided by layers as `placements`
    /// specify, between several cards or on one (see the
    /// [module documentation](self#several-cards)).
    ///
    /// # Errors
    ///
    /// As [`upload`](Self::upload), and [`DeviceError::Unsupported`] when a
    /// placement has no layers or the placements have not as many as the model
    /// in total.
    pub fn upload_parts(
        reference: &'a ReferenceModel,
        placements: &[PartPlacement<'a, Tr>],
        capacity: DeviceCapacity,
        storage: MatrixStorage,
    ) -> Result<Self, DeviceError> {
        let layer_counts: Vec<usize> = placements.iter().map(|part| part.layer_count).collect();
        let ranges = layer_ranges(&layer_counts, reference.layers().len())?;
        let batch_length = capacity.batch_length;
        if !(1..=MATMUL_MAX_TOKENS as usize).contains(&batch_length) {
            return Err(DeviceError::Unsupported(format!(
                "batches of {batch_length} tokens, which are not from 1 to {MATMUL_MAX_TOKENS}"
            )));
        }
        if capacity.trial_length() > batch_length {
            return Err(DeviceError::Unsupported(format!(
                "{} proposed tokens in a step of at most {batch_length}",
                capacity.trial_length() - 1
            )));
        }
        let shape = decoder_shape(reference, capacity)?;
        let rope_values = rope_table(&reference.rope().inverse_frequencies, shape.heads.context);
        let parts = placements
            .iter()
            .zip(ranges)
            .map(|(placement, range)| {
                ModelPart::upload(
                    reference,
                    placement,
                    range,
                    shape,
                    &rope_values,
                    capacity,
                    storage,
                )
            })
            .collect::<Result<Vec<_>, _>>()?;
        Ok(Self {
            reference,
            parts,
            capacity,
            position: 0,
            preceding_tokens: Vec::new(),
            embedding: Vec::new(),
            ngram_embedding: Vec::new(),
            residual_bytes: Vec::new(),
            logits: Vec::new(),
            logit_bytes: Vec::new(),
            prediction: (capacity.draft_length > 0).then(PredictionProgress::default),
            trial: TrialStep::default(),
            draft_threshold: 0.0,
            saved: None,
            selected: 0,
            detached: Vec::new(),
        })
    }

    /// The parts of the model in the order of their layers.
    pub fn parts(&self) -> &[ModelPart<'a, Tr>] {
        &self.parts
    }

    /// The part that computes the logits and evaluates the prediction layer.
    fn last_part(&self) -> &ModelPart<'a, Tr> {
        self.parts.last().expect("a model has at least one part")
    }

    /// The decoder of the last part.
    fn last_decoder(&self) -> &Decoder<'a, Tr> {
        &self.last_part().decoder
    }

    /// The device and the address and size of each region of the state at
    /// `position` that later tokens both read and overwrite, those of the first
    /// part first.
    fn overwritten_regions(
        &self,
        position: usize,
    ) -> impl Iterator<Item = (&'a Device<Tr>, u64, usize)> {
        self.parts.iter().flat_map(move |part| {
            let histories = part
                .rings
                .iter()
                .flat_map(move |ring| ring.history(position));
            part.overwritten_regions
                .iter()
                .copied()
                .chain(histories)
                .map(|(address, bytes)| (part.device, address, bytes))
        })
    }

    /// The device, the address and the occupied size at `positions` positions of
    /// each region of the state to which positions are added, those of the first
    /// part first.
    fn appended_regions(
        &self,
        positions: usize,
    ) -> impl Iterator<Item = (&'a Device<Tr>, u64, usize)> {
        self.parts.iter().flat_map(move |part| {
            part.appended_regions.iter().map(move |region| {
                (
                    part.device,
                    region.address,
                    region.occupied_bytes(positions),
                )
            })
        })
    }

    /// Bytes of device DRAM holding the weights and the rotary table.
    pub fn weight_bytes(&self) -> u64 {
        self.parts.iter().map(|part| part.weight_bytes).sum()
    }

    /// Bytes of device DRAM holding the matrices kept in a quantised format
    /// (Q8_0, Q4_K or Q6_K).
    pub fn quantised_bytes(&self) -> u64 {
        self.parts.iter().map(|part| part.quantised_bytes).sum()
    }

    /// Bytes of device DRAM holding the key/value caches of the attention
    /// layers, that of the prediction layer included.
    pub fn cache_bytes(&self) -> u64 {
        self.parts.iter().map(|part| part.cache_bytes).sum()
    }

    /// Bytes of device DRAM holding the recurrent state: the latest
    /// projections and the state matrices of the Gated DeltaNet layers, and
    /// the latest gated values of the n-gram injection.
    pub fn recurrent_state_bytes(&self) -> u64 {
        self.parts
            .iter()
            .map(|part| part.recurrent_state_bytes)
            .sum()
    }

    /// Bytes of device DRAM holding the keys of the indexers of sparse
    /// attention; zero when none is evaluated.
    pub fn indexer_state_bytes(&self) -> u64 {
        self.parts.iter().map(|part| part.indexer_state_bytes).sum()
    }

    /// Number of positions evaluated so far.
    pub fn position(&self) -> usize {
        self.position
    }

    /// Capacity of the key/value cache, in positions.
    pub fn capacity(&self) -> usize {
        self.capacity.positions
    }

    /// Largest number of tokens evaluated in one step.
    pub fn batch_length(&self) -> usize {
        self.capacity.batch_length
    }

    /// Largest number of tokens that [`draft`](Self::draft) proposes.
    pub fn draft_length(&self) -> usize {
        self.capacity.draft_length
    }

    /// Largest number of tokens copied from repeated text that
    /// [`evaluate_trial`](Self::evaluate_trial) is to be given.
    pub fn copy_length(&self) -> usize {
        self.capacity.copy_length
    }

    /// Starts a new sequence. Neither the cache nor the recurrent state is
    /// cleared: attention reads only the positions written since, and the
    /// operators of a Gated DeltaNet, of the n-gram injection and of an indexer
    /// disregard the earlier state at position zero. A saved state is
    /// discarded.
    pub fn reset(&mut self) {
        self.position = 0;
        self.preceding_tokens.clear();
        self.trial.tokens.clear();
        if let Some(progress) = &mut self.prediction {
            *progress = PredictionProgress::default();
        }
        self.saved = None;
    }

    /// Saves the state at the present position, in place of any saved
    /// before, for [`restore`](Self::restore).
    ///
    /// The recurrent state, of whose convolutions only the rows that later
    /// tokens read, and the open keys of the indexers are copied to the host: the
    /// operators write them back to memory in every step, and
    /// invalidate them before reading, so that DMA between steps is coherent
    /// with them. The key/value caches and the keys of complete blocks are
    /// not copied, since later tokens write only later positions of them. The
    /// updates of the recurrent state that are pending after a step whose tokens
    /// could be withdrawn are applied first, after which they no longer can.
    ///
    /// # Errors
    ///
    /// [`DeviceError::Device`] for transfer and launch failures, after which no
    /// state is saved.
    pub fn save(&mut self) -> Result<(), DeviceError> {
        let replaced = self.saved.take();
        self.saved = Some(self.copy_state(replaced)?);
        Ok(())
    }

    /// Copies the state at the present position to the host, as
    /// [`save`](Self::save) describes, in the memory of `replaced`.
    fn copy_state(&mut self, replaced: Option<SavedState>) -> Result<SavedState, DeviceError> {
        let (mut regions, mut residual) =
            replaced.map_or_else(Default::default, |state| (state.regions, state.residual));
        for part in &self.parts {
            part.decoder.settle(self.position as u32)?;
        }
        self.trial.tokens.clear();
        self.predict(None, false)?;
        residual.clear();
        if let Some(progress) = &self.prediction
            && self.position > 0
        {
            // One token ahead, the layer has evaluated the token after that
            // whose residual is saved.
            let row = u64::from(progress.preceding_row) - u64::from(progress.ahead.is_some());
            let part = self.last_part();
            let row_bytes = part.decoder.shape().residual_length() as usize * size_of::<f32>();
            residual.resize(row_bytes, 0);
            let address = part.decoder.activations().residual.addr() + row * row_bytes as u64;
            part.device.memcpy_d2h(address, &mut residual)?;
        }
        regions.resize_with(self.overwritten_regions(self.position).count(), Vec::new);
        for (contents, (device, address, bytes)) in regions
            .iter_mut()
            .zip(self.overwritten_regions(self.position))
        {
            contents.resize(bytes, 0);
            device.memcpy_d2h(address, contents)?;
        }
        Ok(SavedState {
            position: self.position,
            preceding_tokens: self.preceding_tokens.clone(),
            residual,
            regions,
        })
    }

    /// The position of the saved state, if any.
    pub fn saved_position(&self) -> Option<usize> {
        self.saved.as_ref().map(|saved| saved.position)
    }

    /// Returns to the saved state, which remains saved, and to its position.
    ///
    /// # Errors
    ///
    /// [`DeviceError::Device`] for transfer failures, after which a model
    /// with recurrent layers or indexers must be [`reset`](Self::reset).
    ///
    /// # Panics
    ///
    /// If no state is saved.
    pub fn restore(&mut self) -> Result<(), DeviceError> {
        let saved = self.saved.take().expect("a state is saved");
        let restored = self.write_state(&saved);
        self.saved = Some(saved);
        restored
    }

    /// Returns to `saved`, a state of the sequence whose appended regions the
    /// device holds.
    fn write_state(&mut self, saved: &SavedState) -> Result<(), DeviceError> {
        for (contents, (device, address, _)) in saved
            .regions
            .iter()
            .zip(self.overwritten_regions(saved.position))
        {
            device.memcpy_h2d(contents, address)?;
        }
        if !saved.residual.is_empty() {
            let part = self.last_part();
            let address = part.decoder.activations().residual.addr();
            part.device.memcpy_h2d(&saved.residual, address)?;
        }
        if let Some(progress) = &mut self.prediction {
            *progress = PredictionProgress {
                evaluated: saved.position,
                ..PredictionProgress::default()
            };
        }
        for part in &self.parts {
            part.decoder.set_settled(saved.position as u32);
        }
        self.trial.tokens.clear();
        self.position = saved.position;
        self.preceding_tokens.clone_from(&saved.preceding_tokens);
        Ok(())
    }

    /// Passes to the sequence `index`, from zero, the first being that of a new
    /// model. The state of the present sequence, with its saved state, is moved
    /// to the host, and that of the other to the device; one without evaluated
    /// tokens is at position zero without a saved state.
    ///
    /// The host holds, for each sequence but the present, the occupied part of
    /// the caches and two copies of the recurrent state. The device memory does
    /// not depend on the number of sequences. The caches are coherent with DMA
    /// between steps, as [`save`](Self::save) describes for the recurrent state.
    ///
    /// # Errors
    ///
    /// [`DeviceError::Device`] for transfer and launch failures, after which
    /// both sequences are lost: `index` is selected, at position zero.
    pub fn select_sequence(&mut self, index: usize) -> Result<(), DeviceError> {
        if index == self.selected {
            return Ok(());
        }
        if self.detached.len() <= index.max(self.selected) {
            self.detached
                .resize_with(index.max(self.selected) + 1, || None);
        }
        let selected = self.detached[index].take();
        let present = std::mem::replace(&mut self.selected, index);
        let detached = self.detach();
        self.reset();
        self.detached[present] = detached?;
        let Some(mut selected) = selected else {
            return Ok(());
        };
        let attached = self.attach(&selected);
        if attached.is_err() {
            self.reset();
            self.detached[present] = None;
        } else {
            self.saved = selected.saved.take();
        }
        attached
    }

    /// Makes the sequence `index` a copy of the present one at its position,
    /// without a saved state. The copy is held on the host, as
    /// [`select_sequence`](Self::select_sequence) describes.
    ///
    /// # Errors
    ///
    /// [`DeviceError::Device`] for transfer and launch failures, after which
    /// the sequence `index` is at position zero.
    ///
    /// # Panics
    ///
    /// If `index` is the present sequence.
    pub fn copy_sequence_to(&mut self, index: usize) -> Result<(), DeviceError> {
        assert_ne!(index, self.selected, "a copy is another sequence");
        if self.detached.len() <= index {
            self.detached.resize_with(index + 1, || None);
        }
        self.detached[index] = None;
        self.detached[index] = self.copy_present()?;
        Ok(())
    }

    /// Makes the present sequence a copy of the sequence `index` at its
    /// position, without a saved state.
    ///
    /// # Errors
    ///
    /// [`DeviceError::Device`] for transfer failures, after which the present
    /// sequence is at position zero.
    ///
    /// # Panics
    ///
    /// If `index` is the present sequence.
    pub fn copy_sequence_from(&mut self, index: usize) -> Result<(), DeviceError> {
        assert_ne!(index, self.selected, "a copy is another sequence");
        self.reset();
        let Some(source) = self.detached.get_mut(index).and_then(Option::take) else {
            return Ok(());
        };
        let attached = self.attach(&source);
        self.detached[index] = Some(source);
        if attached.is_err() {
            self.reset();
        }
        attached
    }

    /// Discards the tokens and the saved state of the sequence `index`, which
    /// is then at position zero. The present sequence is [`reset`](Self::reset).
    pub fn discard_sequence(&mut self, index: usize) {
        if index == self.selected {
            self.reset();
        } else if let Some(detached) = self.detached.get_mut(index) {
            *detached = None;
        }
    }

    /// Copies the present sequence to the host; `None` if it has no tokens. Its
    /// saved state is moved.
    fn detach(&mut self) -> Result<Option<DetachedSequence>, DeviceError> {
        let mut detached = self.copy_present()?;
        if let Some(detached) = &mut detached {
            detached.saved = self.saved.take();
        }
        Ok(detached)
    }

    /// Copies the present sequence but for its saved state to the host; `None`
    /// if it has no tokens.
    fn copy_present(&mut self) -> Result<Option<DetachedSequence>, DeviceError> {
        if self.position == 0 {
            return Ok(None);
        }
        let present = self.copy_state(None)?;
        let appended = self
            .appended_regions(present.position)
            .map(|(device, address, bytes)| {
                let mut contents = vec![0; bytes];
                device.memcpy_d2h(address, &mut contents)?;
                Ok(contents)
            })
            .collect::<Result<_, DeviceError>>()?;
        Ok(Some(DetachedSequence {
            present,
            saved: None,
            appended,
        }))
    }

    /// Writes `sequence` but for its saved state to the device in place of the
    /// present one.
    fn attach(&mut self, sequence: &DetachedSequence) -> Result<(), DeviceError> {
        let position = sequence.present.position;
        for (contents, (device, address, _)) in sequence
            .appended
            .iter()
            .zip(self.appended_regions(position))
        {
            device.memcpy_h2d(contents, address)?;
        }
        self.write_state(&sequence.present)
    }

    /// The probability below which a proposal is withheld.
    pub fn draft_threshold(&self) -> f32 {
        self.draft_threshold
    }

    /// Has [`draft`](Self::draft) end before the first proposal that would be
    /// accepted with a probability below `threshold`: the product of its own
    /// and of those before it, as the prediction layer computes them. A trial
    /// then omits tokens that are likely to be withdrawn. Zero, the default,
    /// withholds none.
    pub fn set_draft_threshold(&mut self, threshold: f32) {
        self.draft_threshold = threshold;
    }

    /// How the operators of each token are issued.
    pub fn schedule(&self) -> DecodeSchedule {
        self.last_decoder().schedule()
    }

    /// Sets how the operators of each token are issued; the default is
    /// [`DecodeSchedule::Program`].
    pub fn set_schedule(&mut self, schedule: DecodeSchedule) {
        for part in &mut self.parts {
            part.decoder.set_schedule(schedule);
        }
    }

    /// Lead, in bytes, of the rolling L2 prefetch of the matrix-vector
    /// weights; zero (the default) disables it.
    pub fn matvec_prefetch_lead_bytes(&self) -> u32 {
        self.last_decoder().launcher().matvec_prefetch_lead_bytes()
    }

    /// Sets the lead of the rolling L2 prefetch of the matrix-vector
    /// weights for the products of later tokens; zero disables it (see
    /// `DecodeLauncher::set_matvec_prefetch_lead_bytes` of et-llm).
    pub fn set_matvec_prefetch_lead_bytes(&mut self, lead_bytes: u32) {
        for part in &self.parts {
            part.decoder
                .launcher()
                .set_matvec_prefetch_lead_bytes(lead_bytes);
        }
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
        for part in &self.parts {
            part.decoder
                .launcher()
                .set_matvec_split_override(rows, cols, policy);
        }
    }

    /// Lead, in bytes, of the L2 prefetch of the keys and values in
    /// attention; zero (the default) disables it.
    pub fn attention_prefetch_lead_bytes(&self) -> u32 {
        self.last_decoder()
            .launcher()
            .attention_prefetch_lead_bytes()
    }

    /// Sets the lead of the L2 prefetch of the keys and values for the
    /// attentions of later tokens; zero disables it (see
    /// `DecodeLauncher::set_attention_prefetch_lead_bytes` of et-llm).
    pub fn set_attention_prefetch_lead_bytes(&mut self, lead_bytes: u32) {
        for part in &self.parts {
            part.decoder
                .launcher()
                .set_attention_prefetch_lead_bytes(lead_bytes);
        }
    }

    /// Launches and device cycles per operator, and phases and cycles per
    /// operator within programs, since the model was uploaded or the profile
    /// was last cleared.
    ///
    /// # Errors
    ///
    /// [`DeviceError::Device`] when the program record cannot be read.
    pub fn profile(&self) -> Result<LaunchProfile, DeviceError> {
        let mut profile = LaunchProfile::default();
        for part in &self.parts {
            profile += part.decoder.profile()?;
        }
        Ok(profile)
    }

    /// Sets whether the programs of later tokens record the cycles of each
    /// phase (see `Decoder::set_phase_profile` of et-llm); off by default.
    pub fn set_phase_profile(&mut self, enabled: bool) {
        for part in &self.parts {
            part.decoder.set_phase_profile(enabled);
        }
    }

    /// Phases and cycles of each phase of the token programs run with the
    /// phase record, with the operator and matrix of each phase, since the
    /// model was uploaded or the profile was last cleared. The phases of the
    /// parts of a divided model follow one another, each part numbered from
    /// zero.
    ///
    /// # Errors
    ///
    /// [`DeviceError::Device`] when the phase record cannot be read.
    pub fn phase_profile(&self) -> Result<Vec<StepPhaseTotal>, DeviceError> {
        let mut phases = Vec::new();
        for part in &self.parts {
            phases.extend(part.decoder.phase_profile()?);
        }
        Ok(phases)
    }

    /// Clears the cycle totals.
    ///
    /// # Errors
    ///
    /// [`DeviceError::Device`] when the program record cannot be cleared.
    pub fn clear_profile(&mut self) -> Result<(), DeviceError> {
        for part in &self.parts {
            part.decoder.clear_profile()?;
        }
        Ok(())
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
        self.advance(&[token], false)
    }

    /// Evaluates `token` at the next position and returns the logits that
    /// predict the following token.
    ///
    /// # Errors
    ///
    /// As [`evaluate`](Self::evaluate).
    pub fn evaluate_with_logits(&mut self, token: u32) -> Result<&[f32], DeviceError> {
        self.evaluate_batch_with_logits(&[token])
    }

    /// Evaluates `tokens` at the next positions, in steps of
    /// [`batch_length`](Self::batch_length) tokens. The outcome is that of
    /// [`evaluate`](Self::evaluate) for each of them, but for rounding: the
    /// products and the RMS normalisations of a batch sum their terms in another
    /// order.
    ///
    /// The phases of steps of several tokens are not part of
    /// [`phase_profile`](Self::phase_profile).
    ///
    /// # Errors
    ///
    /// As [`evaluate`](Self::evaluate); for a token outside the vocabulary the
    /// steps before that of the token remain evaluated.
    pub fn evaluate_batch(&mut self, tokens: &[u32]) -> Result<(), DeviceError> {
        self.advance(tokens, false)
    }

    /// Evaluates `tokens`, of which there must be at least one, as
    /// [`evaluate_batch`](Self::evaluate_batch) does, and returns the logits
    /// that predict the token after the last.
    ///
    /// # Errors
    ///
    /// As [`evaluate_batch`](Self::evaluate_batch).
    ///
    /// # Panics
    ///
    /// If `tokens` is empty.
    pub fn evaluate_batch_with_logits(&mut self, tokens: &[u32]) -> Result<&[f32], DeviceError> {
        assert!(!tokens.is_empty(), "logits follow a token");
        self.advance(tokens, true)?;
        let logits = self.last_decoder().activations().logits;
        self.read_logits(logits, self.reference.vocabulary_size())?;
        Ok(&self.logits)
    }

    /// Proposes up to `count` tokens, at most
    /// [`draft_length`](Self::draft_length), to follow `next` at the next
    /// position, each the most probable according to the prediction layer. The
    /// proposals end before one that is too uncertain
    /// ([`set_draft_threshold`](Self::set_draft_threshold)), and none is made
    /// for a position beyond the context. The sequence remains as it
    /// was, except that the prediction layer has evaluated the tokens which the
    /// model has, after which none of them can be withdrawn.
    ///
    /// # Errors
    ///
    /// As [`evaluate`](Self::evaluate).
    pub fn draft(&mut self, next: u32, count: usize) -> Result<Vec<u32>, DeviceError> {
        let room = (self.capacity.positions - self.position).saturating_sub(1);
        let count = count.min(self.capacity.draft_length).min(room);
        let mut drafts = Vec::with_capacity(count);
        if count == 0 {
            return Ok(drafts);
        }
        self.trial.tokens.clear();
        // The residual of the last token of the prediction, for the next one.
        let mut row = self.predict(Some(next), true)?;
        // That of all the proposals being accepted.
        let mut probability = 1.0;
        loop {
            let logits = self.prediction_activations().logits;
            self.read_logits(logits, logits.len())?;
            let proposed = most_probable(&self.logits);
            if self.draft_threshold > 0.0 {
                probability *= greatest_probability(&self.logits, proposed);
                if probability < self.draft_threshold {
                    return Ok(drafts);
                }
            }
            drafts.push(proposed);
            if drafts.len() == count {
                return Ok(drafts);
            }
            self.write_prediction_embeddings(&[proposed])?;
            self.last_decoder().predict(
                (self.position + drafts.len()) as u32,
                1,
                PrecedingResidual::Prediction(row),
                true,
            )?;
            row = 0;
        }
    }

    /// Evaluates `tokens`, from one to one more than the greater of
    /// [`draft_length`](Self::draft_length) and
    /// [`copy_length`](Self::copy_length), at the next positions in one step
    /// and returns the logits after each of them, consecutively. Until the next
    /// evaluation, or [`save`](Self::save), the last of the tokens can be
    /// withdrawn ([`withdraw`](Self::withdraw)).
    ///
    /// # Errors
    ///
    /// As [`evaluate`](Self::evaluate).
    ///
    /// # Panics
    ///
    /// If there are no tokens, or more than those of one step whose tokens can
    /// be withdrawn.
    pub fn evaluate_trial(&mut self, tokens: &[u32]) -> Result<&[f32], DeviceError> {
        assert!(
            (1..=self.capacity.trial_length()).contains(&tokens.len()),
            "a trial of {} tokens",
            tokens.len()
        );
        if tokens.len() > self.capacity.positions - self.position {
            return Err(DeviceError::ContextFull(self.capacity.positions));
        }
        self.advance_step(tokens, StepLogits::EveryToken)?;
        let logits = self.last_decoder().activations().logits;
        self.read_logits(logits, tokens.len() * self.reference.vocabulary_size())?;
        Ok(&self.logits)
    }

    /// The logits after the token of index `index` of the last
    /// [`evaluate_trial`](Self::evaluate_trial), until the next evaluation or
    /// [`draft`](Self::draft).
    ///
    /// # Panics
    ///
    /// If the trial had no such token.
    pub fn trial_logits(&self, index: usize) -> &[f32] {
        let length = self.last_decoder().shape().vocabulary_size as usize;
        &self.logits[index * length..][..length]
    }

    /// Withdraws the last `count` tokens of the sequence, which must be fewer
    /// than those of the last [`evaluate_trial`](Self::evaluate_trial) that
    /// remain.
    ///
    /// # Panics
    ///
    /// If `count` is not below the number of these tokens.
    pub fn withdraw(&mut self, count: usize) {
        if count == 0 {
            return;
        }
        let trial = &mut self.trial;
        assert!(
            count < trial.tokens.len(),
            "{count} tokens to withdraw of the {} of the last step",
            trial.tokens.len()
        );
        trial.tokens.truncate(trial.tokens.len() - count);
        self.position -= count;
        if let Some(ngram) = self.reference.ngram() {
            self.preceding_tokens.clone_from(&trial.preceding_tokens);
            for &token in &trial.tokens {
                ngram
                    .shape
                    .extend_context(&mut self.preceding_tokens, token);
            }
        }
        if let Some(progress) = &mut self.prediction {
            progress.withdraw(count);
        }
    }

    /// Reads the first `length` logits of `buffer` into
    /// [`logits`](Self::logits).
    fn read_logits(&mut self, buffer: DeviceBuffer<f32>, length: usize) -> Result<(), DeviceError> {
        self.logit_bytes.resize(length * size_of::<f32>(), 0);
        let device = self.last_part().device;
        device.memcpy_d2h(buffer.addr(), &mut self.logit_bytes)?;
        let (values, _) = self.logit_bytes.as_chunks();
        self.logits.clear();
        self.logits
            .extend(values.iter().map(|&value| f32::from_le_bytes(value)));
        Ok(())
    }

    fn prediction_activations(&self) -> PredictionActivations {
        *self
            .last_decoder()
            .prediction_activations()
            .expect("a prediction layer is evaluated")
    }

    /// Writes the embeddings of `tokens` for the prediction layer.
    fn write_prediction_embeddings(&mut self, tokens: &[u32]) -> Result<(), DeviceError> {
        let embedding_length = self.last_decoder().shape().embedding_length as usize;
        self.embedding.resize(tokens.len() * embedding_length, 0.0);
        for (&token, embedding) in tokens
            .iter()
            .zip(self.embedding.chunks_exact_mut(embedding_length))
        {
            self.reference.embed(token, embedding)?;
        }
        let buffer = self.prediction_activations().embedding;
        Ok(self
            .last_part()
            .device
            .write_buffer(&buffer, &self.embedding)?)
    }

    /// Evaluates with the prediction layer the tokens that the model has
    /// evaluated since, and then `next`, if there is one, at the next position;
    /// if `logits`, the logits of the last token are computed even if it has
    /// been evaluated before. Returns the index of the last token within the
    /// batch of the prediction. Without a prediction layer nothing is done.
    fn predict(&mut self, next: Option<u32>, logits: bool) -> Result<u32, DeviceError> {
        let Some(progress) = &mut self.prediction else {
            return Ok(0);
        };
        let Some((tokens, preceding)) = progress.outstanding(next, logits) else {
            return Ok(0);
        };
        let position = progress.evaluated as u32;
        self.write_prediction_embeddings(&tokens)?;
        self.last_decoder()
            .predict(position, tokens.len() as u32, preceding, logits)?;
        if let Some(progress) = &mut self.prediction {
            progress.record_prediction(tokens.len(), next);
        }
        Ok(tokens.len() as u32 - 1)
    }

    /// Runs the layers for `tokens` at the next positions and, if `logits`,
    /// the output projection for the last of them.
    fn advance(&mut self, tokens: &[u32], logits: bool) -> Result<(), DeviceError> {
        if tokens.len() > self.capacity.positions - self.position {
            return Err(DeviceError::ContextFull(self.capacity.positions));
        }
        let mut steps = tokens.chunks(self.batch_length()).peekable();
        while let Some(step) = steps.next() {
            let step_logits = if logits && steps.peek().is_none() {
                StepLogits::LastToken
            } else {
                StepLogits::None
            };
            self.advance_step(step, step_logits)?;
        }
        Ok(())
    }

    /// [`advance`](Self::advance) for the tokens of one step, for which the
    /// context has room.
    fn advance_step(&mut self, tokens: &[u32], logits: StepLogits) -> Result<(), DeviceError> {
        // The step replaces the residuals from which the prediction layer
        // evaluates the tokens before and the first of the step.
        self.predict(Some(tokens[0]), false)?;
        // Every residual stream begins as the embedding of the token.
        let embedding_length = self.last_decoder().shape().embedding_length as usize;
        let residual_length = self.last_decoder().shape().residual_length() as usize;
        self.embedding.resize(tokens.len() * residual_length, 0.0);
        for (&token, residual) in tokens
            .iter()
            .zip(self.embedding.chunks_exact_mut(residual_length))
        {
            self.reference
                .embed(token, &mut residual[..embedding_length])?;
            for start in (embedding_length..residual_length).step_by(embedding_length) {
                residual.copy_within(..embedding_length, start);
            }
        }
        // Kept only if the step succeeds.
        let mut preceding_tokens = self.preceding_tokens.clone();
        if let Some(ngram) = self.reference.ngram() {
            let ngram_length = ngram.shape.embedding_length();
            self.ngram_embedding
                .resize(tokens.len() * ngram_length, 0.0);
            for (&token, embedding) in tokens
                .iter()
                .zip(self.ngram_embedding.chunks_exact_mut(ngram_length))
            {
                ngram.embed(
                    self.reference.weights(),
                    &preceding_tokens,
                    token,
                    embedding,
                );
                ngram.shape.extend_context(&mut preceding_tokens, token);
            }
        }
        self.run_parts(tokens.len(), logits)?;
        let earlier_tokens = std::mem::replace(&mut self.preceding_tokens, preceding_tokens);
        self.trial.tokens.clear();
        if logits == StepLogits::EveryToken {
            self.trial.tokens.extend_from_slice(tokens);
            self.trial.preceding_tokens = earlier_tokens;
        }
        if let Some(progress) = &mut self.prediction {
            progress.record_step(tokens);
        }
        self.position += tokens.len();
        Ok(())
    }

    /// Runs the parts one after the other for `token_count` tokens at the next
    /// positions, whose embeddings are those of the current step, the residuals
    /// that one part leaves being the input of the next.
    fn run_parts(&mut self, token_count: usize, logits: StepLogits) -> Result<(), DeviceError> {
        let position = self.position as u32;
        let last_index = self.parts.len() - 1;
        self.residual_bytes
            .resize(self.embedding.len() * size_of::<f32>(), 0);
        for (index, part) in self.parts.iter().enumerate() {
            let activations = part.decoder.activations();
            if index == 0 {
                part.device
                    .write_buffer(&activations.residual, &self.embedding)?;
            } else {
                part.device
                    .memcpy_h2d(&self.residual_bytes, activations.residual.addr())?;
            }
            if let Some(buffers) = &activations.ngram {
                part.device
                    .write_buffer(&buffers.embedding, &self.ngram_embedding)?;
            }
            let token_count = token_count as u32;
            if index < last_index {
                part.decoder.step_batch(position, token_count, false)?;
                part.device
                    .memcpy_d2h(activations.residual.addr(), &mut self.residual_bytes)?;
            } else if logits == StepLogits::EveryToken {
                part.decoder.step_trial(position, token_count)?;
            } else {
                let last_token = logits == StepLogits::LastToken;
                part.decoder.step_batch(position, token_count, last_token)?;
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use std::cell::{Cell, RefCell};
    use std::collections::VecDeque;

    use et_soc1::DramInfo;
    use et_soc1::proto::{self, ResponseHeader, msg_id};
    use et_soc1::transport::{DeviceConfig, PoppedResponse};

    use super::*;
    use crate::gguf::GgmlType;
    use crate::gguf::tests::GgufBuilder;
    use crate::reference::qwen4::tests::qwen4_model;
    use crate::reference::tests::{
        experts_model, hybrid_model, load, one_layer_model, randomise_tensor,
    };
    use et_llm::decoder::adjacent_products;

    /// Distinct addresses for the state of a model of two layers.
    fn two_layer_state() -> SequenceState {
        SequenceState {
            layers: [[0x100, 0x200], [0x300, 0x400]]
                .map(|mixer| LayerState {
                    mixer,
                    indexer: None,
                })
                .to_vec(),
            prediction: None,
            ngram_ring: 0x500,
        }
    }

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
        let shape = decoder_shape(&model, DeviceCapacity::new(8, 1)).unwrap();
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

        let mut layout = WeightLayout::new(0x1000);
        let (placed, _) = layout.reserve_part(
            MatrixStorage::default(),
            &model,
            &(0..2),
            8,
            &two_layer_state(),
        );
        for layer in &placed.layers {
            let FeedForward::Mixture(experts) = layer.feed_forward else {
                panic!("the feed-forward network is a mixture of experts");
            };
            let shared = experts.shared.unwrap();
            // In f16: the router of 16 rows, four gate and up matrices of 64
            // rows, four down matrices of 16 rows of 32, then the shared
            // expert.
            let router = experts.router.address;
            let ResidualInput::Norm(norm) = layer.feed_forward_input else {
                panic!("the residual is a single stream");
            };
            assert_eq!(router, norm + 64);
            let bytes = |rows, columns| MatrixFormat::F16.matrix_bytes(rows, columns);
            let gate_up = router + bytes(16, 16);
            assert_eq!(experts.gate_up.address, gate_up);
            let down = gate_up + 4 * bytes(64, 16);
            assert_eq!(experts.down.address, down);
            assert_eq!(shared.gate_up.address, down + 4 * bytes(16, 32));
            assert_eq!(shared.down.address, shared.gate_up.address + bytes(96, 16));
        }
        let FeedForward::Mixture(MixtureLayer {
            shared: Some(last), ..
        }) = placed.layers[1].feed_forward
        else {
            panic!("the last layer has a shared expert");
        };
        let down_bytes = MatrixFormat::F16.matrix_bytes(16, 48);
        assert_eq!(layout.base + layout.bytes, last.down.address + down_bytes);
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
        match decoder_shape(&model, DeviceCapacity::new(8, 1)) {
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
        // A stride one line beyond the bytes of a gate and up matrix, so that
        // the padding is seen.
        let bytes = MatrixFormat::F16.matrix_bytes(64, 16) as usize;
        let stride = bytes + 64;
        let packed = pack_experts(weights, &gate_up, MatrixFormat::F16, stride).unwrap();
        assert_eq!(packed.len(), 4 * stride);
        for (expert, packed) in packed.chunks_exact(stride).enumerate() {
            let range = expert * 32 * 16..(expert + 1) * 32 * 16;
            let rows = [&gates[range.clone()], &ups[range]].concat();
            assert_eq!(
                packed[..bytes],
                packed_bytes(64, 16, &rows),
                "expert {expert}"
            );
            assert_eq!(packed[bytes..], [0; 64]);
        }
        // Beginning at the second expert, as a later transfer does.
        let stride = MatrixFormat::F16.matrix_bytes(16, 32) as usize;
        let packed = pack_experts(weights, &down[1..], MatrixFormat::F16, stride).unwrap();
        assert_eq!(packed.len(), 3 * stride);
        for (index, packed) in packed.chunks_exact(stride).enumerate() {
            let expert = index + 1;
            let rows = &downs[expert * 16 * 32..(expert + 1) * 16 * 32];
            assert_eq!(packed[..], packed_bytes(16, 32, rows), "expert {expert}");
        }
    }

    #[test]
    fn places_a_hybrid_model() {
        let model = load(hybrid_model()).unwrap();
        let shape = decoder_shape(&model, DeviceCapacity::new(20, 1)).unwrap();
        assert_eq!(shape.heads.context, 32);
        assert_eq!(shape.rotated_dimensions, 4);
        let delta_net = shape.delta_net.unwrap();
        assert_eq!(delta_net.projection_length(), 512 + 256 + 32);

        let states = two_layer_state();
        let storage = MatrixStorage::default();
        let mut sizing = WeightLayout::default();
        sizing.reserve_part(storage, &model, &(0..2), 8, &states);
        let mut layout = WeightLayout::new(0x1000);
        let (placed, _) = layout.reserve_part(storage, &model, &(0..2), 8, &states);
        assert_eq!(layout.bytes, sizing.bytes);
        assert_eq!(placed.rope_table.addr, 0x1000);

        // The projections of each mixer form one product.
        let TokenMixer::DeltaNet(recurrent) = placed.layers[0].mixer else {
            panic!("layer 0 is recurrent");
        };
        assert_eq!([recurrent.ring, recurrent.state], states.layers[0].mixer);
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
        assert_eq!(
            [attention.key_cache, attention.value_cache],
            states.layers[1].mixer
        );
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
            decoder_shape(&model, DeviceCapacity::new(8, 1)),
            Err(DeviceError::Unsupported(_))
        ));
    }

    #[test]
    fn lays_out_aligned_tensors() {
        let mut layout = WeightLayout::default();
        assert_eq!(layout.reserve_vector(3), 0);
        let mut end = 64;
        let mut quantised_bytes = 0;
        for (format, columns) in [
            (MatrixFormat::F16, 16),
            (MatrixFormat::Q8_0, 32),
            (MatrixFormat::Q4_K, 256),
            (MatrixFormat::Q6_K, 256),
        ] {
            let matrix = layout.reserve_matrix(format, 16, columns);
            assert_eq!((matrix.format, matrix.address), (format, end));
            let bytes = format.matrix_bytes(16, columns as u32);
            end += bytes.next_multiple_of(64);
            if format != MatrixFormat::F16 {
                quantised_bytes += bytes;
            }
            assert_eq!(layout.reserve_vector(16), end);
            end += 64;
        }
        assert_eq!(layout.bytes, end);
        assert_eq!(layout.quantised_bytes, quantised_bytes);
    }

    #[test]
    fn reserves_runs_of_one_format_contiguously() {
        let mut layout = WeightLayout::default();
        layout.reserve_vector(1);
        // Q4_K query and key, Q6_K value, of 256 columns.
        let placed = layout.reserve_runs(
            &[
                (MatrixFormat::Q4_K, 32),
                (MatrixFormat::Q4_K, 16),
                (MatrixFormat::Q6_K, 16),
            ],
            256,
        );
        let q4_k_bytes = |rows| MatrixFormat::Q4_K.matrix_bytes(rows, 256);
        let q6_k_bytes = MatrixFormat::Q6_K.matrix_bytes(16, 256);
        assert_eq!(
            placed,
            [
                DeviceMatrix::q4_k(64),
                DeviceMatrix::q4_k(64 + q4_k_bytes(32)),
                DeviceMatrix::q6_k(64 + q4_k_bytes(48))
            ]
        );
        assert_eq!(
            layout.bytes,
            64 + q4_k_bytes(48) + q6_k_bytes.next_multiple_of(64)
        );
        assert_eq!(layout.quantised_bytes, q4_k_bytes(48) + q6_k_bytes);
        // One format: one run, packed as the concatenation.
        let mut layout = WeightLayout::default();
        let placed = layout.reserve_runs(&[(MatrixFormat::F16, 32), (MatrixFormat::F16, 16)], 16);
        let f16_bytes = |rows| MatrixFormat::F16.matrix_bytes(rows, 16);
        assert_eq!(
            placed,
            [DeviceMatrix::f16(0), DeviceMatrix::f16(f16_bytes(32))]
        );
        assert_eq!(layout.bytes, f16_bytes(48));
    }

    /// Two blocks of two tokens are chosen, so that attention reads every
    /// earlier token of a context of 5, but not of one of 6.
    #[test]
    fn places_the_indexer_when_it_is_effective() {
        let model = load(qwen4_model(true)).unwrap();
        let without = decoder_shape(&model, DeviceCapacity::new(5, 1)).unwrap();
        assert_eq!((without.heads.context, without.indexer), (16, None));
        let shape = decoder_shape(&model, DeviceCapacity::new(6, 1)).unwrap();
        assert_eq!(
            shape.indexer,
            Some(IndexerShape {
                query_heads: 3,
                key_length: 16,
                block_length: 2,
                block_count: 2,
                context: 16,
                open_blocks: 1,
            })
        );

        let place = |indexer| {
            let mut state = two_layer_state();
            state.layers[1].indexer = indexer;
            let mut layout = WeightLayout::new(0x1000);
            let (placed, _) =
                layout.reserve_part(MatrixStorage::default(), &model, &(0..2), 8, &state);
            let TokenMixer::Attention(attention) = placed.layers[1].mixer else {
                panic!("layer 1 is an attention layer");
            };
            (attention.indexer, layout.bytes)
        };
        let (absent, bytes_without) = place(None);
        assert_eq!(absent, None);
        let (indexer, bytes) = place(Some([0x600, 0x700]));
        let indexer = indexer.unwrap();
        assert_eq!([indexer.open_keys, indexer.block_keys], [0x600, 0x700]);
        // 16 + 48 rows of 16 f16 in one product, and two norms of 16 f32.
        let products = adjacent_products(&[(indexer.key, 16), (indexer.query, 48)], 16);
        assert_eq!((products.len(), products[0].rows), (1, 64));
        assert_eq!(indexer.query_norm, indexer.key_norm + 64);
        assert_eq!(
            bytes - bytes_without,
            MatrixFormat::F16.matrix_bytes(64, 16) + 2 * 64
        );
    }

    #[test]
    fn places_streams_and_ngram_injection() {
        for joined in [true, false] {
            let model = load(qwen4_model(joined)).unwrap();
            let shape = decoder_shape(&model, DeviceCapacity::new(4, 1)).unwrap();
            let streams = StreamShape { count: 3, rank: 16 };
            assert_eq!(shape.streams, Some(streams));
            assert_eq!(shape.residual_length(), 48);
            assert_eq!(
                shape.ngram,
                Some(NgramShape {
                    input_length: 16,
                    kernel_length: 2,
                    dilation: 3,
                    ring_rows: 4,
                })
            );
            assert_eq!(
                shape.delta_net.unwrap().gate_activation,
                GateActivation::Sigmoid
            );

            let mut layout = WeightLayout::new(0x1000);
            let (placed, _) = layout.reserve_part(
                MatrixStorage::default(),
                &model,
                &(0..2),
                8,
                &two_layer_state(),
            );
            let mixer = |input: ResidualInput| {
                let ResidualInput::Streams(mixer) = input else {
                    panic!("the residual has several streams");
                };
                mixer
            };
            for layer in &placed.layers {
                for input in [layer.mixer_input, layer.feed_forward_input] {
                    // 48 norm weights, then 16 + 3 rows of 48 f16, padded to
                    // 32.
                    let mixer = mixer(input);
                    assert_eq!(streams.down_rows(), 32);
                    assert_eq!(mixer.down.address, mixer.norm + 192);
                    assert_eq!(
                        mixer.up.address,
                        mixer.down.address + MatrixFormat::F16.matrix_bytes(32, 48)
                    );
                }
            }
            // The mixer of the logits has the rows of the bottleneck alone.
            let output = mixer(placed.output.unwrap().input);
            assert_eq!(
                output.up.address,
                output.down.address + MatrixFormat::F16.matrix_bytes(16, 48)
            );

            let injection = placed.layers[0].injection.unwrap();
            assert_eq!(injection.ring, 0x500);
            // The key and the value form one product.
            assert_eq!(
                injection.value,
                injection.key.offset(MatrixFormat::F16.matrix_bytes(48, 16))
            );
            assert_eq!(injection.convolution, injection.convolution_norm + 192);
            assert_eq!(placed.layers[1].injection, None);
        }
    }

    /// A transport that acknowledges every command without executing it, and
    /// records the device ranges `(address, bytes)` that DMA writes.
    #[derive(Default)]
    struct AcknowledgingTransport {
        responses: RefCell<VecDeque<PoppedResponse>>,
        written: RefCell<Vec<(u64, u64)>>,
        launches: Cell<usize>,
    }

    impl Transport for AcknowledgingTransport {
        fn dram_info(&self) -> et_soc1::Result<DramInfo> {
            Ok(DramInfo {
                base: 0x80_0000_0000,
                size: 34 << 30,
                dma_max_elem_size: 1 << 27,
                dma_max_elem_count: 4,
                dma_alignment: 64,
            })
        }
        fn device_config(&self) -> et_soc1::Result<DeviceConfig> {
            Ok(DeviceConfig {
                shire_mask: 0xffff_ffff,
                cache_line: 64,
            })
        }
        fn fw_update(&self, _: &[u8]) -> et_soc1::Result<()> {
            unreachable!("no firmware is loaded")
        }
        fn sq_count(&self) -> et_soc1::Result<u16> {
            Ok(1)
        }
        fn sq_max_msg_size(&self) -> et_soc1::Result<u16> {
            Ok(4096)
        }
        fn push_sq(&self, _: u16, command: &[u8], _: u8) -> et_soc1::Result<bool> {
            let header = ResponseHeader::parse(command).expect("a command has a header");
            match header.msg_id {
                msg_id::KERNEL_LAUNCH_CMD => self.launches.set(self.launches.get() + 1),
                msg_id::DMA_WRITELIST_CMD => {
                    let nodes = &command[proto::CMN_HEADER_SIZE..];
                    for node in nodes.as_chunks::<32>().0 {
                        let address = u64::from_le_bytes(node[16..24].try_into().unwrap());
                        let bytes = u32::from_le_bytes(node[24..28].try_into().unwrap());
                        self.written.borrow_mut().push((address, bytes.into()));
                    }
                }
                _ => {}
            }
            // The message identifier of a response follows that of its
            // command; a status of zero is success.
            let mut bytes = vec![0; 64];
            bytes[..2].copy_from_slice(&64_u16.to_le_bytes());
            bytes[2..4].copy_from_slice(&header.tag_id.to_le_bytes());
            bytes[4..6].copy_from_slice(&(header.msg_id + 1).to_le_bytes());
            let response = PoppedResponse { bytes, cq_index: 0 };
            self.responses.borrow_mut().push_back(response);
            Ok(true)
        }
        fn pop_cq(&self) -> et_soc1::Result<Option<PoppedResponse>> {
            Ok(self.responses.borrow_mut().pop_front())
        }
        fn extract_trace(&self, _: u8) -> et_soc1::Result<Vec<u8>> {
            Ok(Vec::new())
        }
    }

    /// Uploads `model`, divided into parts of `layer_counts` layers, on one
    /// device.
    fn upload_divided<'a, Tr: Transport>(
        model: &'a ReferenceModel,
        device: &'a Device<Tr>,
        kernel: &'a LoadedKernel,
        n_shires: u32,
        layer_counts: &[usize],
        capacity: DeviceCapacity,
        storage: MatrixStorage,
    ) -> DeviceModel<'a, Tr> {
        let placements: Vec<PartPlacement<'a, Tr>> = layer_counts
            .iter()
            .map(|&layer_count| PartPlacement {
                device,
                kernel,
                n_shires,
                layer_count,
            })
            .collect();
        DeviceModel::upload_parts(model, &placements, capacity, storage).unwrap()
    }

    /// Uploads `model`, evaluates `tokens`, and checks that the upload writes
    /// each byte of the weights once, apart from the padding between them. The
    /// model is divided into parts of `layer_counts` layers on one device.
    fn check_upload(
        model: &ReferenceModel,
        n_shires: u32,
        positions: usize,
        tokens: &[u32],
        layer_counts: &[usize],
    ) {
        let part_count = layer_counts.len();
        let capacity = DeviceCapacity::new(positions, 2);
        let device = Device::with_transport(AcknowledgingTransport::default()).unwrap();
        let kernel = LoadedKernel {
            code_start_address: 0x1000,
        };
        for storage in [MatrixStorage::QuantisedWherePossible, MatrixStorage::F16] {
            device.transport().written.borrow_mut().clear();
            let mut on_device = upload_divided(
                model,
                &device,
                &kernel,
                n_shires,
                layer_counts,
                capacity,
                storage,
            );
            for part in on_device.parts() {
                let start = part.decoder.weights().rope_table.addr;
                let end = start + part.weight_bytes();
                let mut written = device.transport().written.borrow().clone();
                written.retain(|&(address, _)| (start..end).contains(&address));
                written.sort_unstable();
                let mut next = start;
                for (address, bytes) in written {
                    assert!(address >= next, "{address:#x} is written twice");
                    assert!(address - next < TENSOR_ALIGNMENT, "a gap at {next:#x}");
                    next = address + bytes;
                }
                assert!(next <= end && end - next < TENSOR_ALIGNMENT);
            }

            for schedule in [DecodeSchedule::Program, DecodeSchedule::Launches] {
                on_device.reset();
                on_device.set_schedule(schedule);
                for &token in tokens {
                    let launches = device.transport().launches.get();
                    on_device.evaluate_with_logits(token).unwrap();
                    let launches = device.transport().launches.get() - launches;
                    match schedule {
                        DecodeSchedule::Program => assert_eq!(launches, part_count),
                        DecodeSchedule::Launches => assert!(launches > part_count),
                    }
                }
                assert_eq!(on_device.position(), tokens.len());
            }

            // A batch is one program for each step and part.
            on_device.reset();
            on_device.set_schedule(DecodeSchedule::Program);
            for (batch, steps) in [(&tokens[..2], 1), (&tokens[..3], 2)] {
                on_device.reset();
                let launches = device.transport().launches.get();
                on_device.evaluate_batch_with_logits(batch).unwrap();
                assert_eq!(
                    device.transport().launches.get() - launches,
                    steps * part_count
                );
                assert_eq!(on_device.position(), batch.len());
            }
            let too_many = vec![0; positions - 2];
            assert!(matches!(
                on_device.evaluate_batch(&too_many),
                Err(DeviceError::ContextFull(_))
            ));

            // A restored state is written where it was saved from: over the
            // state matrices, the latest rows of the convolutions and the open
            // keys, and nowhere else.
            on_device.reset();
            assert_eq!(on_device.saved_position(), None);
            on_device.evaluate(tokens[0]).unwrap();
            on_device.save().unwrap();
            let preceding_tokens = on_device.preceding_tokens.clone();
            on_device.evaluate(tokens[1]).unwrap();
            device.transport().written.borrow_mut().clear();
            on_device.restore().unwrap();
            assert_eq!(on_device.position(), 1);
            assert_eq!(on_device.saved_position(), Some(1));
            assert_eq!(on_device.preceding_tokens, preceding_tokens);
            let written = device.transport().written.borrow().clone();
            let regions: Vec<(u64, u64)> = on_device
                .overwritten_regions(1)
                .map(|(_, address, bytes)| (address, bytes as u64))
                .collect();
            assert_eq!(written, regions);
            let bytes: u64 = regions.iter().map(|&(_, bytes)| bytes).sum();
            let shape = on_device.last_decoder().shape();
            let open_key_bytes: u64 = on_device
                .parts()
                .iter()
                .flat_map(|part| &part.decoder.weights().layers)
                .filter_map(|layer| match &layer.mixer {
                    TokenMixer::Attention(attention) => attention.indexer.as_ref(),
                    _ => None,
                })
                .map(|indexer| {
                    assert!(regions.iter().any(|&(start, _)| start == indexer.open_keys));
                    let open_key_bytes = shape.indexer.unwrap().open_key_bytes();
                    open_key_bytes.next_multiple_of(TENSOR_ALIGNMENT)
                })
                .sum();
            let ring_bytes: u64 = on_device
                .parts()
                .iter()
                .flat_map(|part| &part.rings)
                .map(|ring| ((ring.row_count - 1) * ring.row_bytes) as u64)
                .sum();
            assert_eq!(
                bytes + ring_bytes,
                on_device.recurrent_state_bytes() + open_key_bytes
            );
        }
    }

    #[test]
    fn uploads_every_weight_once() {
        for joined in [true, false] {
            let model = load(qwen4_model(joined)).unwrap();
            for layer_counts in [&[2][..], &[1, 1]] {
                check_upload(&model, 2, 4, &[1, 2, 3, 1], layer_counts);
                // A context in which the indexer is effective.
                check_upload(&model, 2, 16, &[1, 2, 3, 1, 5, 4, 7], layer_counts);
            }
        }
        let model = load(experts_model()).unwrap();
        for layer_counts in [&[2][..], &[1, 1]] {
            check_upload(&model, 2, 8, &[1, 2, 3], layer_counts);
        }
    }

    #[test]
    fn divides_layers_by_the_memory_of_each_card() {
        assert_eq!(layer_ranges(&[2, 1, 3], 6).unwrap(), [0..2, 2..3, 3..6]);
        for counts in [&[][..], &[6, 0], &[2, 3], &[4, 3]] {
            assert!(layer_ranges(counts, 6).is_err(), "{counts:?}");
        }

        let model = load(qwen4_model(true)).unwrap();
        let capacity = DeviceCapacity::new(16, 2);
        let storage = MatrixStorage::default();
        let divide = |available: &[u64]| divide_layers(&model, capacity, storage, available);
        let ample = 2 * WORKING_MEMORY_BYTES;
        assert_eq!(divide(&[ample]).unwrap(), [2]);
        assert_eq!(divide(&[ample, ample]).unwrap(), [1, 1]);
        // More cards than layers.
        assert!(divide(&[ample; 3]).is_err());
        assert!(divide(&[]).is_err());

        // The memory that the estimate requires is that which the parts occupy.
        let device = Device::with_transport(AcknowledgingTransport::default()).unwrap();
        let kernel = LoadedKernel {
            code_start_address: 0x1000,
        };
        for layer_counts in [&[2][..], &[1, 1]] {
            let on_device =
                upload_divided(&model, &device, &kernel, 2, layer_counts, capacity, storage);
            let required: Vec<u64> = on_device
                .parts()
                .iter()
                .map(|part| part.weight_bytes() + part.state_bytes() + WORKING_MEMORY_BYTES)
                .collect();
            assert_eq!(divide(&required).unwrap(), layer_counts);
            for index in 0..required.len() {
                let mut insufficient = required.clone();
                insufficient[index] -= 1;
                assert!(divide(&insufficient).is_err());
            }
        }
    }

    /// Rows beyond the end of a matrix are zero in f16 and in Q8_0.
    #[test]
    fn pads_the_rows_of_a_matrix() {
        for (tensor_type, format) in [
            (GgmlType::F32, MatrixFormat::F16),
            (GgmlType::Q8_0, MatrixFormat::Q8_0),
        ] {
            let mut bytes = GgufBuilder::new()
                .tensor("matrix", &[32, 19], tensor_type)
                .build();
            let row_bytes = if format == MatrixFormat::F16 { 128 } else { 34 };
            let start = bytes.len() - (19_usize * row_bytes).next_multiple_of(32);
            let mut stored = Vec::new();
            for (index, byte) in bytes[start..][..19 * row_bytes].iter_mut().enumerate() {
                // Of an f32 only the two upper bytes are set, so that the
                // value is exact in f16: 1 + n / 128.
                *byte = match (format, index % 4) {
                    (MatrixFormat::F16, 0 | 1) => 0,
                    (MatrixFormat::F16, 2) => 0x80 | (index / 4 % 64) as u8,
                    (MatrixFormat::F16, _) => 0x3f,
                    _ => (index % 59) as u8,
                };
                stored.push(*byte);
            }
            let weights = ModelWeights::from_bytes(&bytes);
            let matrix = weights.matrix("matrix", 32, 19).unwrap();
            let rows = RowSelection::padded(19);
            assert_eq!(rows.count, 32);
            let packed = [0, 16]
                .map(|first_row| pack_block(&weights, &matrix, rows, first_row, format).unwrap())
                .concat();

            stored.resize(32 * row_bytes, 0);
            let expected = if format == MatrixFormat::F16 {
                let values: Vec<f32> = stored
                    .as_chunks::<4>()
                    .0
                    .iter()
                    .map(|bytes| f32::from_le_bytes(*bytes))
                    .collect();
                pack_f16_matrix(32, 32, &values)
                    .unwrap()
                    .iter()
                    .flat_map(|word| word.to_le_bytes())
                    .collect()
            } else {
                pack_q8_0_matrix(32, 32, &stored).unwrap()
            };
            assert!(packed == expected, "{format:?}");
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

    #[test]
    fn history_of_a_ring_is_that_of_the_latest_tokens() {
        let ring = HistoryRing {
            address: 0x1000,
            row_count: 8,
            row_bytes: 64,
            history_length: 3,
        };
        for position in 0..40 {
            let regions: Vec<(u64, usize)> = ring.history(position).collect();
            let rows: Vec<usize> = regions
                .iter()
                .flat_map(|&(address, bytes)| {
                    let first = (address - ring.address) as usize / ring.row_bytes;
                    first..first + bytes / ring.row_bytes
                })
                .collect();
            let expected: Vec<usize> = (position.saturating_sub(3)..position)
                .map(|preceding| preceding % ring.row_count)
                .collect();
            assert_eq!(rows, expected, "position {position}");
        }
        assert_eq!(
            ring.history(10).collect::<Vec<_>>(),
            [(0x1000 + 7 * 64, 64), (0x1000, 2 * 64)]
        );
        let without_history = HistoryRing {
            row_count: 1,
            history_length: 0,
            ..ring
        };
        assert_eq!(without_history.history(5).count(), 0);
    }

    #[test]
    fn probability_is_that_of_the_normalised_exponentials() {
        let logits = [1.0_f32, 3.0, -2.0, 2.5, f32::NEG_INFINITY, -90.0];
        let sum: f32 = logits.iter().map(|logit| logit.exp()).sum();
        let expected = 3.0_f32.exp() / sum;
        assert!((greatest_probability(&logits, 1) - expected).abs() < 1e-6);
        assert_eq!(greatest_probability(&[-40.0, 7.0], 1), 1.0);
        assert_eq!(greatest_probability(&[2.0; 4], 0), 0.25);
    }

    #[test]
    fn prediction_follows_the_model() {
        let mut progress = PredictionProgress::default();
        // The first token has no preceding residual.
        assert_eq!(
            progress.outstanding(Some(7), false),
            Some((vec![7], PrecedingResidual::Zero))
        );
        progress.record_prediction(1, Some(7));
        assert_eq!(progress.outstanding(Some(7), false), None);
        assert_eq!(progress.outstanding(None, false), None);
        progress.record_step(&[7, 8, 9, 10]);
        progress.withdraw(1);
        assert_eq!(
            progress.outstanding(Some(11), false),
            Some((vec![8, 9, 11], PrecedingResidual::Model(0)))
        );
        assert_eq!(progress.evaluated, 1);
        progress.record_prediction(3, Some(11));
        // Another token at the position of the last one, or its repetition,
        // follows the residual of the third token of the step.
        assert_eq!(
            progress.clone().outstanding(Some(12), false),
            Some((vec![12], PrecedingResidual::Model(2)))
        );
        assert_eq!(
            progress.outstanding(Some(11), true),
            Some((vec![11], PrecedingResidual::Model(2)))
        );
        progress.record_prediction(1, Some(11));
        progress.record_step(&[11]);
        assert_eq!(
            progress.outstanding(Some(13), false),
            Some((vec![13], PrecedingResidual::Model(0)))
        );
    }

    /// Comparison of the device with the host reference, for small models of
    /// each architecture with pseudo-random weights, in the emulator of the
    /// SDK. The environment variable `ET_LLAMA_DECODE_KERNEL` names the
    /// `decode-rs` image, and `ET_SDK_PREFIX` the SDK if it is not in
    /// `/opt/et`. The operators run on `ET_LLAMA_EMULATED_SHIRES` shires, one
    /// if it is absent; only several show whether the shires see what the
    /// others have written.
    ///
    /// A process holds one emulator at a time: the tests run in sequence
    /// (`--test-threads=1`) or each in a process of its own (`--exact`).
    #[cfg(feature = "emu")]
    mod emulator {
        use super::*;
        use crate::gguf::tests::parse;
        use crate::reference::WeightRounding;
        use crate::reference::prediction::tests::predicting_model;

        const CAPACITY: usize = 16;
        const TOKENS: [u32; CAPACITY] = [1, 2, 9, 1, 3, 5, 14, 2, 2, 7, 11, 0, 4, 8, 1, 6];
        /// Greatest difference of a logit, relative to the largest magnitude
        /// of the logits of the position.
        const TOLERANCE: f32 = 1e-5;

        fn randomised_model(builder: GgufBuilder) -> ReferenceModel {
            let mut bytes = builder.build();
            let names: Vec<String> = parse(&bytes)
                .unwrap()
                .tensors
                .iter()
                .map(|tensor| tensor.name.clone())
                .collect();
            for (seed, name) in names.iter().enumerate() {
                randomise_tensor(&mut bytes, name, seed as u64 + 1);
            }
            ReferenceModel::load(ModelWeights::from_bytes(&bytes))
                .unwrap()
                .with_weight_rounding(WeightRounding::F16)
        }

        #[track_caller]
        fn assert_close(description: &str, device: &[f32], host: &[f32]) {
            let magnitude = host.iter().fold(0.0_f32, |largest, x| largest.max(x.abs()));
            assert!(magnitude > 0.0 && magnitude.is_finite(), "{description}");
            let difference = device
                .iter()
                .zip(host)
                .map(|(device, host)| (device - host).abs())
                .fold(
                    0.0_f32,
                    |largest, x| if x.is_nan() { x } else { largest.max(x) },
                );
            eprintln!("{description}: difference {difference:.2e} of {magnitude:.2e}");
            assert!(difference <= TOLERANCE * magnitude, "{description}");
        }

        /// The emulated device, the kernel on it and the number of shires on
        /// which it runs.
        fn open_emulator() -> (Device<impl Transport>, LoadedKernel, u32) {
            let kernel_path = std::env::var("ET_LLAMA_DECODE_KERNEL").expect("the decode-rs image");
            let sdk = std::env::var("ET_SDK_PREFIX").unwrap_or_else(|_| "/opt/et".to_owned());
            let run_directory = std::env::temp_dir().join(format!("sysemu-{}", std::process::id()));
            std::fs::create_dir_all(&run_directory).unwrap();
            let device = Device::open_emulator(sdk, &run_directory).unwrap();
            let kernel = device
                .load_kernel(&std::fs::read(kernel_path).unwrap())
                .unwrap();
            let n_shires = std::env::var("ET_LLAMA_EMULATED_SHIRES")
                .map_or(1, |count| count.parse().expect("a number of shires"));
            (device, kernel, n_shires)
        }

        /// The tokens that the prediction layer of `model` proposes on the host,
        /// of the first `vocabulary` tokens, after the first `position` tokens
        /// of [`TOKENS`] and the token `next`, and the logits from which the
        /// last of them is chosen.
        fn proposals_on_host(
            model: &ReferenceModel,
            position: usize,
            next: u32,
            count: usize,
            vocabulary: usize,
        ) -> (Vec<u32>, Vec<f32>) {
            let mut session = model.session(CAPACITY);
            let mut prediction = model.prediction_session(CAPACITY).unwrap();
            for &token in &TOKENS[..position] {
                prediction
                    .evaluate(Some(session.residual()), token)
                    .unwrap();
                session.evaluate(token).unwrap();
            }
            prediction.evaluate(Some(session.residual()), next).unwrap();
            let mut proposals = vec![most_probable(&prediction.logits()[..vocabulary])];
            while proposals.len() < count {
                let token = proposals[proposals.len() - 1];
                prediction.evaluate(None, token).unwrap();
                proposals.push(most_probable(&prediction.logits()[..vocabulary]));
            }
            (proposals, prediction.logits()[..vocabulary].to_vec())
        }

        /// The proposals of the device are those of the host, and the logits of
        /// trials those of the tokens evaluated one by one, whatever tokens are
        /// withdrawn between, and after a return to a saved state. A divided
        /// model computes the same logits exactly. The proposals are of the first
        /// `draft_vocabulary` tokens.
        fn check_speculation(draft_length: usize, draft_vocabulary: usize) {
            let (device, kernel, n_shires) = open_emulator();
            let model = predicting_model().with_weight_rounding(WeightRounding::F16);
            let mut on_host = model.session(CAPACITY);
            let expected: Vec<Vec<f32>> = TOKENS
                .iter()
                .map(|&token| on_host.evaluate_with_logits(token).unwrap().to_vec())
                .collect();
            let capacity = DeviceCapacity {
                positions: CAPACITY,
                batch_length: 5,
                draft_length,
                copy_length: 0,
                draft_vocabulary,
            };
            let [undivided, divided] = [&[2][..], &[1, 1]].map(|layer_counts| {
                let mut on_device = upload_divided(
                    &model,
                    &device,
                    &kernel,
                    n_shires,
                    layer_counts,
                    capacity,
                    MatrixStorage::F16,
                );
                speculate(&model, &mut on_device, &expected)
            });
            assert!(undivided == divided, "the logits of the divided model");
        }

        /// The evaluations of [`check_speculation`] on `on_device`, whose logits
        /// are returned; `expected` holds those of the host after each token.
        fn speculate(
            model: &ReferenceModel,
            on_device: &mut DeviceModel<'_, impl Transport>,
            expected: &[Vec<f32>],
        ) -> Vec<Vec<f32>> {
            let draft_length = on_device.draft_length();
            let vocabulary = on_device.prediction_activations().logits.len();
            let computed = RefCell::new(Vec::new());
            let draft = |on_device: &mut DeviceModel<'_, _>, next, count| {
                let position = on_device.position();
                let proposals = on_device.draft(next, count).unwrap();
                let (tokens, logits) = proposals_on_host(model, position, next, count, vocabulary);
                assert_close(
                    &format!("{count} proposals at {position}"),
                    &on_device.logits,
                    &logits,
                );
                assert_eq!(proposals, tokens);
                computed.borrow_mut().push(on_device.logits.clone());
            };
            // A trial of which `kept` tokens remain.
            let trial = |on_device: &mut DeviceModel<'_, _>, kept: usize| {
                let position = on_device.position();
                let length = (draft_length + 1).min(CAPACITY - position);
                let tokens: Vec<u32> = (0..length)
                    .map(|index| TOKENS[position + index] ^ u32::from(index >= kept))
                    .collect();
                on_device.evaluate_trial(&tokens).unwrap();
                for index in 0..kept {
                    assert_close(
                        &format!("token {index} of a trial at {position}, {kept} kept"),
                        on_device.trial_logits(index),
                        &expected[position + index],
                    );
                }
                computed.borrow_mut().push(on_device.logits.clone());
                on_device.withdraw(length - kept);
                assert_eq!(on_device.position(), position + kept);
            };

            // From position zero, where no residual precedes.
            draft(on_device, TOKENS[0], draft_length);
            trial(on_device, 1);
            // A token other than that for which the proposals were made.
            draft(on_device, TOKENS[1] ^ 1, 1);
            draft(on_device, TOKENS[1], draft_length);
            trial(on_device, draft_length + 1);
            // Tokens accepted, of which the layer has yet to evaluate some.
            draft(on_device, TOKENS[draft_length + 2], draft_length.min(2));
            trial(on_device, 1);
            // A state saved after a withdrawal, with a trial pending.
            trial(on_device, draft_length);
            let saved = on_device.position();
            on_device.save().unwrap();
            let resume = |on_device: &mut DeviceModel<'_, _>| {
                draft(on_device, TOKENS[saved], draft_length);
                trial(on_device, 1);
                draft(on_device, TOKENS[saved + 1], 1);
            };
            resume(on_device);
            on_device.restore().unwrap();
            resume(on_device);
            // A state saved one token ahead, then a batch across the end of the
            // trials, and the last position.
            on_device.save().unwrap();
            on_device.restore().unwrap();
            let position = on_device.position();
            let logits = on_device
                .evaluate_batch_with_logits(&TOKENS[position..CAPACITY - 2])
                .unwrap();
            assert_close("a batch", logits, &expected[CAPACITY - 3]);
            draft(on_device, TOKENS[CAPACITY - 2], 1);
            trial(on_device, 2.min(draft_length + 1));
            assert!(on_device.draft(0, draft_length).unwrap().is_empty());

            // A new sequence in place of one with a trial pending.
            on_device.reset();
            draft(on_device, TOKENS[0], 1);
            trial(on_device, 1);
            // Proposals withheld, all and all but the first, before a trial.
            draft(on_device, TOKENS[1], 1);
            let first = greatest_probability(&on_device.logits, most_probable(&on_device.logits));
            let (proposals, _) = proposals_on_host(model, 1, TOKENS[1], 1, vocabulary);
            for (threshold, count) in [(1.0, 0), (0.999 * first, 1)] {
                on_device.set_draft_threshold(threshold);
                assert_eq!(
                    on_device.draft(TOKENS[1], draft_length).unwrap(),
                    proposals[..count]
                );
                trial(on_device, 1);
                on_device.reset();
                on_device.set_draft_threshold(0.0);
                draft(on_device, TOKENS[0], 1);
                trial(on_device, 1);
            }
            computed.into_inner()
        }

        /// Trials of tokens that the prediction layer has not proposed, and of
        /// more than it proposes, give the logits of the tokens evaluated one by
        /// one, and the proposals made between them are those of the host.
        fn check_copies(draft_length: usize) {
            const COPY_LENGTH: usize = 4;
            let (device, kernel, n_shires) = open_emulator();
            let model = predicting_model().with_weight_rounding(WeightRounding::F16);
            let mut on_host = model.session(CAPACITY);
            let expected: Vec<Vec<f32>> = TOKENS
                .iter()
                .map(|&token| on_host.evaluate_with_logits(token).unwrap().to_vec())
                .collect();
            let capacity = DeviceCapacity {
                draft_length,
                copy_length: COPY_LENGTH,
                ..DeviceCapacity::new(CAPACITY, COPY_LENGTH + 1)
            };
            let mut on_device = DeviceModel::upload(
                &model,
                &device,
                &kernel,
                n_shires,
                capacity,
                MatrixStorage::F16,
            )
            .unwrap();
            // The tokens of each trial that remain; proposals precede every
            // second one.
            for (index, kept) in [1, 5, 2, 1, 4, 3].into_iter().enumerate() {
                let position = on_device.position();
                if draft_length > 0 && index % 2 == 1 {
                    let next = TOKENS[position];
                    let vocabulary = on_device.prediction_activations().logits.len();
                    let (proposals, _) =
                        proposals_on_host(&model, position, next, draft_length, vocabulary);
                    assert_eq!(on_device.draft(next, draft_length).unwrap(), proposals);
                }
                let length = (COPY_LENGTH + 1).min(CAPACITY - position);
                let kept = kept.min(length);
                let tokens: Vec<u32> = (0..length)
                    .map(|index| TOKENS[position + index] ^ u32::from(index >= kept))
                    .collect();
                on_device.evaluate_trial(&tokens).unwrap();
                for index in 0..kept {
                    assert_close(
                        &format!("token {index} of a trial at {position}, {kept} kept"),
                        on_device.trial_logits(index),
                        &expected[position + index],
                    );
                }
                on_device.withdraw(length - kept);
            }
            assert!(on_device.position() > 2 * (COPY_LENGTH + 1));
        }

        /// Sequences evaluated in alternation compute the logits of the same
        /// sequences evaluated one after the other, exactly.
        fn check_alternation(model: &ReferenceModel, draft_length: usize) {
            const SEQUENCES: usize = 3;
            const COPY: usize = SEQUENCES;
            let (device, kernel, n_shires) = open_emulator();
            let capacity = DeviceCapacity {
                draft_length,
                ..DeviceCapacity::new(CAPACITY, 5)
            };
            // The first evaluation of a sequence retains one token of its trial.
            let saved_position = |sequence| 2 + sequence + usize::from(draft_length > 0);
            // The tokens of each sequence differ from the first onwards.
            let token = |sequence: usize, position: usize| {
                TOKENS[(position + 5 * sequence) % CAPACITY] ^ sequence as u32
            };
            // One of four evaluations of a sequence, of different lengths in
            // different sequences; the last begins from the saved state.
            let evaluate = |on_device: &mut DeviceModel<'_, _>, sequence: usize, stage: usize| {
                let mut computed = Vec::new();
                if stage == 1 {
                    on_device.save().unwrap();
                } else if stage == 3 {
                    assert_eq!(on_device.saved_position(), Some(saved_position(sequence)));
                    on_device.restore().unwrap();
                }
                let first = on_device.position();
                let length = if stage == 0 { 2 + sequence } else { 3 };
                let tokens: Vec<u32> = (first..first + length)
                    .map(|position| token(sequence, position))
                    .collect();
                computed.extend_from_slice(on_device.evaluate_batch_with_logits(&tokens).unwrap());
                if draft_length > 0 {
                    // The next sequence is selected with a token withdrawn and
                    // the updates of a trial pending.
                    let next = token(sequence, first + length);
                    let proposals = on_device.draft(next, draft_length).unwrap();
                    computed.extend_from_slice(&on_device.logits);
                    let trial = [&[next], &proposals[..]].concat();
                    computed.extend_from_slice(on_device.evaluate_trial(&trial).unwrap());
                    on_device.withdraw(proposals.len());
                }
                computed
            };
            let [successive, alternating, divided] =
                [(&[2][..], false), (&[2], true), (&[1, 1], true)].map(
                    |(layer_counts, alternates)| {
                        let mut on_device = upload_divided(
                            model,
                            &device,
                            &kernel,
                            n_shires,
                            layer_counts,
                            capacity,
                            MatrixStorage::F16,
                        );
                        let mut computed = vec![Vec::new(); SEQUENCES];
                        for step in 0..4 * SEQUENCES {
                            let (sequence, stage) = if alternates {
                                (step % SEQUENCES, step / SEQUENCES)
                            } else {
                                (step / 4, step % 4)
                            };
                            if alternates {
                                on_device.select_sequence(sequence).unwrap();
                            } else if stage == 0 {
                                on_device.reset();
                            }
                            if alternates && (sequence, stage) == (1, 1) {
                                on_device.copy_sequence_to(COPY).unwrap();
                            }
                            computed[sequence].push(evaluate(&mut on_device, sequence, stage));
                            if alternates && (sequence, stage) == (2, 1) {
                                // The copy of the second sequence, after which
                                // the device has evaluated the third, continues
                                // as the second did.
                                on_device.select_sequence(COPY + 1).unwrap();
                                on_device.copy_sequence_from(COPY).unwrap();
                                assert_eq!(on_device.saved_position(), None);
                                let copied = evaluate(&mut on_device, 1, stage);
                                assert!(copied == computed[1][stage], "a copied sequence");
                                on_device.discard_sequence(COPY);
                            }
                        }
                        if alternates {
                            on_device.discard_sequence(0);
                            on_device.select_sequence(0).unwrap();
                            assert_eq!(
                                (on_device.position(), on_device.saved_position()),
                                (0, None)
                            );
                            on_device.select_sequence(1).unwrap();
                            assert_eq!(on_device.saved_position(), Some(saved_position(1)));
                        }
                        computed
                    },
                );
            assert!(successive == alternating, "sequences in alternation");
            assert!(successive == divided, "sequences of the divided model");
        }

        #[test]
        fn alternates_hybrid() {
            check_alternation(&randomised_model(hybrid_model()), 0);
        }

        #[test]
        fn alternates_qwen4() {
            check_alternation(&randomised_model(qwen4_model(true)), 0);
        }

        #[test]
        fn alternates_speculating() {
            let model = predicting_model().with_weight_rounding(WeightRounding::F16);
            check_alternation(&model, 2);
        }

        #[test]
        fn speculates_by_1() {
            check_speculation(1, 16);
        }

        #[test]
        fn speculates_by_2() {
            check_speculation(2, usize::MAX);
        }

        #[test]
        fn speculates_by_4() {
            check_speculation(4, 20);
        }

        #[test]
        fn evaluates_copies_without_a_prediction_layer() {
            check_copies(0);
        }

        #[test]
        fn evaluates_copies_longer_than_the_proposals() {
            check_copies(2);
        }

        /// Evaluation in steps of `batch_length` tokens gives the logits of the
        /// host reference: from position zero onwards or, if `resumes`, in
        /// batches at other positions and after a return to a saved state. A
        /// divided model computes the same logits exactly.
        fn check(name: &str, builder: GgufBuilder, batch_length: usize, resumes: bool) {
            let (device, kernel, n_shires) = open_emulator();
            let model = randomised_model(builder);
            let mut on_host = model.session(CAPACITY);
            let expected: Vec<Vec<f32>> = TOKENS
                .iter()
                .map(|&token| on_host.evaluate_with_logits(token).unwrap().to_vec())
                .collect();
            let [undivided, divided] = [&[2][..], &[1, 1]].map(|layer_counts| {
                let mut on_device = upload_divided(
                    &model,
                    &device,
                    &kernel,
                    n_shires,
                    layer_counts,
                    DeviceCapacity::new(CAPACITY, batch_length),
                    MatrixStorage::F16,
                );
                let name = format!("{name} in {} parts", layer_counts.len());
                evaluate(&name, &mut on_device, &expected, resumes)
            });
            assert!(
                undivided == divided,
                "{name}: the logits of the divided model"
            );
        }

        /// The evaluations of [`check`] on `on_device`, whose logits are
        /// returned; `expected` holds those of the host after each token.
        fn evaluate(
            name: &str,
            on_device: &mut DeviceModel<'_, impl Transport>,
            expected: &[Vec<f32>],
            resumes: bool,
        ) -> Vec<Vec<f32>> {
            let batch_length = on_device.batch_length();
            let mut computed = Vec::new();
            if resumes {
                // Steps of one token follow and precede batches, which do
                // not begin at a multiple of their length.
                on_device.evaluate(TOKENS[0]).unwrap();
                on_device.evaluate_batch(&TOKENS[1..7]).unwrap();
                on_device.save().unwrap();
                let mut from_saved = |tokens: &[u32]| {
                    let logits = on_device.evaluate_batch_with_logits(tokens).unwrap();
                    let logits = logits.to_vec();
                    on_device.restore().unwrap();
                    logits
                };
                let first = from_saved(&TOKENS[7..]);
                assert_close(&format!("{name}, resumed"), &first, &expected[CAPACITY - 1]);
                assert_eq!(from_saved(&TOKENS[7..]), first);
                computed.push(first);
                on_device.evaluate_batch(&TOKENS[7..12]).unwrap();
                let logits = on_device.evaluate_with_logits(TOKENS[12]).unwrap();
                assert_close(
                    &format!("{name}, a token after batches"),
                    logits,
                    &expected[12],
                );
                computed.push(logits.to_vec());
            } else {
                for (index, batch) in TOKENS.chunks(batch_length).enumerate() {
                    let logits = on_device.evaluate_batch_with_logits(batch).unwrap();
                    let position = (index * batch_length + batch.len()) - 1;
                    assert_close(
                        &format!("{name}, position {position}"),
                        logits,
                        &expected[position],
                    );
                    computed.push(logits.to_vec());
                }
            }
            computed
        }

        macro_rules! cases {
            ($($name:ident: $builder:expr, $batch_length:literal, $resumes:literal;)*) => {
                $(
                    #[test]
                    fn $name() {
                        check(stringify!($name), $builder, $batch_length, $resumes);
                    }
                )*
            };
        }

        cases! {
            hybrid_by_1: hybrid_model(), 1, false;
            hybrid_resumed_by_1: hybrid_model(), 1, true;
            hybrid_by_3: hybrid_model(), 3, false;
            hybrid_resumed_by_3: hybrid_model(), 3, true;
            hybrid_by_5: hybrid_model(), 5, false;
            hybrid_resumed_by_5: hybrid_model(), 5, true;
            hybrid_by_16: hybrid_model(), 16, false;
            hybrid_resumed_by_16: hybrid_model(), 16, true;
            experts_by_1: experts_model(), 1, false;
            experts_resumed_by_1: experts_model(), 1, true;
            experts_by_3: experts_model(), 3, false;
            experts_resumed_by_3: experts_model(), 3, true;
            experts_by_5: experts_model(), 5, false;
            experts_resumed_by_5: experts_model(), 5, true;
            experts_by_16: experts_model(), 16, false;
            experts_resumed_by_16: experts_model(), 16, true;
            qwen4_by_1: qwen4_model(true), 1, false;
            qwen4_resumed_by_1: qwen4_model(true), 1, true;
            qwen4_by_3: qwen4_model(true), 3, false;
            qwen4_resumed_by_3: qwen4_model(true), 3, true;
            qwen4_by_5: qwen4_model(true), 5, false;
            qwen4_resumed_by_5: qwen4_model(true), 5, true;
            qwen4_by_16: qwen4_model(true), 16, false;
            qwen4_resumed_by_16: qwen4_model(true), 16, true;
        }
    }
}
