//! Host reference implementation of the forward pass, in f32.
//!
//! The model is a decoder-only transformer of the Llama family:
//!
//! ```text
//! x = embedding[token]
//! for each layer:
//!     h = rms_norm(x) * attn_norm
//!     q, k, v = Wq h + bq, Wk h + bk, Wv h + bv      (biases: Qwen2 only)
//!     q, k = rope(q, position), rope(k, position)
//!     append k, v to the cache of the layer
//!     x = x + Wo attention(q, cache)                 (grouped-query, causal)
//!     h = rms_norm(x) * ffn_norm
//!     x = x + Wdown (silu(Wgate h) * Wup h)
//! logits = Woutput (rms_norm(x) * output_norm)
//! ```
//!
//! In Qwen3.5 three layers of every four replace the attention by a Gated
//! DeltaNet, whose recurrence is in [`delta_net`](crate::delta_net):
//!
//! ```text
//!     q, k, v = silu(convolution(Wqkv h))            (over the last 4 tokens)
//!     q, k = l2_normalise(q), l2_normalise(k)        (per head)
//!     g = a * softplus(Walpha h + b)                 (per value head, a < 0)
//!     beta = sigmoid(Wbeta h)                        (per value head)
//!     o = delta_net(q, k, v, g, beta)
//!     x = x + Wo (rms_norm(o) * norm * silu(Wz h))   (norm per head)
//! ```
//!
//! and the fourth is an attention whose queries and keys are normalised per
//! head before the rotary embedding and whose output is multiplied by the
//! sigmoid of a gate, a further projection of `h`.
//!
//! In Qwen3.6 35B-A3B the feed-forward network is a mixture of experts. A
//! router chooses the few experts evaluated for each token, and one further
//! expert, shared by all tokens, is scaled by a gate of its own:
//!
//! ```text
//!     p = softmax(Wrouter h)                         (over all experts)
//!     E = the experts of largest p
//!     w[e] = p[e] / sum over E of p
//!     f[e] = Wdown[e] (silu(Wgate[e] h) * Wup[e] h)
//!     x = x + sum over E of w[e] f[e] + sigmoid(ws h) f[shared]
//! ```
//!
//! Qwen 4 35B-A3B keeps the layers of Qwen3.6, except that the output gate of
//! its Gated DeltaNet is a sigmoid, and changes what surrounds them: the
//! residual is divided into streams, each attention reads a chosen part of the
//! cache, and an embedding of the preceding n-grams enters at one layer. These
//! parts are in [`qwen4`].
//!
//! Weights are read in place from the memory-mapped file and converted to f32
//! as they are used; activations are held in f32, and the key/value cache in
//! f32 or, with [`ReferenceModel::with_cache_format`], in f16 rounded as the
//! device rounds it. The implementation favours clarity over speed: it is
//! the oracle against which the device implementation is checked.
//! Matrix-vector products are distributed over the host's cores by rayon.

pub mod prediction;
pub mod qwen4;

use std::collections::HashSet;
use std::fmt;

use et_llm::decode::{KvCacheFormat, f16_round};
use rayon::prelude::*;

use crate::delta_net::{ConvolutionHistory, DeltaNetShape, DeltaNetState, l2_normalise, softplus};
use crate::gguf::GgufFile;
use crate::model::{
    ExpertShape, ModelConfig, ModelConfigError, NGRAM_TABLE_TENSOR, OUTPUT_TENSOR,
    QWEN4_ARCHITECTURE, TOKEN_EMBEDDING_TENSOR,
};
use crate::weights::{Matrix, ModelWeights, WeightsError, shared_quantised_format};
use prediction::{PredictionLayer, PredictionSession};
use qwen4::{Indexer, IndexerState, NgramEmbedding, StreamMixer};

/// Default base frequency of the rotary position embedding.
const DEFAULT_ROPE_FREQUENCY_BASE: f32 = 10_000.0;

/// Name of the optional tensor of rotary frequency factors (Llama 3).
const ROPE_FACTORS_TENSOR: &str = "rope_freqs.weight";

/// Name of the weight of the final RMS normalisation.
const OUTPUT_NORM_TENSOR: &str = "output_norm.weight";

/// Prefix of the names of the tensors that mix the residual streams into the
/// input of the output projection.
const OUTPUT_MIXER_PREFIX: &str = "output_hc";

/// Number of unused tensors named in the error that refuses a model.
const LISTED_UNUSED_TENSORS: usize = 4;

/// Rows of a matrix-vector product given to one rayon task.
const ROWS_PER_TASK: usize = 16;

/// Least value by which the weights of the chosen experts are divided, the
/// smallest normal f16 number, as in llama.cpp.
const SMALLEST_ROUTING_SUM: f32 = 6.103_515_6e-5;

/// Failure to load a model or to evaluate a token.
#[derive(Debug)]
pub enum ReferenceError {
    Weights(WeightsError),
    Config(ModelConfigError),
    /// The model uses a feature the reference does not implement.
    Unsupported(String),
    /// The token is outside the vocabulary.
    TokenOutOfRange {
        token: u32,
        vocabulary_size: usize,
    },
    /// The key/value cache is full.
    ContextFull(usize),
}

impl fmt::Display for ReferenceError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Weights(error) => write!(formatter, "{error}"),
            Self::Config(error) => write!(formatter, "{error}"),
            Self::Unsupported(feature) => {
                write!(formatter, "not supported by the host reference: {feature}")
            }
            Self::TokenOutOfRange {
                token,
                vocabulary_size,
            } => write!(
                formatter,
                "token {token} is outside the vocabulary of {vocabulary_size} tokens"
            ),
            Self::ContextFull(capacity) => {
                write!(formatter, "the context of {capacity} tokens is full")
            }
        }
    }
}

impl std::error::Error for ReferenceError {}

impl From<WeightsError> for ReferenceError {
    fn from(error: WeightsError) -> Self {
        Self::Weights(error)
    }
}

impl From<ModelConfigError> for ReferenceError {
    fn from(error: ModelConfigError) -> Self {
        Self::Config(error)
    }
}

/// Pairing of the dimensions that the rotary position embedding rotates.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RopeStyle {
    /// Adjacent dimensions `(2i, 2i + 1)` (Llama, whose GGUF conversion
    /// permutes the query and key weights to suit).
    Interleaved,
    /// Dimensions `(i, i + n/2)` of the rotated span (Qwen2, Qwen3.5, GPT-NeoX).
    Halves,
}

/// Parameters of the rotary position embedding.
#[derive(Clone, Debug)]
pub struct Rope {
    pub style: RopeStyle,
    /// Leading dimensions of each head that are rotated.
    pub rotated_dimensions: usize,
    /// Inverse frequency of each rotated pair, `1 / (base^(2i/n) * factor_i)`,
    /// including any linear scaling.
    pub inverse_frequencies: Vec<f32>,
}

impl Rope {
    /// Rotates each head of `vector` (heads of `head_length` elements) to
    /// `position`.
    fn apply(&self, vector: &mut [f32], head_length: usize, position: usize) {
        let pair_count = self.rotated_dimensions / 2;
        let rotations: Vec<(f32, f32)> = self
            .inverse_frequencies
            .iter()
            .map(|inverse_frequency| (position as f32 * inverse_frequency).sin_cos())
            .collect();
        for head in vector.chunks_exact_mut(head_length) {
            for (pair, &(sine, cosine)) in rotations.iter().enumerate() {
                let (first, second) = match self.style {
                    RopeStyle::Interleaved => (2 * pair, 2 * pair + 1),
                    RopeStyle::Halves => (pair, pair + pair_count),
                };
                let (x0, x1) = (head[first], head[second]);
                head[first] = x0 * cosine - x1 * sine;
                head[second] = x0 * sine + x1 * cosine;
            }
        }
    }
}

/// Rounding applied to each weight of a matrix-vector product.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum WeightRounding {
    /// Each weight is used as stored, converted exactly to f32.
    #[default]
    Exact,
    /// Each weight is rounded to f16, subnormal results flushed to zero, as
    /// the device holds it ([`f16_round`]). The product of each row is then
    /// accumulated in f64, so that the result differs from the device's only
    /// by the device's f32 accumulation.
    F16,
    /// Each weight of a product whose matrices share one quantised format
    /// ([`shared_quantised_format`]) is used as stored, and each weight of
    /// any other product is rounded as by [`WeightRounding::F16`], as the
    /// device holds them when it keeps quantised matrices
    /// ([`MatrixStorage::QuantisedWherePossible`](crate::device::MatrixStorage::QuantisedWherePossible)).
    /// The query, key and value matrices are products of their own in this
    /// sense; the gate and up matrices form one. Every product is
    /// accumulated in f64.
    F16ExceptQuantised,
}

/// Weights of one layer: a token mixer, then a feed-forward network.
pub struct Layer {
    /// Weight of the RMS normalisation of each residual stream before the
    /// token mixer.
    pub mixer_norm: Vec<f32>,
    /// Hyper-connection around the token mixer.
    pub mixer_streams: Option<StreamMixer>,
    pub mixer: TokenMixer,
    /// Weight of the RMS normalisation of each residual stream before the
    /// feed-forward network.
    pub feed_forward_norm: Vec<f32>,
    /// Hyper-connection around the feed-forward network.
    pub feed_forward_streams: Option<StreamMixer>,
    pub feed_forward: FeedForwardNetwork,
}

/// The part of a layer that transforms each token independently.
pub enum FeedForwardNetwork {
    Dense(GatedNetwork),
    Experts(MixtureOfExperts),
}

/// Weights of a gated feed-forward network, `down (silu(gate h) * up h)`.
#[derive(Clone, Copy, Debug)]
pub struct GatedNetwork {
    pub gate: Matrix,
    pub up: Matrix,
    pub down: Matrix,
}

/// Weights of a mixture of experts.
pub struct MixtureOfExperts {
    /// Projection to the logit of each routed expert.
    pub router: Matrix,
    pub experts: Vec<GatedNetwork>,
    /// Number of routed experts evaluated for each token.
    pub used_count: usize,
    /// The expert evaluated for every token.
    pub shared: GatedNetwork,
    /// Projection, of one row, to the gate of the shared expert, before the
    /// sigmoid.
    pub shared_gate: Matrix,
}

/// The part of a layer that combines the current token with earlier ones.
pub enum TokenMixer {
    Attention(Attention),
    DeltaNet(DeltaNet),
}

/// Weights of an attention layer.
pub struct Attention {
    /// The query projection. When `output_gated`, each head of the product
    /// is the query followed by the output gate, each of the key length.
    pub query: Matrix,
    pub key: Matrix,
    pub value: Matrix,
    pub query_bias: Option<Vec<f32>>,
    pub key_bias: Option<Vec<f32>>,
    pub value_bias: Option<Vec<f32>>,
    /// Weight of the RMS normalisation of each query head.
    pub query_norm: Option<Vec<f32>>,
    /// Weight of the RMS normalisation of each key head.
    pub key_norm: Option<Vec<f32>>,
    /// Whether the output is multiplied by the sigmoid of a gate.
    pub output_gated: bool,
    pub output: Matrix,
    /// The indexer that chooses the positions attended to; `None` when every
    /// earlier position is.
    pub indexer: Option<Indexer>,
}

/// Weights of a Gated DeltaNet layer.
pub struct DeltaNet {
    pub shape: DeltaNetShape,
    /// Projection to the queries, keys and values, in this order.
    pub query_key_value: Matrix,
    /// Projection to the output gate.
    pub output_gate: Matrix,
    /// Whether the activation of the output gate is the sigmoid; SiLU
    /// otherwise.
    pub sigmoid_gate: bool,
    /// Kernel of the depthwise convolution, the weights of each channel
    /// contiguous, that of the oldest token first.
    pub convolution: Vec<f32>,
    /// Projection to the decay input of each value head.
    pub alpha: Matrix,
    /// Bias of the decay input.
    pub alpha_bias: Vec<f32>,
    /// Decay rate of each value head; negative.
    pub decay_rate: Vec<f32>,
    /// Projection to the update rate of each value head, before the sigmoid.
    pub beta: Matrix,
    /// Weight of the RMS normalisation of each output head.
    pub output_norm: Vec<f32>,
    pub output: Matrix,
}

impl Layer {
    /// Locates the tensors of one layer, whose names `name` derives from
    /// their suffixes. Its token mixer is recurrent if `recurrent` gives the
    /// dimensions of one, and an attention otherwise.
    fn load(
        weights: &ModelWeights,
        config: &ModelConfig,
        recurrent: Option<&DeltaNetShape>,
        name: &mut impl FnMut(&str) -> String,
    ) -> Result<Self, ReferenceError> {
        let embedding_length = config.embedding_length as usize;
        let residual_length = config.stream_count() as usize * embedding_length;
        let (mixer_norm_suffix, feed_forward_norm_suffix) = if config.hyper_connections.is_some() {
            ("hc_attn_norm.weight", "hc_ffn_norm.weight")
        } else if config.is_hybrid() {
            ("attn_norm.weight", "post_attention_norm.weight")
        } else {
            ("attn_norm.weight", "ffn_norm.weight")
        };
        let mixer = match recurrent {
            Some(shape) => TokenMixer::DeltaNet(DeltaNet::load(weights, config, *shape, name)?),
            None => TokenMixer::Attention(Attention::load(weights, config, name)?),
        };
        let feed_forward = match &config.experts {
            Some(shape) => FeedForwardNetwork::Experts(MixtureOfExperts::load(
                weights,
                embedding_length,
                shape,
                name,
            )?),
            None => {
                let gate = weights.tensor_info(&name("ffn_gate.weight"))?;
                let feed_forward_length = gate.dimensions.get(1).copied().unwrap_or(0) as usize;
                FeedForwardNetwork::Dense(GatedNetwork::load(
                    weights,
                    embedding_length,
                    feed_forward_length,
                    ".weight",
                    name,
                )?)
            }
        };
        let mut streams = |prefix: &str| {
            config
                .hyper_connections
                .map(|shape| {
                    StreamMixer::load(weights, embedding_length, &shape, prefix, true, name)
                })
                .transpose()
        };
        let mixer_streams = streams("hc_attn")?;
        let feed_forward_streams = streams("hc_ffn")?;
        Ok(Self {
            mixer_norm: weights.vector(&name(mixer_norm_suffix), residual_length)?,
            mixer_streams,
            mixer,
            feed_forward_norm: weights.vector(&name(feed_forward_norm_suffix), residual_length)?,
            feed_forward_streams,
            feed_forward,
        })
    }
}

impl Attention {
    /// Locates the tensors of an attention layer, whose names `name` derives
    /// from their suffixes.
    fn load(
        weights: &ModelWeights,
        config: &ModelConfig,
        name: &mut impl FnMut(&str) -> String,
    ) -> Result<Self, ReferenceError> {
        let embedding_length = config.embedding_length as usize;
        let key_length = config.key_length as usize;
        let value_length = config.value_length as usize;
        let output_gated = config.is_hybrid();
        if output_gated && key_length != value_length {
            return Err(ReferenceError::Unsupported(format!(
                "an output gate with key length {key_length} and value length {value_length}"
            )));
        }
        let query_width =
            config.head_count as usize * key_length * if output_gated { 2 } else { 1 };
        let key_width = config.kv_head_count as usize * key_length;
        let value_width = config.kv_head_count as usize * value_length;
        // The norms are read only for the architecture that requires them;
        // in a file of another they are reported as unused.
        let mut head_norm = |suffix: &str| -> Result<Option<Vec<f32>>, ReferenceError> {
            if !output_gated {
                return Ok(None);
            }
            Ok(Some(weights.vector(&name(suffix), key_length)?))
        };
        let query_norm = head_norm("attn_q_norm.weight")?;
        let key_norm = head_norm("attn_k_norm.weight")?;
        Ok(Self {
            query: weights.matrix(&name("attn_q.weight"), embedding_length, query_width)?,
            key: weights.matrix(&name("attn_k.weight"), embedding_length, key_width)?,
            value: weights.matrix(&name("attn_v.weight"), embedding_length, value_width)?,
            query_bias: weights.optional_vector(&name("attn_q.bias"), query_width)?,
            key_bias: weights.optional_vector(&name("attn_k.bias"), key_width)?,
            value_bias: weights.optional_vector(&name("attn_v.bias"), value_width)?,
            query_norm,
            key_norm,
            output_gated,
            output: weights.matrix(
                &name("attn_output.weight"),
                config.head_count as usize * value_length,
                embedding_length,
            )?,
            indexer: config
                .indexer
                .map(|shape| Indexer::load(weights, embedding_length, shape, name))
                .transpose()?,
        })
    }
}

impl DeltaNet {
    /// Locates the tensors of a Gated DeltaNet layer, whose names `name`
    /// derives from their suffixes.
    fn load(
        weights: &ModelWeights,
        config: &ModelConfig,
        shape: DeltaNetShape,
        name: &mut impl FnMut(&str) -> String,
    ) -> Result<Self, ReferenceError> {
        let embedding_length = config.embedding_length as usize;
        let channels = shape.channels();
        let value_elements = shape.value_elements();
        let value_heads = shape.value_heads;
        let kernel = weights.matrix(
            &name("ssm_conv1d.weight"),
            shape.convolution_length,
            channels,
        )?;
        let (query_key_value, output_gate) = weights.joined_matrices(
            &name("attn_qkv_gate.weight"),
            [&name("attn_qkv.weight"), &name("attn_gate.weight")],
            embedding_length,
            [channels, value_elements],
        )?;
        let (beta, alpha) = weights.joined_matrices(
            &name("ssm_beta_alpha.weight"),
            [&name("ssm_beta.weight"), &name("ssm_alpha.weight")],
            embedding_length,
            [value_heads, value_heads],
        )?;
        Ok(Self {
            shape,
            query_key_value,
            output_gate,
            sigmoid_gate: config.architecture == QWEN4_ARCHITECTURE,
            convolution: kernel.dequantise(weights),
            alpha,
            alpha_bias: weights.vector(&name("ssm_dt.bias"), value_heads)?,
            decay_rate: weights.vector(&name("ssm_a"), value_heads)?,
            beta,
            output_norm: weights.vector(&name("ssm_norm.weight"), shape.head_length)?,
            output: weights.matrix(&name("ssm_out.weight"), value_elements, embedding_length)?,
        })
    }
}

impl GatedNetwork {
    /// Locates the matrices `ffn_gate`, `ffn_up` and `ffn_down`, each name
    /// being followed by `suffix`.
    fn load(
        weights: &ModelWeights,
        embedding_length: usize,
        feed_forward_length: usize,
        suffix: &str,
        name: &mut impl FnMut(&str) -> String,
    ) -> Result<Self, ReferenceError> {
        let mut matrix = |projection: &str, input_length: usize, output_length: usize| {
            weights.matrix(
                &name(&format!("{projection}{suffix}")),
                input_length,
                output_length,
            )
        };
        Ok(Self {
            gate: matrix("ffn_gate", embedding_length, feed_forward_length)?,
            up: matrix("ffn_up", embedding_length, feed_forward_length)?,
            down: matrix("ffn_down", feed_forward_length, embedding_length)?,
        })
    }
}

impl MixtureOfExperts {
    /// Locates the tensors of a mixture of experts, whose names `name`
    /// derives from their suffixes.
    fn load(
        weights: &ModelWeights,
        embedding_length: usize,
        shape: &ExpertShape,
        name: &mut impl FnMut(&str) -> String,
    ) -> Result<Self, ReferenceError> {
        let expert_count = shape.expert_count as usize;
        let feed_forward_length = shape.feed_forward_length as usize;
        let mut matrices = |suffix: &str, input_length: usize, output_length: usize| {
            weights.matrices(&name(suffix), input_length, output_length, expert_count)
        };
        let gates = matrices(
            "ffn_gate_exps.weight",
            embedding_length,
            feed_forward_length,
        )?;
        let ups = matrices("ffn_up_exps.weight", embedding_length, feed_forward_length)?;
        let downs = matrices(
            "ffn_down_exps.weight",
            feed_forward_length,
            embedding_length,
        )?;
        Ok(Self {
            router: weights.matrix(&name("ffn_gate_inp.weight"), embedding_length, expert_count)?,
            experts: gates
                .into_iter()
                .zip(ups)
                .zip(downs)
                .map(|((gate, up), down)| GatedNetwork { gate, up, down })
                .collect(),
            used_count: shape.used_count as usize,
            shared: GatedNetwork::load(
                weights,
                embedding_length,
                shape.shared_feed_forward_length as usize,
                "_shexp.weight",
                name,
            )?,
            shared_gate: weights
                .row_matrix(&name("ffn_gate_inp_shexp.weight"), embedding_length)?,
        })
    }
}

/// The difference between the smallest of the `used_count` largest `logits`
/// and the largest of the others; infinite when there are no others. Two
/// evaluations whose logits differ by less than half of it choose the same
/// experts.
pub fn routing_margin(logits: &[f32], used_count: usize) -> f32 {
    let mut descending = logits.to_vec();
    descending.sort_by(|left, right| right.total_cmp(left));
    match descending.get(used_count) {
        Some(largest_unused) if used_count > 0 => descending[used_count - 1] - largest_unused,
        _ => f32::INFINITY,
    }
}

/// The `used_count` experts of largest logit, in descending order, and their
/// weights: the softmax over the logits of all experts, divided by its sum
/// over the chosen ones. Of experts of equal logit the first is chosen.
///
/// `logits` is replaced by its softmax.
pub fn route_experts(logits: &mut [f32], used_count: usize) -> Vec<(usize, f32)> {
    softmax(logits);
    let probabilities = &*logits;
    let mut order: Vec<usize> = (0..probabilities.len()).collect();
    // The sort is stable, which keeps experts of equal probability in order.
    order.sort_by(|&left, &right| probabilities[right].total_cmp(&probabilities[left]));
    order.truncate(used_count);
    let sum = order
        .iter()
        .map(|&expert| probabilities[expert])
        .sum::<f32>()
        .max(SMALLEST_ROUTING_SUM);
    order
        .into_iter()
        .map(|expert| (expert, probabilities[expert] / sum))
        .collect()
}

/// Returns an error naming the tensors of `file` that are not in
/// `used_tensors`, if there are any.
fn reject_unused_tensors(
    file: &GgufFile,
    used_tensors: &HashSet<String>,
) -> Result<(), ReferenceError> {
    let unused: Vec<&str> = file
        .tensors
        .iter()
        .map(|tensor| tensor.name.as_str())
        .filter(|&name| !used_tensors.contains(name))
        .collect();
    if unused.is_empty() {
        return Ok(());
    }
    let listed = unused[..unused.len().min(LISTED_UNUSED_TENSORS)].join(", ");
    let further = match unused.len().saturating_sub(LISTED_UNUSED_TENSORS) {
        0 => String::new(),
        count => format!(" and {count} more"),
    };
    Err(ReferenceError::Unsupported(format!(
        "tensors that the forward pass does not use: {listed}{further}"
    )))
}

/// A model loaded for host evaluation.
pub struct ReferenceModel {
    weights: ModelWeights,
    config: ModelConfig,
    embedding: Matrix,
    output: Matrix,
    output_norm: Vec<f32>,
    output_streams: Option<StreamMixer>,
    ngram: Option<NgramEmbedding>,
    layers: Vec<Layer>,
    prediction: Option<PredictionLayer>,
    rope: Rope,
    rms_norm_epsilon: f32,
    embedding_length: usize,
    head_count: usize,
    kv_head_count: usize,
    key_length: usize,
    value_length: usize,
    weight_rounding: WeightRounding,
    cache_format: KvCacheFormat,
}

impl ReferenceModel {
    /// Locates the tensors of the model in `weights` and checks their shapes.
    ///
    /// A file that holds any tensor the forward pass does not use, such as
    /// the bias of an attention output or feed-forward matrix, is refused:
    /// evaluation without it would give wrong logits.
    pub fn load(weights: ModelWeights) -> Result<Self, ReferenceError> {
        let config = ModelConfig::from_gguf(weights.gguf())?;
        let rope_style = match config.architecture.as_str() {
            "llama" => RopeStyle::Interleaved,
            // The three sections of the rotary embedding of Qwen3.5 differ
            // only for images: the positions of a text token are equal.
            "qwen2" => RopeStyle::Halves,
            _ if config.is_hybrid() => RopeStyle::Halves,
            other => {
                return Err(ReferenceError::Unsupported(format!("architecture {other}")));
            }
        };
        let rms_norm_epsilon = config.rms_norm_epsilon.ok_or_else(|| {
            ReferenceError::Config(ModelConfigError::MissingKey(format!(
                "{}.attention.layer_norm_rms_epsilon",
                config.architecture
            )))
        })?;
        let embedding_length = config.embedding_length as usize;
        let head_count = config.head_count as usize;
        let kv_head_count = config.kv_head_count as usize;
        let key_length = config.key_length as usize;
        let value_length = config.value_length as usize;

        let vocabulary_size = weights
            .tensor_info(TOKEN_EMBEDDING_TENSOR)?
            .dimensions
            .get(1)
            .copied()
            .unwrap_or(0) as usize;
        let embedding =
            weights.matrix(TOKEN_EMBEDDING_TENSOR, embedding_length, vocabulary_size)?;
        let output = if weights.gguf().tensor(OUTPUT_TENSOR).is_some() {
            weights.matrix(OUTPUT_TENSOR, embedding_length, vocabulary_size)?
        } else {
            embedding
        };
        let residual_length = config.stream_count() as usize * embedding_length;

        let mut used_tensors: HashSet<String> =
            [TOKEN_EMBEDDING_TENSOR, OUTPUT_TENSOR, ROPE_FACTORS_TENSOR]
                .map(str::to_owned)
                .into();
        if config.ngram.is_some() {
            used_tensors.insert(NGRAM_TABLE_TENSOR.to_owned());
        }
        let mut output_name = |suffix: &str| {
            used_tensors.insert(suffix.to_owned());
            suffix.to_owned()
        };
        let output_norm_name = if config.hyper_connections.is_some() {
            "output_hc_norm.weight"
        } else {
            OUTPUT_NORM_TENSOR
        };
        let output_norm = weights.vector(&output_name(output_norm_name), residual_length)?;
        let output_streams = config
            .hyper_connections
            .map(|shape| {
                StreamMixer::load(
                    &weights,
                    embedding_length,
                    &shape,
                    OUTPUT_MIXER_PREFIX,
                    false,
                    &mut output_name,
                )
            })
            .transpose()?;
        let mut ngram = None;
        let mut layers = Vec::with_capacity(config.layer_count as usize);
        for index in 0..config.layer_count {
            let mut name = |suffix: &str| {
                let name = format!("blk.{index}.{suffix}");
                used_tensors.insert(name.clone());
                name
            };
            if let Some(shape) = config.ngram.as_ref().filter(|shape| shape.layer == index) {
                ngram = Some(NgramEmbedding::load(&weights, &config, shape, &mut name)?);
            }
            layers.push(Layer::load(
                &weights,
                &config,
                config.recurrent_layer(index),
                &mut name,
            )?);
        }
        let prediction = match config.prediction_layer_count {
            0 => None,
            1 => Some(PredictionLayer::load(&weights, &config, &mut |suffix| {
                let name = format!("blk.{}.{suffix}", config.layer_count);
                used_tensors.insert(name.clone());
                name
            })?),
            count => {
                return Err(ReferenceError::Unsupported(format!(
                    "{count} prediction layers"
                )));
            }
        };

        reject_unused_tensors(weights.gguf(), &used_tensors)?;

        let rope = Self::derive_rope(&weights, &config, rope_style, true)?;
        Ok(Self {
            weights,
            config,
            embedding,
            output,
            output_norm,
            output_streams,
            ngram,
            layers,
            prediction,
            rope,
            rms_norm_epsilon,
            embedding_length,
            head_count,
            kv_head_count,
            key_length,
            value_length,
            weight_rounding: WeightRounding::Exact,
            cache_format: KvCacheFormat::F32,
        })
    }

    /// The model with the weights of every matrix-vector product rounded as
    /// `rounding` specifies. The embedding lookup, biases and norm weights
    /// are not affected.
    pub fn with_weight_rounding(mut self, rounding: WeightRounding) -> Self {
        self.weight_rounding = rounding;
        self
    }

    /// Rounding applied to the weights of matrix-vector products.
    pub fn weight_rounding(&self) -> WeightRounding {
        self.weight_rounding
    }

    /// The model with its key/value cache held in `format`: each key, after
    /// the rotary embedding, and each value is appended as
    /// [`KvCacheFormat::round`] gives it. The device model takes the same
    /// format ([`DeviceModel::upload`](crate::device::DeviceModel::upload)),
    /// so that the two hold identical caches.
    pub fn with_cache_format(mut self, format: KvCacheFormat) -> Self {
        self.cache_format = format;
        self
    }

    /// Element format of the key/value cache.
    pub fn cache_format(&self) -> KvCacheFormat {
        self.cache_format
    }

    /// Sets the greatest number of complete blocks that the indexer of sparse
    /// attention chooses for a token, in place of that of the model file, so
    /// that the choice takes effect within a short sequence. A model without
    /// an indexer is unchanged.
    ///
    /// # Panics
    ///
    /// Panics if `block_count` is zero.
    pub fn with_attended_blocks(mut self, block_count: u64) -> Self {
        assert!(block_count > 0, "a token attends to at least one block");
        if let Some(indexer) = &mut self.config.indexer {
            indexer.block_count = block_count;
        }
        for layer in &mut self.layers {
            if let TokenMixer::Attention(Attention {
                indexer: Some(indexer),
                ..
            }) = &mut layer.mixer
            {
                indexer.shape.block_count = block_count;
            }
        }
        self
    }

    /// The model with the rotary embedding derived without the frequency
    /// factors of `rope_freqs.weight` (every factor 1), or with them again.
    /// A diagnostic: it shows whether a comparison with another
    /// implementation is sensitive to the factors. Models without the tensor
    /// are unaffected.
    pub fn with_rope_frequency_factors(mut self, apply: bool) -> Result<Self, ReferenceError> {
        self.rope = Self::derive_rope(&self.weights, &self.config, self.rope.style, apply)?;
        Ok(self)
    }

    /// Derives the rotary position embedding from the metadata and, when
    /// `apply_factors` is set, the optional `rope_freqs.weight` tensor
    /// (frequency factors, Llama 3).
    fn derive_rope(
        weights: &ModelWeights,
        config: &ModelConfig,
        style: RopeStyle,
        apply_factors: bool,
    ) -> Result<Rope, ReferenceError> {
        let key_length = config.key_length as usize;
        let rotated_dimensions = config
            .rope_dimension_count
            .map_or(key_length, |count| count as usize);
        if rotated_dimensions > key_length || !rotated_dimensions.is_multiple_of(2) {
            return Err(ReferenceError::Unsupported(format!(
                "rotary embedding over {rotated_dimensions} of {key_length} dimensions"
            )));
        }
        let scaling_key = format!("{}.rope.scaling.type", config.architecture);
        let optional_str = |key: &str| {
            weights
                .gguf()
                .optional_str(key)
                .map_err(ModelConfigError::from)
        };
        let frequency_scale = match optional_str(&scaling_key)? {
            None | Some("none") => 1.0,
            Some("linear") => {
                let factor_key = format!("{}.rope.scaling.factor", config.architecture);
                let factor = weights
                    .gguf()
                    .optional_f32(&factor_key)
                    .map_err(ModelConfigError::from)?
                    .filter(|&factor| factor > 0.0)
                    .unwrap_or(1.0);
                1.0 / factor
            }
            Some(other) => {
                return Err(ReferenceError::Unsupported(format!(
                    "rotary embedding scaling {other:?}"
                )));
            }
        };
        let pair_count = rotated_dimensions / 2;
        let factors = if apply_factors {
            weights.optional_vector(ROPE_FACTORS_TENSOR, pair_count)?
        } else {
            None
        };
        let base = config
            .rope_frequency_base
            .unwrap_or(DEFAULT_ROPE_FREQUENCY_BASE);
        // As in llama.cpp, theta_i = position * base^(-2i/n) * scale / factor_i.
        let theta_scale = base.powf(-2.0 / rotated_dimensions as f32);
        let inverse_frequencies = (0..pair_count)
            .map(|pair| {
                let factor = factors.as_ref().map_or(1.0, |factors| factors[pair]);
                theta_scale.powi(pair as i32) * frequency_scale / factor
            })
            .collect();
        Ok(Rope {
            style,
            rotated_dimensions,
            inverse_frequencies,
        })
    }

    /// Hyperparameters.
    pub fn config(&self) -> &ModelConfig {
        &self.config
    }

    /// The underlying weights.
    pub fn weights(&self) -> &ModelWeights {
        &self.weights
    }

    /// Number of logits, the rows of the output projection.
    pub fn vocabulary_size(&self) -> usize {
        self.output.output_length
    }

    /// Weights of the layers, in order.
    pub fn layers(&self) -> &[Layer] {
        &self.layers
    }

    /// The layers, for tests that alter them.
    #[cfg(test)]
    pub(crate) fn layers_mut(&mut self) -> &mut [Layer] {
        &mut self.layers
    }

    /// Output projection: the token embedding when the embeddings are tied.
    pub fn output(&self) -> &Matrix {
        &self.output
    }

    /// Weight of the final RMS normalisation of each residual stream.
    pub fn output_norm(&self) -> &[f32] {
        &self.output_norm
    }

    /// Weights that mix the residual streams into the input of the output
    /// projection.
    pub fn output_streams(&self) -> Option<&StreamMixer> {
        self.output_streams.as_ref()
    }

    /// N-gram embedding.
    pub fn ngram(&self) -> Option<&NgramEmbedding> {
        self.ngram.as_ref()
    }

    /// Rotary position embedding.
    pub fn rope(&self) -> &Rope {
        &self.rope
    }

    /// Epsilon of every RMS normalisation.
    pub fn rms_norm_epsilon(&self) -> f32 {
        self.rms_norm_epsilon
    }

    /// Writes the f32 embedding of `token`, `embedding_length` elements, to
    /// `output`.
    pub fn embed(&self, token: u32, output: &mut [f32]) -> Result<(), ReferenceError> {
        if token as usize >= self.embedding.output_length {
            return Err(ReferenceError::TokenOutOfRange {
                token,
                vocabulary_size: self.embedding.output_length,
            });
        }
        self.embedding
            .dequantise_row(&self.weights, token as usize, output);
        Ok(())
    }

    /// The layer that predicts the token after the next, if the model has one.
    pub fn prediction(&self) -> Option<&PredictionLayer> {
        self.prediction.as_ref()
    }

    /// Opens a session of the prediction layer of at most `capacity`
    /// positions, or returns `None` if the model has no such layer.
    pub fn prediction_session(&self, capacity: usize) -> Option<PredictionSession<'_>> {
        self.prediction
            .as_ref()
            .map(|prediction| PredictionSession::new(self, prediction, capacity))
    }

    /// Opens a session of at most `capacity` positions.
    pub fn session(&self, capacity: usize) -> ReferenceSession<'_> {
        ReferenceSession::new(self, capacity)
    }

    /// Computes `output = matrix * input`, rows in parallel, with the weights
    /// rounded as [`Self::weight_rounding`] specifies for the device product
    /// `product`, the concatenation of matrices of which `matrix` is one.
    fn multiply(&self, matrix: &Matrix, product: &[&Matrix], input: &[f32], output: &mut [f32]) {
        debug_assert_eq!(input.len(), matrix.input_length);
        debug_assert_eq!(output.len(), matrix.output_length);
        // None: the stored weights, accumulated in f32; Some(round): the
        // weights, rounded to f16 if `round`, accumulated in f64.
        let rounded_to_f16 = match self.weight_rounding {
            WeightRounding::Exact => None,
            WeightRounding::F16 => Some(true),
            WeightRounding::F16ExceptQuantised => Some(shared_quantised_format(product).is_none()),
        };
        output
            .par_chunks_mut(ROWS_PER_TASK)
            .enumerate()
            .for_each(|(chunk, values)| {
                let mut row_weights = match rounded_to_f16 {
                    None => Vec::new(),
                    Some(_) => vec![0.0; matrix.input_length],
                };
                for (offset, value) in values.iter_mut().enumerate() {
                    let row = chunk * ROWS_PER_TASK + offset;
                    *value = match rounded_to_f16 {
                        None => matrix.dot_row(&self.weights, row, input),
                        Some(round) => {
                            matrix.dequantise_row(&self.weights, row, &mut row_weights);
                            row_weights
                                .iter()
                                .zip(input)
                                .map(|(&weight, &x)| {
                                    let weight = if round { f16_round(weight) } else { weight };
                                    f64::from(weight) * f64::from(x)
                                })
                                .sum::<f64>() as f32
                        }
                    };
                }
            });
    }
}

/// Root-mean-square normalisation: `output = input / rms(input) * weight`.
///
/// The mean square is accumulated in f64, as in GGML.
pub fn rms_norm(input: &[f32], weight: &[f32], epsilon: f32, output: &mut [f32]) {
    let mean_square = input
        .iter()
        .map(|&x| f64::from(x) * f64::from(x))
        .sum::<f64>()
        / input.len() as f64;
    let scale = (1.0 / (mean_square + f64::from(epsilon)).sqrt()) as f32;
    for ((out, &x), &w) in output.iter_mut().zip(input).zip(weight) {
        *out = x * scale * w;
    }
}

/// Sigmoid linear unit, `x / (1 + e^-x)`.
pub fn silu(x: f32) -> f32 {
    x / (1.0 + (-x).exp())
}

/// Logistic function, `1 / (1 + e^-x)`.
pub fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

/// Applies [`rms_norm`] to each head of `vector`, a head having the length of
/// `weight`.
fn rms_norm_heads(vector: &mut [f32], weight: &[f32], epsilon: f32) {
    let mut normalised = vec![0.0; weight.len()];
    for head in vector.chunks_exact_mut(weight.len()) {
        rms_norm(head, weight, epsilon, &mut normalised);
        head.copy_from_slice(&normalised);
    }
}

/// Replaces `values` by their softmax.
pub fn softmax(values: &mut [f32]) {
    let maximum = values.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let mut sum = 0.0_f64;
    for value in values.iter_mut() {
        *value = (*value - maximum).exp();
        sum += f64::from(*value);
    }
    let inverse = (1.0 / sum) as f32;
    for value in values.iter_mut() {
        *value *= inverse;
    }
}

fn add_in_place(target: &mut [f32], addend: &[f32]) {
    for (target, addend) in target.iter_mut().zip(addend) {
        *target += addend;
    }
}

/// What a layer retains of the earlier tokens of a sequence.
#[derive(Clone)]
enum LayerState {
    /// Keys and values of every position, position-major: `kv_head_count`
    /// heads for each position.
    Cache {
        keys: Vec<f32>,
        values: Vec<f32>,
        /// State of the indexer, unused by an attention without one.
        indexer: IndexerState,
    },
    /// The recurrent state of a Gated DeltaNet, of fixed size.
    Recurrent {
        history: ConvolutionHistory,
        state: DeltaNetState,
    },
}

impl LayerState {
    /// The state before the first token of a sequence of at most `capacity`
    /// tokens.
    fn new(model: &ReferenceModel, layer: &Layer, capacity: usize) -> Self {
        match &layer.mixer {
            TokenMixer::Attention(_) => Self::Cache {
                keys: Vec::with_capacity(capacity * model.kv_head_count * model.key_length),
                values: Vec::with_capacity(capacity * model.kv_head_count * model.value_length),
                indexer: IndexerState::default(),
            },
            TokenMixer::DeltaNet(delta_net) => Self::Recurrent {
                history: ConvolutionHistory::new(&delta_net.shape),
                state: DeltaNetState::new(delta_net.shape),
            },
        }
    }
}

/// A copy of what later tokens alter in a [`LayerState`].
enum SavedLayerState {
    /// Numbers of elements of the cache, to which later tokens only append.
    Cache {
        key_elements: usize,
        value_elements: usize,
        indexer: qwen4::SavedIndexerState,
    },
    Recurrent {
        history: ConvolutionHistory,
        state: DeltaNetState,
    },
}

impl LayerState {
    fn save(&self) -> SavedLayerState {
        match self {
            Self::Cache {
                keys,
                values,
                indexer,
            } => SavedLayerState::Cache {
                key_elements: keys.len(),
                value_elements: values.len(),
                indexer: indexer.save(),
            },
            Self::Recurrent { history, state } => SavedLayerState::Recurrent {
                history: history.clone(),
                state: state.clone(),
            },
        }
    }

    /// Returns to the state from which `saved` was made, of the same layer
    /// and sequence.
    fn restore(&mut self, saved: &SavedLayerState) {
        match (self, saved) {
            (
                Self::Cache {
                    keys,
                    values,
                    indexer,
                },
                SavedLayerState::Cache {
                    key_elements,
                    value_elements,
                    indexer: saved_indexer,
                },
            ) => {
                keys.truncate(*key_elements);
                values.truncate(*value_elements);
                indexer.restore(saved_indexer);
            }
            (
                Self::Recurrent { history, state },
                SavedLayerState::Recurrent {
                    history: saved_history,
                    state: saved_state,
                },
            ) => {
                history.clone_from(saved_history);
                state.clone_from(saved_state);
            }
            _ => unreachable!("a saved state belongs to the same layer"),
        }
    }
}

/// A copy of the state of a session, made by [`ReferenceSession::save`].
struct SavedSession {
    position: usize,
    layer_states: Vec<SavedLayerState>,
    preceding_tokens: Vec<u32>,
    ngram_history: Option<ConvolutionHistory>,
    smallest_routing_margin: f32,
    smallest_selection_margin: f32,
}

/// State and working buffers of a sequence, and those of the others that
/// [`select_sequence`](ReferenceSession::select_sequence) has left.
pub struct ReferenceSession<'model> {
    model: &'model ReferenceModel,
    capacity: usize,
    position: usize,
    layer_states: Vec<LayerState>,
    /// The most recent tokens, the latest last, as far as the n-gram embedding
    /// of the next one depends on them.
    preceding_tokens: Vec<u32>,
    /// Inputs of the convolution of the n-gram embedding.
    ngram_history: Option<ConvolutionHistory>,
    /// The residual streams in sequence.
    residual: Vec<f32>,
    normalised: Vec<f32>,
    projected: Vec<f32>,
    logits: Vec<f32>,
    smallest_routing_margin: f32,
    smallest_selection_margin: f32,
    saved: Option<SavedSession>,
    /// The index of the present sequence.
    selected: usize,
    /// The other sequences by index; `None` for one that has not begun.
    detached: Vec<Option<Box<ReferenceSession<'model>>>>,
}

impl<'model> ReferenceSession<'model> {
    fn new(model: &'model ReferenceModel, capacity: usize) -> Self {
        Self {
            model,
            capacity,
            position: 0,
            layer_states: model
                .layers
                .iter()
                .map(|layer| LayerState::new(model, layer, capacity))
                .collect(),
            preceding_tokens: Vec::new(),
            ngram_history: model.ngram.as_ref().map(NgramEmbedding::history),
            residual: vec![0.0; model.output_norm.len()],
            normalised: vec![0.0; model.embedding_length],
            projected: vec![0.0; model.embedding_length],
            logits: vec![0.0; model.vocabulary_size()],
            smallest_routing_margin: f32::INFINITY,
            smallest_selection_margin: f32::INFINITY,
            saved: None,
            selected: 0,
            detached: Vec::new(),
        }
    }

    /// Starts a new sequence, as a new session of the same capacity. A saved
    /// state is discarded.
    pub fn reset(&mut self) {
        *self = Self {
            selected: self.selected,
            detached: std::mem::take(&mut self.detached),
            ..Self::new(self.model, self.capacity)
        };
    }

    /// Passes to the sequence `index`, from zero, the first being that of a new
    /// session. The present one is retained with its saved state; one that has
    /// not been selected before is at position zero.
    pub fn select_sequence(&mut self, index: usize) {
        if index == self.selected {
            return;
        }
        let mut detached = std::mem::take(&mut self.detached);
        if detached.len() <= index.max(self.selected) {
            detached.resize_with(index.max(self.selected) + 1, || None);
        }
        let selected = detached[index]
            .take()
            .map_or_else(|| Self::new(self.model, self.capacity), |session| *session);
        let present = std::mem::replace(self, selected);
        let present_index = present.selected;
        detached[present_index] = Some(Box::new(present));
        self.selected = index;
        self.detached = detached;
    }

    /// Discards the tokens and the saved state of the sequence `index`, which
    /// is then at position zero.
    pub fn discard_sequence(&mut self, index: usize) {
        if index == self.selected {
            self.reset();
        } else if let Some(detached) = self.detached.get_mut(index) {
            *detached = None;
        }
    }

    /// Makes the sequence `index` a copy of the present one, without a saved
    /// state.
    ///
    /// # Panics
    ///
    /// If `index` is the present sequence.
    pub fn copy_sequence_to(&mut self, index: usize) {
        assert_ne!(index, self.selected, "a copy is another sequence");
        let copy = self.copy(index);
        if self.detached.len() <= index {
            self.detached.resize_with(index + 1, || None);
        }
        self.detached[index] = Some(Box::new(copy));
    }

    /// Makes the present sequence a copy of the sequence `index`, without a
    /// saved state.
    ///
    /// # Panics
    ///
    /// If `index` is the present sequence.
    pub fn copy_sequence_from(&mut self, index: usize) {
        assert_ne!(index, self.selected, "a copy is another sequence");
        let copy = match self.detached.get(index) {
            Some(Some(source)) => source.copy(self.selected),
            _ => Self {
                selected: self.selected,
                ..Self::new(self.model, self.capacity)
            },
        };
        *self = Self {
            detached: std::mem::take(&mut self.detached),
            ..copy
        };
    }

    /// The present sequence without a saved state, as the sequence `index` of a
    /// session without others.
    fn copy(&self, index: usize) -> Self {
        Self {
            position: self.position,
            layer_states: self.layer_states.clone(),
            preceding_tokens: self.preceding_tokens.clone(),
            ngram_history: self.ngram_history.clone(),
            smallest_routing_margin: self.smallest_routing_margin,
            smallest_selection_margin: self.smallest_selection_margin,
            selected: index,
            ..Self::new(self.model, self.capacity)
        }
    }

    /// Saves the state at the present position, in place of any saved
    /// before, for [`restore`](Self::restore).
    pub fn save(&mut self) {
        self.saved = Some(SavedSession {
            position: self.position,
            layer_states: self.layer_states.iter().map(LayerState::save).collect(),
            preceding_tokens: self.preceding_tokens.clone(),
            ngram_history: self.ngram_history.clone(),
            smallest_routing_margin: self.smallest_routing_margin,
            smallest_selection_margin: self.smallest_selection_margin,
        });
    }

    /// The position of the saved state, if any.
    pub fn saved_position(&self) -> Option<usize> {
        self.saved.as_ref().map(|saved| saved.position)
    }

    /// Returns to the saved state, which remains saved, and to its position.
    ///
    /// # Panics
    ///
    /// If no state is saved.
    pub fn restore(&mut self) {
        let saved = self.saved.as_ref().expect("a state is saved");
        for (state, saved) in self.layer_states.iter_mut().zip(&saved.layer_states) {
            state.restore(saved);
        }
        self.position = saved.position;
        self.preceding_tokens.clone_from(&saved.preceding_tokens);
        self.ngram_history.clone_from(&saved.ngram_history);
        self.smallest_routing_margin = saved.smallest_routing_margin;
        self.smallest_selection_margin = saved.smallest_selection_margin;
    }

    /// The residual of the last token evaluated, after the last layer and
    /// before the output normalisation: the streams in sequence. It is what
    /// the prediction layer reads. Zero before the first token, unspecified
    /// after [`restore`](Self::restore) until a token is evaluated.
    pub fn residual(&self) -> &[f32] {
        &self.residual
    }

    /// Number of positions evaluated so far.
    pub fn position(&self) -> usize {
        self.position
    }

    /// Greatest number of positions of the sequence.
    pub fn capacity(&self) -> usize {
        self.capacity
    }

    /// The smallest [`routing_margin`] of the mixtures of experts over the
    /// positions evaluated so far; infinite for a model without mixtures.
    /// Another implementation whose router logits differ by a comparable
    /// amount may choose other experts, after which the two depart from each
    /// other by more than rounding.
    pub fn smallest_routing_margin(&self) -> f32 {
        self.smallest_routing_margin
    }

    /// The smallest difference, over the layers and the positions evaluated so
    /// far, between the score of a block that the indexer of sparse attention
    /// chose and that of one it did not; infinite when every block was chosen
    /// or the model has no indexer. It bounds the agreement of another
    /// implementation as [`smallest_routing_margin`] does.
    ///
    /// [`smallest_routing_margin`]: Self::smallest_routing_margin
    pub fn smallest_selection_margin(&self) -> f32 {
        self.smallest_selection_margin
    }

    /// Evaluates `token` at the next position, extending the state, without
    /// computing logits (as for all but the last token of a prompt).
    pub fn evaluate(&mut self, token: u32) -> Result<(), ReferenceError> {
        self.advance(token)
    }

    /// Evaluates `token` at the next position and returns the logits that
    /// predict the following token.
    pub fn evaluate_with_logits(&mut self, token: u32) -> Result<&[f32], ReferenceError> {
        self.advance(token)?;
        let model = self.model;
        model.read_residual(
            &self.residual,
            &model.output_norm,
            model.output_streams.as_ref(),
            &mut self.normalised,
        );
        model.multiply(
            &model.output,
            &[&model.output],
            &self.normalised,
            &mut self.logits,
        );
        Ok(&self.logits)
    }

    fn advance(&mut self, token: u32) -> Result<(), ReferenceError> {
        let model = self.model;
        if self.position >= self.capacity {
            return Err(ReferenceError::ContextFull(self.capacity));
        }
        // Every residual stream begins as the embedding of the token.
        for stream in self.residual.chunks_exact_mut(model.embedding_length) {
            model.embed(token, stream)?;
        }

        for (index, (layer, state)) in model.layers.iter().zip(&mut self.layer_states).enumerate() {
            if let (Some(ngram), Some(history)) = (&model.ngram, &mut self.ngram_history)
                && ngram.shape.layer == index as u64
            {
                model.inject_ngrams(
                    ngram,
                    history,
                    &self.preceding_tokens,
                    token,
                    &mut self.residual,
                );
            }
            let margins = model.apply_layer(
                layer,
                state,
                self.position,
                &mut self.residual,
                (&mut self.normalised, &mut self.projected),
            );
            self.smallest_routing_margin = self.smallest_routing_margin.min(margins.routing);
            self.smallest_selection_margin = self.smallest_selection_margin.min(margins.selection);
        }
        if let Some(ngram) = &model.ngram {
            ngram
                .shape
                .extend_context(&mut self.preceding_tokens, token);
        }
        self.position += 1;
        Ok(())
    }
}

/// The token mixers.
/// The [`routing_margin`]s of the choices that one layer made for one token,
/// infinite where it made none.
struct LayerMargins {
    /// Of the experts.
    routing: f32,
    /// Of the blocks of sparse attention.
    selection: f32,
}

impl ReferenceModel {
    /// Applies `layer`, whose state is `state`, to `residual`, the residual of
    /// the token at `position`. The two buffers, each of the embedding length,
    /// are overwritten.
    fn apply_layer(
        &self,
        layer: &Layer,
        state: &mut LayerState,
        position: usize,
        residual: &mut [f32],
        (normalised, projected): (&mut [f32], &mut [f32]),
    ) -> LayerMargins {
        let mut margins = LayerMargins {
            routing: f32::INFINITY,
            selection: f32::INFINITY,
        };
        let stream_weights = self.read_residual(
            residual,
            &layer.mixer_norm,
            layer.mixer_streams.as_ref(),
            normalised,
        );
        match (&layer.mixer, state) {
            (
                TokenMixer::Attention(attention),
                LayerState::Cache {
                    keys,
                    values,
                    indexer,
                },
            ) => {
                let positions = match &attention.indexer {
                    None => (0..position + 1).collect(),
                    Some(weights) => {
                        let (positions, margin) =
                            self.choose_positions(weights, indexer, position, normalised);
                        margins.selection = margin;
                        positions
                    }
                };
                self.attend(
                    attention,
                    position,
                    &positions,
                    (keys, values),
                    normalised,
                    projected,
                );
            }
            (TokenMixer::DeltaNet(delta_net), LayerState::Recurrent { history, state }) => {
                self.recur(delta_net, history, state, normalised, projected);
            }
            _ => unreachable!("the state of each layer is created for its token mixer"),
        }
        self.update_residual(residual, projected, &stream_weights);

        let stream_weights = self.read_residual(
            residual,
            &layer.feed_forward_norm,
            layer.feed_forward_streams.as_ref(),
            normalised,
        );
        match &layer.feed_forward {
            FeedForwardNetwork::Dense(network) => {
                self.transform(network, normalised, projected);
            }
            FeedForwardNetwork::Experts(mixture) => {
                margins.routing = self.mix_experts(mixture, normalised, projected);
            }
        }
        self.update_residual(residual, projected, &stream_weights);
        margins
    }

    /// The product of `matrix`, a device product of its own, with `input`.
    fn project(&self, matrix: &Matrix, input: &[f32]) -> Vec<f32> {
        let mut output = vec![0.0; matrix.output_length];
        self.multiply(matrix, &[matrix], input, &mut output);
        output
    }

    /// Gated feed-forward network, whose gate and up matrices form one device
    /// product.
    fn transform(&self, network: &GatedNetwork, input: &[f32], output: &mut [f32]) {
        let gate_up = [&network.gate, &network.up];
        let mut hidden = vec![0.0; network.gate.output_length];
        let mut up = vec![0.0; network.up.output_length];
        self.multiply(&network.gate, &gate_up, input, &mut hidden);
        self.multiply(&network.up, &gate_up, input, &mut up);
        for (hidden, up) in hidden.iter_mut().zip(&up) {
            *hidden = silu(*hidden) * up;
        }
        self.multiply(&network.down, &[&network.down], &hidden, output);
    }

    /// Mixture of experts: the outputs of the routed experts chosen for the
    /// token, combined with their routing weights, and that of the shared
    /// expert, scaled by its gate. The other experts are not read.
    ///
    /// Returns the [`routing_margin`] of the choice.
    fn mix_experts(&self, mixture: &MixtureOfExperts, input: &[f32], output: &mut [f32]) -> f32 {
        // The device computes the router and the gate of the shared expert as
        // one product.
        let selection = [&mixture.router, &mixture.shared_gate];
        let mut logits = vec![0.0; mixture.router.output_length];
        let mut shared_logit = [0.0];
        self.multiply(&mixture.router, &selection, input, &mut logits);
        self.multiply(&mixture.shared_gate, &selection, input, &mut shared_logit);
        let shared_gate = sigmoid(shared_logit[0]);
        let margin = routing_margin(&logits, mixture.used_count);
        let mut contribution = vec![0.0; output.len()];
        output.fill(0.0);
        let routed = route_experts(&mut logits, mixture.used_count)
            .into_iter()
            .map(|(expert, weight)| (&mixture.experts[expert], weight));
        for (network, weight) in routed.chain([(&mixture.shared, shared_gate)]) {
            self.transform(network, input, &mut contribution);
            for (out, x) in output.iter_mut().zip(&contribution) {
                *out += weight * x;
            }
        }
        margin
    }

    /// Grouped-query attention of the token at `position`, whose normalised
    /// residual is `input`, to `attended_positions` of the cached keys and
    /// values, to which those of the token are first appended.
    fn attend(
        &self,
        attention: &Attention,
        position: usize,
        attended_positions: &[usize],
        (keys, values): (&mut Vec<f32>, &mut Vec<f32>),
        input: &[f32],
        output: &mut [f32],
    ) {
        let key_length = self.key_length;
        // The device keeps each of the three matrices in its own format.
        let [mut query, mut key, value] = [
            (&attention.query, &attention.query_bias),
            (&attention.key, &attention.key_bias),
            (&attention.value, &attention.value_bias),
        ]
        .map(|(matrix, bias)| {
            let mut vector = self.project(matrix, input);
            if let Some(bias) = bias {
                add_in_place(&mut vector, bias);
            }
            vector
        });
        let mut gate = Vec::new();
        if attention.output_gated {
            let mut query_heads = Vec::with_capacity(query.len() / 2);
            for head in query.chunks_exact(2 * key_length) {
                query_heads.extend_from_slice(&head[..key_length]);
                gate.extend_from_slice(&head[key_length..]);
            }
            query = query_heads;
        }
        for (vector, norm) in [
            (&mut query, &attention.query_norm),
            (&mut key, &attention.key_norm),
        ] {
            if let Some(norm) = norm {
                rms_norm_heads(vector, norm, self.rms_norm_epsilon);
            }
            self.rope.apply(vector, key_length, position);
        }
        let format = self.cache_format;
        keys.extend(key.iter().map(|&key| format.round(key)));
        values.extend(value.iter().map(|&value| format.round(value)));

        let mut attended = self.attention_heads(&query, keys, values, attended_positions);
        for (attended, gate) in attended.iter_mut().zip(&gate) {
            *attended *= sigmoid(*gate);
        }
        self.multiply(&attention.output, &[&attention.output], &attended, output);
    }

    /// The values averaged, for each query head, by the softmax of the scaled
    /// inner products of the query with the keys of `positions`.
    fn attention_heads(
        &self,
        query: &[f32],
        keys: &[f32],
        values: &[f32],
        positions: &[usize],
    ) -> Vec<f32> {
        let key_length = self.key_length;
        let value_length = self.value_length;
        let kv_head_count = self.kv_head_count;
        let group_size = self.head_count / kv_head_count;
        let scale = 1.0 / (key_length as f32).sqrt();
        let mut attended = vec![0.0; self.head_count * value_length];
        attended
            .par_chunks_mut(value_length)
            .enumerate()
            .for_each(|(head, output)| {
                let kv_head = head / group_size;
                let query = &query[head * key_length..(head + 1) * key_length];
                let mut scores: Vec<f32> = positions
                    .iter()
                    .map(|position| {
                        let start = (position * kv_head_count + kv_head) * key_length;
                        let key = &keys[start..start + key_length];
                        query.iter().zip(key).map(|(q, k)| q * k).sum::<f32>() * scale
                    })
                    .collect();
                softmax(&mut scores);
                for (position, weight) in positions.iter().zip(&scores) {
                    let start = (position * kv_head_count + kv_head) * value_length;
                    for (out, value) in output.iter_mut().zip(&values[start..start + value_length])
                    {
                        *out += weight * value;
                    }
                }
            });
        attended
    }

    /// Gated DeltaNet: advances `history` and `state` by the token whose
    /// normalised residual is `input`.
    fn recur(
        &self,
        delta_net: &DeltaNet,
        history: &mut ConvolutionHistory,
        state: &mut DeltaNetState,
        input: &[f32],
        output: &mut [f32],
    ) {
        let shape = &delta_net.shape;
        let epsilon = self.rms_norm_epsilon;
        let mut query_key_value = self.project(&delta_net.query_key_value, input);
        history.convolve(&delta_net.convolution, &mut query_key_value);
        for x in &mut query_key_value {
            *x = silu(*x);
        }
        let (query_key, value) = query_key_value.split_at_mut(2 * shape.key_elements());
        for head in query_key.chunks_exact_mut(shape.head_length) {
            l2_normalise(head, epsilon);
        }
        let (query, key) = query_key.split_at(shape.key_elements());

        let mut log_decay = self.project(&delta_net.alpha, input);
        for ((alpha, bias), rate) in log_decay
            .iter_mut()
            .zip(&delta_net.alpha_bias)
            .zip(&delta_net.decay_rate)
        {
            *alpha = rate * softplus(*alpha + bias);
        }
        let mut update_rate = self.project(&delta_net.beta, input);
        for beta in &mut update_rate {
            *beta = sigmoid(*beta);
        }

        let mut retrieved = vec![0.0; shape.value_elements()];
        state.step(query, key, value, &log_decay, &update_rate, &mut retrieved);
        rms_norm_heads(&mut retrieved, &delta_net.output_norm, epsilon);
        let gate = self.project(&delta_net.output_gate, input);
        for (retrieved, gate) in retrieved.iter_mut().zip(&gate) {
            *retrieved *= if delta_net.sigmoid_gate {
                sigmoid(*gate)
            } else {
                silu(*gate)
            };
        }
        self.multiply(&delta_net.output, &[&delta_net.output], &retrieved, output);
    }
}

/// Index of the largest logit; the first such index on ties.
pub fn greedy(logits: &[f32]) -> u32 {
    let mut best = 0;
    for (index, &logit) in logits.iter().enumerate() {
        if logit > logits[best] {
            best = index;
        }
    }
    best as u32
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use crate::gguf::GgmlType;
    use crate::gguf::tests::GgufBuilder;

    /// A one-layer model with every tensor the forward pass requires.
    pub(crate) fn one_layer_model(architecture: &str) -> GgufBuilder {
        let key = |suffix: &str| format!("{architecture}.{suffix}");
        GgufBuilder::new()
            .string("general.architecture", architecture)
            .u32(&key("block_count"), 1)
            .u32(&key("context_length"), 8)
            .u32(&key("embedding_length"), 8)
            .u32(&key("attention.head_count"), 2)
            .f32(&key("attention.layer_norm_rms_epsilon"), 1e-5)
            .tensor(TOKEN_EMBEDDING_TENSOR, &[8, 4], GgmlType::F32)
            .tensor(OUTPUT_NORM_TENSOR, &[8], GgmlType::F32)
            .tensor("blk.0.attn_norm.weight", &[8], GgmlType::F32)
            .tensor("blk.0.attn_q.weight", &[8, 8], GgmlType::F32)
            .tensor("blk.0.attn_k.weight", &[8, 8], GgmlType::F32)
            .tensor("blk.0.attn_v.weight", &[8, 8], GgmlType::F32)
            .tensor("blk.0.attn_output.weight", &[8, 8], GgmlType::F32)
            .tensor("blk.0.ffn_norm.weight", &[8], GgmlType::F32)
            .tensor("blk.0.ffn_gate.weight", &[8, 16], GgmlType::F32)
            .tensor("blk.0.ffn_up.weight", &[8, 16], GgmlType::F32)
            .tensor("blk.0.ffn_down.weight", &[16, 8], GgmlType::F32)
    }

    /// A model of the Qwen3.5 architecture with one recurrent and one
    /// attention layer, every tensor zero, whose dimensions the device
    /// supports.
    pub(crate) fn hybrid_model() -> GgufBuilder {
        hybrid_layers(
            "qwen35",
            &[
                ("ffn_gate.weight", &[16, 16]),
                ("ffn_up.weight", &[16, 16]),
                ("ffn_down.weight", &[16, 16]),
            ],
        )
    }

    /// The model of [`hybrid_model`] with mixtures of 4 experts of 32
    /// elements, 2 of them used, and a shared expert of 48.
    pub(crate) fn experts_model() -> GgufBuilder {
        hybrid_layers(
            "qwen35moe",
            &[
                ("ffn_gate_inp.weight", &[16, 4]),
                ("ffn_gate_exps.weight", &[16, 32, 4]),
                ("ffn_up_exps.weight", &[16, 32, 4]),
                ("ffn_down_exps.weight", &[32, 16, 4]),
                ("ffn_gate_inp_shexp.weight", &[16]),
                ("ffn_gate_shexp.weight", &[16, 48]),
                ("ffn_up_shexp.weight", &[16, 48]),
                ("ffn_down_shexp.weight", &[48, 16]),
            ],
        )
        .u32("qwen35moe.expert_count", 4)
        .u32("qwen35moe.expert_used_count", 2)
        .u32("qwen35moe.expert_feed_forward_length", 32)
        .u32("qwen35moe.expert_shared_feed_forward_length", 48)
    }

    /// The model of [`hybrid_model`] under the name `architecture`, with the
    /// tensors `feed_forward` in each layer.
    fn hybrid_layers(architecture: &str, feed_forward: &[(&str, &[u64])]) -> GgufBuilder {
        let key = |suffix: &str| format!("{architecture}.{suffix}");
        let mut builder = GgufBuilder::new()
            .string("general.architecture", architecture)
            .f32(&key("attention.layer_norm_rms_epsilon"), 1e-6)
            .tensor(TOKEN_EMBEDDING_TENSOR, &[16, 16], GgmlType::F32)
            .tensor(OUTPUT_NORM_TENSOR, &[16], GgmlType::F32);
        for (suffix, value) in [
            ("block_count", 2),
            ("context_length", 8),
            ("embedding_length", 16),
            ("attention.head_count", 2),
            ("attention.head_count_kv", 1),
            ("attention.key_length", 16),
            ("attention.value_length", 16),
            ("rope.dimension_count", 4),
            ("ssm.conv_kernel", 4),
            ("ssm.group_count", 8),
            ("ssm.inner_size", 256),
            ("ssm.state_size", 16),
            ("ssm.time_step_rank", 16),
            ("full_attention_interval", 2),
        ] {
            builder = builder.u32(&key(suffix), value);
        }
        let norms: [(&str, &[u64]); 2] = [
            ("attn_norm.weight", &[16]),
            ("post_attention_norm.weight", &[16]),
        ];
        let recurrent: [(&str, &[u64]); 9] = [
            ("attn_qkv.weight", &[16, 512]),
            ("attn_gate.weight", &[16, 256]),
            ("ssm_conv1d.weight", &[4, 512]),
            ("ssm_alpha.weight", &[16, 16]),
            ("ssm_dt.bias", &[16]),
            ("ssm_a", &[16]),
            ("ssm_beta.weight", &[16, 16]),
            ("ssm_norm.weight", &[16]),
            ("ssm_out.weight", &[256, 16]),
        ];
        let attention: [(&str, &[u64]); 6] = [
            ("attn_q.weight", &[16, 64]),
            ("attn_k.weight", &[16, 16]),
            ("attn_v.weight", &[16, 16]),
            ("attn_q_norm.weight", &[16]),
            ("attn_k_norm.weight", &[16]),
            ("attn_output.weight", &[32, 16]),
        ];
        for (layer, mixer) in [&recurrent[..], &attention[..]].into_iter().enumerate() {
            for (suffix, dimensions) in norms.iter().chain(feed_forward).chain(mixer) {
                builder =
                    builder.tensor(&format!("blk.{layer}.{suffix}"), dimensions, GgmlType::F32);
            }
        }
        builder
    }

    #[test]
    fn loads_and_evaluates_a_hybrid_model() {
        let model = load(hybrid_model()).unwrap();
        assert!(matches!(model.layers()[0].mixer, TokenMixer::DeltaNet(_)));
        let TokenMixer::Attention(attention) = &model.layers()[1].mixer else {
            panic!("layer 1 is an attention layer");
        };
        assert!(attention.output_gated && attention.query_norm.is_some());
        assert_eq!(model.rope().rotated_dimensions, 4);
        let mut session = model.session(3);
        for token in 0..3 {
            let logits = session.evaluate_with_logits(token).unwrap();
            assert!(logits.iter().all(|&logit| logit == 0.0), "{logits:?}");
        }
        assert!(matches!(
            session.evaluate(0),
            Err(ReferenceError::ContextFull(3))
        ));
    }

    #[test]
    fn routes_to_the_experts_of_largest_logit() {
        // Softmax proportional to 1, 4, 2, 4 and 1: the first of the equal
        // pair precedes the second.
        let mut logits = [1.0_f32, 4.0, 2.0, 4.0, 1.0].map(f32::ln);
        let routed = route_experts(&mut logits, 3);
        let chosen: Vec<usize> = routed.iter().map(|&(expert, _)| expert).collect();
        assert_eq!(chosen, [1, 3, 2]);
        for (&(_, weight), expected) in routed.iter().zip([0.4, 0.4, 0.2]) {
            assert!((weight - expected).abs() < 1e-6, "{routed:?}");
        }
        assert!((logits[0] - 1.0 / 12.0).abs() < 1e-6);
    }

    /// Replaces the data of the F32 tensor `name` of the file `bytes` by
    /// pseudo-random values in [-0.5, 0.5), which are returned.
    pub(crate) fn randomise_tensor(bytes: &mut [u8], name: &str, seed: u64) -> Vec<f64> {
        let file = crate::gguf::tests::parse(bytes).unwrap();
        let info = file.tensor(name).unwrap();
        let start = (file.parts[0].data_offset + info.offset) as usize;
        let count = info.dimensions.iter().product::<u64>() as usize;
        let mut state = seed;
        bytes[start..start + 4 * count]
            .as_chunks_mut::<4>()
            .0
            .iter_mut()
            .map(|element| {
                state = state
                    .wrapping_mul(6_364_136_223_846_793_005)
                    .wrapping_add(1_442_695_040_888_963_407);
                let value = (state >> 48) as f32 / 65_536.0 - 0.5;
                *element = value.to_le_bytes();
                f64::from(value)
            })
            .collect()
    }

    /// The mixture agrees with its definition, evaluated in f64 directly from
    /// the values of the tensors.
    #[test]
    fn evaluates_a_mixture_of_experts() {
        let mut bytes = experts_model().build();
        let mut seed = 0;
        let mut tensor = |suffix: &str| {
            seed += 1;
            randomise_tensor(&mut bytes, &format!("blk.0.{suffix}.weight"), seed)
        };
        let router = tensor("ffn_gate_inp");
        let routed = ["gate", "up", "down"].map(|part| tensor(&format!("ffn_{part}_exps")));
        let shared_gate = tensor("ffn_gate_inp_shexp");
        let shared = ["gate", "up", "down"].map(|part| tensor(&format!("ffn_{part}_shexp")));
        let input: Vec<f32> = (0..16)
            .map(|index| (index as f32 * 0.7).sin() * 3.0)
            .collect();

        let product = |matrix: &[f64], input: &[f64]| -> Vec<f64> {
            matrix
                .chunks_exact(input.len())
                .map(|row| row.iter().zip(input).map(|(w, x)| w * x).sum())
                .collect()
        };
        let wide_input: Vec<f64> = input.iter().map(|&x| f64::from(x)).collect();
        let network = |parts: &[Vec<f64>; 3], length: usize, index: usize| -> Vec<f64> {
            let part = |which: usize| &parts[which][index * 16 * length..(index + 1) * 16 * length];
            let hidden: Vec<f64> = product(part(0), &wide_input)
                .iter()
                .zip(product(part(1), &wide_input))
                .map(|(gate, up)| gate / (1.0 + (-gate).exp()) * up)
                .collect();
            product(part(2), &hidden)
        };
        let exponentials: Vec<f64> = product(&router, &wide_input)
            .iter()
            .map(|logit| logit.exp())
            .collect();
        let mut ascending = exponentials.clone();
        ascending.sort_by(f64::total_cmp);
        let sum = ascending[2] + ascending[3];
        let shared_scale = 1.0 / (1.0 + (-product(&shared_gate, &wide_input)[0]).exp());
        let mut expected: Vec<f64> = network(&shared, 48, 0)
            .iter()
            .map(|x| shared_scale * x)
            .collect();
        for (expert, &exponential) in exponentials.iter().enumerate() {
            if exponential >= ascending[2] {
                for (total, x) in expected.iter_mut().zip(network(&routed, 32, expert)) {
                    *total += exponential / sum * x;
                }
            }
        }

        let model = ReferenceModel::load(ModelWeights::from_bytes(&bytes)).unwrap();
        let FeedForwardNetwork::Experts(mixture) = &model.layers()[0].feed_forward else {
            panic!("the feed-forward network is a mixture of experts");
        };
        let mut output = vec![f32::NAN; 16];
        model.mix_experts(mixture, &input, &mut output);
        for (index, (&value, expected)) in output.iter().zip(&expected).enumerate() {
            assert!(
                (f64::from(value) - expected).abs() < 1e-5,
                "element {index}: {value} against {expected}"
            );
        }

        let mut session = model.session(2);
        assert!(session.evaluate_with_logits(1).is_ok());
    }

    #[test]
    fn measures_the_routing_margin() {
        assert_eq!(routing_margin(&[1.0, 4.0, 3.5, 2.0], 2), 1.5);
        assert_eq!(routing_margin(&[1.0, 4.0, 4.0], 1), 0.0);
        assert_eq!(routing_margin(&[1.0, 4.0], 2), f32::INFINITY);
    }

    #[test]
    fn rejects_experts_of_another_count() {
        let model = hybrid_layers("qwen35moe", &[("ffn_gate_exps.weight", &[16, 32, 3])])
            .u32("qwen35moe.expert_count", 4)
            .u32("qwen35moe.expert_used_count", 2)
            .u32("qwen35moe.expert_feed_forward_length", 32)
            .u32("qwen35moe.expert_shared_feed_forward_length", 48);
        assert!(matches!(
            load(model),
            Err(ReferenceError::Weights(WeightsError::Shape { .. }))
        ));
    }

    #[test]
    fn rejects_head_norms_it_would_ignore() {
        let model =
            one_layer_model("qwen2").tensor("blk.0.attn_q_norm.weight", &[4], GgmlType::F32);
        assert!(matches!(load(model), Err(ReferenceError::Unsupported(_))));
    }

    pub(crate) fn load(builder: GgufBuilder) -> Result<ReferenceModel, ReferenceError> {
        ReferenceModel::load(ModelWeights::from_bytes(&builder.build()))
    }

    #[test]
    fn loads_every_optional_tensor() {
        assert!(load(one_layer_model("llama")).is_ok());
        let with_optional = one_layer_model("qwen2")
            .tensor(OUTPUT_TENSOR, &[8, 4], GgmlType::F32)
            .tensor(ROPE_FACTORS_TENSOR, &[2], GgmlType::F32)
            .tensor("blk.0.attn_q.bias", &[8], GgmlType::F32)
            .tensor("blk.0.attn_k.bias", &[8], GgmlType::F32)
            .tensor("blk.0.attn_v.bias", &[8], GgmlType::F32);
        assert!(load(with_optional).is_ok());
    }

    #[test]
    fn rejects_tensors_it_does_not_use() {
        for name in [
            "blk.0.attn_output.bias",
            "blk.0.ffn_down.bias",
            "output.bias",
            // A layer beyond the block count.
            "blk.1.attn_q.weight",
        ] {
            let model = one_layer_model("llama").tensor(name, &[8], GgmlType::F32);
            match load(model) {
                Err(ReferenceError::Unsupported(reason)) => {
                    assert!(reason.contains(name), "{reason}");
                }
                Err(error) => panic!("{name}: {error}"),
                Ok(_) => panic!("{name} was ignored"),
            }
        }
    }

    #[test]
    fn rejects_rope_scaling_of_the_wrong_type() {
        let integer_factor = one_layer_model("llama")
            .string("llama.rope.scaling.type", "linear")
            .u32("llama.rope.scaling.factor", 4);
        let integer_type = one_layer_model("llama").u32("llama.rope.scaling.type", 1);
        for model in [integer_factor, integer_type] {
            assert!(matches!(
                load(model),
                Err(ReferenceError::Config(ModelConfigError::WrongType(_)))
            ));
        }
    }

    #[test]
    fn normalises_and_activates() {
        let mut output = [0.0; 4];
        rms_norm(
            &[1.0, -1.0, 1.0, -1.0],
            &[1.0, 2.0, 3.0, 4.0],
            0.0,
            &mut output,
        );
        assert_eq!(output, [1.0, -2.0, 3.0, -4.0]);
        assert_eq!(silu(0.0), 0.0);
        assert_eq!(sigmoid(0.0), 0.5);
        assert!((silu(1.0) - 0.731_058_6).abs() < 1e-6);
        let mut values = [0.0, (2.0_f32).ln(), f32::NEG_INFINITY];
        softmax(&mut values);
        assert!((values[0] - 1.0 / 3.0).abs() < 1e-6);
        assert!((values[1] - 2.0 / 3.0).abs() < 1e-6);
        assert_eq!(values[2], 0.0);
        assert_eq!(greedy(&[0.5, 2.0, -1.0, 2.0]), 1);
    }

    #[test]
    fn rotates_pairs() {
        // One pair per style, rotated by a quarter turn at position 1.
        let quarter_turn = std::f32::consts::FRAC_PI_2;
        let interleaved = Rope {
            style: RopeStyle::Interleaved,
            rotated_dimensions: 2,
            inverse_frequencies: vec![quarter_turn],
        };
        let mut head = [1.0, 0.0, 5.0];
        interleaved.apply(&mut head, 3, 1);
        assert!(head[0].abs() < 1e-6 && (head[1] - 1.0).abs() < 1e-6);
        assert_eq!(head[2], 5.0, "dimensions beyond the rotated span are kept");

        let halves = Rope {
            style: RopeStyle::Halves,
            rotated_dimensions: 4,
            inverse_frequencies: vec![quarter_turn, 0.0],
        };
        let mut head = [1.0, 7.0, 0.0, 9.0];
        halves.apply(&mut head, 4, 1);
        // Pair (0, 2) turns by a quarter; pair (1, 3) has zero frequency.
        assert!(head[0].abs() < 1e-6 && (head[2] - 1.0).abs() < 1e-6);
        assert_eq!((head[1], head[3]), (7.0, 9.0));
    }
}
