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
//! Weights are read in place from the memory-mapped file and converted to f32
//! as they are used; activations are held in f32, and the key/value cache in
//! f32 or, with [`ReferenceModel::with_cache_format`], in f16 rounded as the
//! device rounds it. The implementation favours clarity over speed: it is the oracle against which
//! the device implementation is checked. Matrix-vector products are
//! distributed over the host's cores by rayon.

use std::collections::HashSet;
use std::fmt;

use et_llm::decode::{KvCacheFormat, f16_round};
use rayon::prelude::*;

use crate::gguf::GgufFile;
use crate::model::{ModelConfig, ModelConfigError, OUTPUT_TENSOR, TOKEN_EMBEDDING_TENSOR};
use crate::weights::{Matrix, ModelWeights, WeightsError, shared_quantised_format};

/// Default base frequency of the rotary position embedding.
const DEFAULT_ROPE_FREQUENCY_BASE: f32 = 10_000.0;

/// Name of the optional tensor of rotary frequency factors (Llama 3).
const ROPE_FACTORS_TENSOR: &str = "rope_freqs.weight";

/// Name of the weight of the final RMS normalisation.
const OUTPUT_NORM_TENSOR: &str = "output_norm.weight";

/// Number of unused tensors named in the error that refuses a model.
const LISTED_UNUSED_TENSORS: usize = 4;

/// Rows of a matrix-vector product given to one rayon task.
const ROWS_PER_TASK: usize = 16;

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
    /// Dimensions `(i, i + n/2)` of the rotated span (Qwen2, GPT-NeoX).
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

/// Weights of one transformer layer.
pub struct Layer {
    pub attention_norm: Vec<f32>,
    pub query: Matrix,
    pub key: Matrix,
    pub value: Matrix,
    pub query_bias: Option<Vec<f32>>,
    pub key_bias: Option<Vec<f32>>,
    pub value_bias: Option<Vec<f32>>,
    pub attention_output: Matrix,
    pub feed_forward_norm: Vec<f32>,
    pub gate: Matrix,
    pub up: Matrix,
    pub down: Matrix,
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
    layers: Vec<Layer>,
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
            "qwen2" => RopeStyle::Halves,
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
        let query_width = head_count * key_length;
        let key_width = kv_head_count * key_length;
        let value_width = kv_head_count * value_length;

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
        let output_norm = weights.vector(OUTPUT_NORM_TENSOR, embedding_length)?;

        let mut used_tensors: HashSet<String> = [
            TOKEN_EMBEDDING_TENSOR,
            OUTPUT_TENSOR,
            OUTPUT_NORM_TENSOR,
            ROPE_FACTORS_TENSOR,
        ]
        .map(str::to_owned)
        .into();
        let mut layers = Vec::with_capacity(config.layer_count as usize);
        for index in 0..config.layer_count {
            let mut name = |suffix: &str| {
                let name = format!("blk.{index}.{suffix}");
                used_tensors.insert(name.clone());
                name
            };
            let gate_info = weights.tensor_info(&name("ffn_gate.weight"))?;
            let feed_forward_length = gate_info.dimensions.get(1).copied().unwrap_or(0) as usize;
            layers.push(Layer {
                attention_norm: weights.vector(&name("attn_norm.weight"), embedding_length)?,
                query: weights.matrix(&name("attn_q.weight"), embedding_length, query_width)?,
                key: weights.matrix(&name("attn_k.weight"), embedding_length, key_width)?,
                value: weights.matrix(&name("attn_v.weight"), embedding_length, value_width)?,
                query_bias: weights.optional_vector(&name("attn_q.bias"), query_width)?,
                key_bias: weights.optional_vector(&name("attn_k.bias"), key_width)?,
                value_bias: weights.optional_vector(&name("attn_v.bias"), value_width)?,
                attention_output: weights.matrix(
                    &name("attn_output.weight"),
                    head_count * value_length,
                    embedding_length,
                )?,
                feed_forward_norm: weights.vector(&name("ffn_norm.weight"), embedding_length)?,
                gate: weights.matrix(
                    &name("ffn_gate.weight"),
                    embedding_length,
                    feed_forward_length,
                )?,
                up: weights.matrix(
                    &name("ffn_up.weight"),
                    embedding_length,
                    feed_forward_length,
                )?,
                down: weights.matrix(
                    &name("ffn_down.weight"),
                    feed_forward_length,
                    embedding_length,
                )?,
            });
        }

        reject_unused_tensors(weights.gguf(), &used_tensors)?;

        let rope = Self::derive_rope(&weights, &config, rope_style, true)?;
        Ok(Self {
            weights,
            config,
            embedding,
            output,
            output_norm,
            layers,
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

    /// Weights of the transformer layers, in order.
    pub fn layers(&self) -> &[Layer] {
        &self.layers
    }

    /// Output projection: the token embedding when the embeddings are tied.
    pub fn output(&self) -> &Matrix {
        &self.output
    }

    /// Weight of the final RMS normalisation.
    pub fn output_norm(&self) -> &[f32] {
        &self.output_norm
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

    /// Opens a session with a key/value cache of `capacity` positions.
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

/// Key/value cache and working buffers of one sequence.
pub struct ReferenceSession<'model> {
    model: &'model ReferenceModel,
    capacity: usize,
    position: usize,
    /// Keys of each layer, `capacity * kv_head_count * key_length` elements,
    /// position-major.
    keys: Vec<Vec<f32>>,
    /// Values of each layer, laid out as the keys.
    values: Vec<Vec<f32>>,
    residual: Vec<f32>,
    normalised: Vec<f32>,
    query: Vec<f32>,
    key: Vec<f32>,
    value: Vec<f32>,
    attention: Vec<f32>,
    projected: Vec<f32>,
    gate: Vec<f32>,
    up: Vec<f32>,
    logits: Vec<f32>,
}

impl<'model> ReferenceSession<'model> {
    fn new(model: &'model ReferenceModel, capacity: usize) -> Self {
        let layer_count = model.layers.len();
        let key_width = model.kv_head_count * model.key_length;
        let value_width = model.kv_head_count * model.value_length;
        let feed_forward_length = model
            .layers
            .first()
            .map_or(0, |layer| layer.gate.output_length);
        Self {
            model,
            capacity,
            position: 0,
            keys: vec![Vec::with_capacity(capacity * key_width); layer_count],
            values: vec![Vec::with_capacity(capacity * value_width); layer_count],
            residual: vec![0.0; model.embedding_length],
            normalised: vec![0.0; model.embedding_length],
            query: vec![0.0; model.head_count * model.key_length],
            key: vec![0.0; key_width],
            value: vec![0.0; value_width],
            attention: vec![0.0; model.head_count * model.value_length],
            projected: vec![0.0; model.embedding_length],
            gate: vec![0.0; feed_forward_length],
            up: vec![0.0; feed_forward_length],
            logits: vec![0.0; model.vocabulary_size()],
        }
    }

    /// Number of positions evaluated so far.
    pub fn position(&self) -> usize {
        self.position
    }

    /// Capacity of the key/value cache, in positions.
    pub fn capacity(&self) -> usize {
        self.capacity
    }

    /// Evaluates `token` at the next position, extending the cache, without
    /// computing logits (as for all but the last token of a prompt).
    pub fn evaluate(&mut self, token: u32) -> Result<(), ReferenceError> {
        self.advance(token)
    }

    /// Evaluates `token` at the next position and returns the logits that
    /// predict the following token.
    pub fn evaluate_with_logits(&mut self, token: u32) -> Result<&[f32], ReferenceError> {
        self.advance(token)?;
        let model = self.model;
        rms_norm(
            &self.residual,
            &model.output_norm,
            model.rms_norm_epsilon,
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
        let position = self.position;
        model.embed(token, &mut self.residual)?;

        for (layer_index, layer) in model.layers.iter().enumerate() {
            rms_norm(
                &self.residual,
                &layer.attention_norm,
                model.rms_norm_epsilon,
                &mut self.normalised,
            );
            // The device keeps each of the three matrices in its own format.
            for (matrix, output) in [
                (&layer.query, &mut self.query),
                (&layer.key, &mut self.key),
                (&layer.value, &mut self.value),
            ] {
                model.multiply(matrix, &[matrix], &self.normalised, output);
            }
            for (vector, bias) in [
                (&mut self.query, &layer.query_bias),
                (&mut self.key, &layer.key_bias),
                (&mut self.value, &layer.value_bias),
            ] {
                if let Some(bias) = bias {
                    add_in_place(vector, bias);
                }
            }
            model
                .rope
                .apply(&mut self.query, model.key_length, position);
            model.rope.apply(&mut self.key, model.key_length, position);
            let format = model.cache_format;
            self.keys[layer_index].extend(self.key.iter().map(|&key| format.round(key)));
            self.values[layer_index].extend(self.value.iter().map(|&value| format.round(value)));

            self.attend(layer_index);
            model.multiply(
                &layer.attention_output,
                &[&layer.attention_output],
                &self.attention,
                &mut self.projected,
            );
            add_in_place(&mut self.residual, &self.projected);

            rms_norm(
                &self.residual,
                &layer.feed_forward_norm,
                model.rms_norm_epsilon,
                &mut self.normalised,
            );
            let gate_up = [&layer.gate, &layer.up];
            model.multiply(&layer.gate, &gate_up, &self.normalised, &mut self.gate);
            model.multiply(&layer.up, &gate_up, &self.normalised, &mut self.up);
            for (gate, up) in self.gate.iter_mut().zip(&self.up) {
                *gate = silu(*gate) * up;
            }
            model.multiply(&layer.down, &[&layer.down], &self.gate, &mut self.projected);
            add_in_place(&mut self.residual, &self.projected);
        }
        self.position += 1;
        Ok(())
    }

    /// Causal grouped-query attention of the current query over the cache of
    /// `layer_index`, which already holds the current position.
    fn attend(&mut self, layer_index: usize) {
        let model = self.model;
        let key_length = model.key_length;
        let value_length = model.value_length;
        let kv_head_count = model.kv_head_count;
        let group_size = model.head_count / kv_head_count;
        let positions = self.position + 1;
        let scale = 1.0 / (key_length as f32).sqrt();
        let keys = &self.keys[layer_index];
        let values = &self.values[layer_index];
        let query = &self.query;

        self.attention
            .par_chunks_mut(value_length)
            .enumerate()
            .for_each(|(head, output)| {
                let kv_head = head / group_size;
                let query = &query[head * key_length..(head + 1) * key_length];
                let mut scores: Vec<f32> = (0..positions)
                    .map(|position| {
                        let start = (position * kv_head_count + kv_head) * key_length;
                        let key = &keys[start..start + key_length];
                        query.iter().zip(key).map(|(q, k)| q * k).sum::<f32>() * scale
                    })
                    .collect();
                softmax(&mut scores);
                output.fill(0.0);
                for (position, weight) in scores.iter().enumerate() {
                    let start = (position * kv_head_count + kv_head) * value_length;
                    for (out, value) in output.iter_mut().zip(&values[start..start + value_length])
                    {
                        *out += weight * value;
                    }
                }
            });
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
mod tests {
    use super::*;
    use crate::gguf::GgmlType;
    use crate::gguf::tests::GgufBuilder;

    /// A one-layer model with every tensor the forward pass requires.
    fn one_layer_model(architecture: &str) -> GgufBuilder {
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

    fn load(builder: GgufBuilder) -> Result<ReferenceModel, ReferenceError> {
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
