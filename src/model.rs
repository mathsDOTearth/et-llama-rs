//! Transformer hyperparameters read from GGUF metadata, and the memory and
//! bandwidth a model requires.
//!
//! GGUF stores hyperparameters under keys prefixed by the architecture name,
//! for example `llama.block_count`. The keys read here are common to the
//! decoder-only architectures of the Llama family (`llama`, `qwen2` and
//! others that share the same tensor layout). The hybrid architecture
//! `qwen35` adds those of its recurrent (Gated DeltaNet) layers, and
//! `qwen35moe` further adds those of its mixtures of experts. `qwen4exp` has
//! all of these, and those of its hyper-connections, of the indexer of its
//! sparse attention and of its n-gram embedding.

use std::fmt;

use crate::delta_net::DeltaNetShape;
use crate::gguf::{GgufFile, MetadataTypeError, MetadataValue, PREDICTION_LAYER_COUNT_SUFFIX};
use crate::ngram::NgramShape;

/// Architecture whose layers are Gated DeltaNet or gated attention (Qwen3.5).
pub const QWEN35_ARCHITECTURE: &str = "qwen35";

/// Architecture with the layers of Qwen3.5 whose feed-forward networks are
/// mixtures of experts (Qwen3.6 35B-A3B).
pub const QWEN35MOE_ARCHITECTURE: &str = "qwen35moe";

/// Architecture that adds to the layers of [`QWEN35MOE_ARCHITECTURE`] a
/// residual of several streams, sparse attention and an n-gram embedding
/// (Qwen 4 35B-A3B).
pub const QWEN4_ARCHITECTURE: &str = "qwen4exp";

/// Architectures that the host reference evaluates.
pub const HOST_ARCHITECTURES: &[&str] = &[
    "llama",
    "qwen2",
    QWEN35_ARCHITECTURE,
    QWEN35MOE_ARCHITECTURE,
    QWEN4_ARCHITECTURE,
];

/// Architectures that the device evaluates.
pub const DEVICE_ARCHITECTURES: &[&str] = &[
    "llama",
    "qwen2",
    QWEN35_ARCHITECTURE,
    QWEN35MOE_ARCHITECTURE,
    QWEN4_ARCHITECTURE,
];

/// Bytes per element of the recurrent state, which is held in f32.
pub const RECURRENT_STATE_ELEMENT_BYTES: u64 = 4;

/// Name of the token-embedding tensor in the GGUF tensor-naming convention.
pub const TOKEN_EMBEDDING_TENSOR: &str = "token_embd.weight";

/// Name of the output (logit) projection tensor. When absent, the output
/// projection reuses the token embedding (tied embeddings).
pub const OUTPUT_TENSOR: &str = "output.weight";

/// Name of the tensor that holds the rows of the n-gram embedding.
pub const NGRAM_TABLE_TENSOR: &str = "per_layer_token_embd.weight";

/// Suffix of the names of the tensors that hold one matrix for each routed
/// expert.
const EXPERT_TENSOR_SUFFIX: &str = "_exps.weight";

/// Failure to derive a [`ModelConfig`] from GGUF metadata.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ModelConfigError {
    /// `general.architecture` is absent or not a string.
    MissingArchitecture,
    /// A required key is absent.
    MissingKey(String),
    /// A key, required or optional, holds a value of the wrong type.
    WrongType(MetadataTypeError),
    /// A key describes a feature that is not implemented.
    Unsupported(String),
    /// The values are mutually inconsistent.
    Inconsistent(String),
}

impl fmt::Display for ModelConfigError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::MissingArchitecture => {
                write!(formatter, "general.architecture is absent or not a string")
            }
            Self::MissingKey(key) => write!(formatter, "metadata key {key} is absent"),
            Self::WrongType(error) => write!(formatter, "{error}"),
            Self::Unsupported(feature) => write!(formatter, "not supported: {feature}"),
            Self::Inconsistent(reason) => {
                write!(formatter, "inconsistent hyperparameters: {reason}")
            }
        }
    }
}

impl std::error::Error for ModelConfigError {}

impl From<MetadataTypeError> for ModelConfigError {
    fn from(error: MetadataTypeError) -> Self {
        Self::WrongType(error)
    }
}

/// Which layers of a hybrid model are recurrent.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum LayerPattern {
    /// Layer `i` is an attention layer when `i + 1` is a multiple of this
    /// interval, and recurrent otherwise (`full_attention_interval`).
    AttentionInterval(u64),
    /// Whether each layer is recurrent (`attention.recurrent_layers`).
    PerLayer(Vec<bool>),
}

/// The recurrent layers of a hybrid model.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RecurrentLayers {
    /// Dimensions common to every recurrent layer.
    pub shape: DeltaNetShape,
    /// Which layers are recurrent.
    pub pattern: LayerPattern,
}

impl RecurrentLayers {
    /// Reads the hyperparameters of the recurrent layers of `architecture`, a
    /// model of `layer_count` layers.
    ///
    /// As in llama.cpp, `attention.recurrent_layers` takes precedence over
    /// `full_attention_interval`.
    fn from_gguf(
        file: &GgufFile,
        architecture: &str,
        layer_count: u64,
    ) -> Result<Self, ModelConfigError> {
        let key = |suffix: &str| format!("{architecture}.{suffix}");
        let integer = |suffix: &str| {
            file.optional_u64(&key(suffix))?
                .ok_or_else(|| ModelConfigError::MissingKey(key(suffix)))
        };
        // The layers that predict further tokens are counted in
        // `block_count` but are not part of the forward pass.
        let prediction_layers = key(PREDICTION_LAYER_COUNT_SUFFIX);
        if architecture != QWEN4_ARCHITECTURE && file.metadata(&prediction_layers).is_some() {
            return Err(ModelConfigError::Unsupported(format!(
                "metadata key {prediction_layers}"
            )));
        }
        let inner_length = integer("ssm.inner_size")?;
        let shape = DeltaNetShape {
            head_length: integer("ssm.state_size")? as usize,
            key_heads: integer("ssm.group_count")? as usize,
            value_heads: integer("ssm.time_step_rank")? as usize,
            convolution_length: integer("ssm.conv_kernel")? as usize,
        };
        let pattern = match file.optional_bool_array(&key("attention.recurrent_layers"))? {
            Some(recurrent) if recurrent.len() as u64 == layer_count => {
                LayerPattern::PerLayer(recurrent)
            }
            Some(recurrent) => {
                return Err(ModelConfigError::Inconsistent(format!(
                    "{} has {} elements for {layer_count} layers",
                    key("attention.recurrent_layers"),
                    recurrent.len()
                )));
            }
            None => LayerPattern::AttentionInterval(integer("full_attention_interval")?),
        };
        if shape.head_length == 0
            || shape.key_heads == 0
            || shape.value_heads == 0
            || shape.convolution_length == 0
            || pattern == LayerPattern::AttentionInterval(0)
        {
            return Err(ModelConfigError::Inconsistent(format!(
                "zero dimension in {shape:?} with {pattern:?}"
            )));
        }
        // Value heads of another length would require a state that is not
        // square.
        if shape.value_heads.checked_mul(shape.head_length) != Some(inner_length as usize)
            || !shape.value_heads.is_multiple_of(shape.key_heads)
        {
            return Err(ModelConfigError::Inconsistent(format!(
                "{} value heads of {} elements over {} key heads, for an inner size of \
                 {inner_length}",
                shape.value_heads, shape.head_length, shape.key_heads
            )));
        }
        Ok(Self { shape, pattern })
    }

    /// Whether layer `layer` is recurrent.
    fn contains(&self, layer: u64) -> bool {
        match &self.pattern {
            LayerPattern::AttentionInterval(interval) => !(layer + 1).is_multiple_of(*interval),
            LayerPattern::PerLayer(recurrent) => usize::try_from(layer)
                .ok()
                .and_then(|layer| recurrent.get(layer).copied())
                .unwrap_or(false),
        }
    }
}

/// Dimensions of the mixture of experts that forms the feed-forward network
/// of every layer.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ExpertShape {
    /// Number of routed experts.
    pub expert_count: u64,
    /// Number of routed experts evaluated for each token.
    pub used_count: u64,
    /// Width of the hidden layer of each routed expert.
    pub feed_forward_length: u64,
    /// Width of the hidden layer of the shared expert, which is evaluated for
    /// every token.
    pub shared_feed_forward_length: u64,
}

impl ExpertShape {
    /// Reads the dimensions of the mixtures of experts of `architecture`.
    fn from_gguf(file: &GgufFile, architecture: &str) -> Result<Self, ModelConfigError> {
        let integer = |suffix: &str| required_integer(file, architecture, suffix);
        let shape = Self {
            expert_count: integer("expert_count")?,
            used_count: integer("expert_used_count")?,
            feed_forward_length: integer("expert_feed_forward_length")?,
            shared_feed_forward_length: integer("expert_shared_feed_forward_length")?,
        };
        if shape.used_count == 0
            || shape.used_count > shape.expert_count
            || shape.feed_forward_length == 0
            || shape.shared_feed_forward_length == 0
        {
            return Err(ModelConfigError::Inconsistent(format!("{shape:?}")));
        }
        Ok(shape)
    }
}

/// Dimensions of the hyper-connections, which replace the residual by several
/// streams mixed before, and unequally updated after, each part of a layer.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct HyperConnectionShape {
    /// Number of residual streams, each of the embedding length.
    pub stream_count: u64,
    /// Rank of the projection that yields the mixing gates.
    pub rank: u64,
}

impl HyperConnectionShape {
    /// Reads the dimensions of the hyper-connections of `architecture`.
    fn from_gguf(file: &GgufFile, architecture: &str) -> Result<Self, ModelConfigError> {
        let shape = Self {
            stream_count: required_integer(file, architecture, "hyper_connection.count")?,
            rank: required_integer(file, architecture, "hyper_connection.low_rank")?,
        };
        if shape.stream_count < 2 || shape.rank == 0 {
            return Err(ModelConfigError::Inconsistent(format!("{shape:?}")));
        }
        Ok(shape)
    }
}

/// Dimensions of the indexer of sparse attention, which chooses the blocks of
/// consecutive tokens that the attention of each token reads.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct IndexerShape {
    /// Number of query heads of the indexer; its keys have one head.
    pub head_count: u64,
    /// Length of each head.
    pub key_length: u64,
    /// Number of consecutive tokens in a block, which share one key.
    pub block_length: u64,
    /// Greatest number of complete blocks chosen for a token.
    pub block_count: u64,
}

impl IndexerShape {
    /// Reads the dimensions of the indexer of `architecture`, whose attention
    /// layers are those that `recurrent` leaves out of `layer_count`.
    fn from_gguf(
        file: &GgufFile,
        architecture: &str,
        layer_count: u64,
        recurrent: &RecurrentLayers,
    ) -> Result<Self, ModelConfigError> {
        let ratio_key = format!("{architecture}.attention.compress_ratios");
        let ratios = file
            .optional_u64_array(&ratio_key)?
            .ok_or_else(|| ModelConfigError::MissingKey(ratio_key.clone()))?;
        let block_length = ratios.iter().copied().max().unwrap_or(0);
        let uniform = ratios.len() as u64 == layer_count
            && (0..layer_count)
                .zip(&ratios)
                .all(|(layer, &ratio)| recurrent.contains(layer) || ratio == block_length);
        if block_length < 2 || !uniform {
            return Err(ModelConfigError::Unsupported(format!(
                "{ratio_key} = {ratios:?}; one ratio above 1 is required for all attention layers"
            )));
        }
        let token_count = required_integer(file, architecture, "attention.indexer.top_k")?;
        let shape = Self {
            head_count: required_integer(file, architecture, "attention.indexer.head_count")?,
            key_length: required_integer(file, architecture, "attention.indexer.key_length")?,
            block_length,
            block_count: token_count / block_length,
        };
        if shape.head_count == 0
            || shape.key_length == 0
            || token_count == 0
            || !token_count.is_multiple_of(block_length)
        {
            return Err(ModelConfigError::Inconsistent(format!(
                "{shape:?} for {token_count} tokens"
            )));
        }
        Ok(shape)
    }

    /// Greatest number of positions that the attention of a token reads: the
    /// chosen blocks and an incomplete one.
    pub fn attended_positions(&self) -> u64 {
        self.block_count * self.block_length + self.block_length - 1
    }

    /// Whether the indexer affects a sequence of `context_length` tokens:
    /// whether more blocks can be complete than are chosen for a token.
    pub fn is_effective(&self, context_length: u64) -> bool {
        context_length > self.attended_positions()
    }
}

/// The non-negative integer stored under `suffix` of `architecture`.
fn required_integer(
    file: &GgufFile,
    architecture: &str,
    suffix: &str,
) -> Result<u64, ModelConfigError> {
    let key = format!("{architecture}.{suffix}");
    file.optional_u64(&key)?
        .ok_or(ModelConfigError::MissingKey(key))
}

/// Hyperparameters of a decoder-only transformer.
#[derive(Clone, Debug, PartialEq)]
pub struct ModelConfig {
    pub architecture: String,
    /// Number of transformer layers of the forward pass: `block_count` less
    /// the prediction layers.
    pub layer_count: u64,
    /// Number of layers after those, each of which predicts a further token
    /// from the residual of the last one.
    pub prediction_layer_count: u64,
    /// Context length the model was trained for.
    pub context_length: u64,
    /// Width of the residual stream (`embedding_length`).
    pub embedding_length: u64,
    /// Width of the feed-forward hidden layer, when stored as one integer.
    pub feed_forward_length: Option<u64>,
    /// Number of query heads.
    pub head_count: u64,
    /// Number of key/value heads; smaller than `head_count` under grouped-query
    /// attention.
    pub kv_head_count: u64,
    /// Dimension of each key head.
    pub key_length: u64,
    /// Dimension of each value head.
    pub value_length: u64,
    /// Vocabulary size, from `vocab_size` or the tokeniser's token list.
    pub vocabulary_size: Option<u64>,
    /// Base frequency of the rotary position embedding.
    pub rope_frequency_base: Option<f32>,
    /// Number of leading dimensions of each head that the rotary position
    /// embedding rotates; the whole head when absent.
    pub rope_dimension_count: Option<u64>,
    /// Epsilon of the RMS normalisation.
    pub rms_norm_epsilon: Option<f32>,
    /// Recurrent layers of a hybrid model; `None` when every layer is an
    /// attention layer.
    pub recurrent: Option<RecurrentLayers>,
    /// Mixture of experts of every layer; `None` when the feed-forward
    /// networks are dense.
    pub experts: Option<ExpertShape>,
    /// Hyper-connections; `None` when the residual is one stream to which the
    /// output of each part of a layer is added.
    pub hyper_connections: Option<HyperConnectionShape>,
    /// Indexer of sparse attention; `None` when each token attends to every
    /// earlier one.
    pub indexer: Option<IndexerShape>,
    /// N-gram embedding, if the model has one.
    pub ngram: Option<NgramShape>,
}

impl ModelConfig {
    /// Reads the hyperparameters from the metadata of `file`.
    ///
    /// An optional key takes its default only when it is absent; a value of
    /// the wrong type is an error.
    pub fn from_gguf(file: &GgufFile) -> Result<Self, ModelConfigError> {
        let architecture = file
            .architecture()
            .ok_or(ModelConfigError::MissingArchitecture)?
            .to_owned();
        let key = |suffix: &str| format!("{architecture}.{suffix}");
        let optional_integer = |suffix: &str| file.optional_u64(&key(suffix));
        let integer = |suffix: &str| {
            optional_integer(suffix)?.ok_or_else(|| ModelConfigError::MissingKey(key(suffix)))
        };
        let optional_float = |suffix: &str| file.optional_f32(&key(suffix));

        let is_qwen4 = architecture == QWEN4_ARCHITECTURE;
        let block_count = integer("block_count")?;
        let prediction_layer_count = if is_qwen4 {
            optional_integer(PREDICTION_LAYER_COUNT_SUFFIX)?.unwrap_or(0)
        } else {
            0
        };
        let layer_count = block_count
            .checked_sub(prediction_layer_count)
            .filter(|&layer_count| layer_count > 0 || prediction_layer_count == 0)
            .ok_or_else(|| {
                ModelConfigError::Inconsistent(format!(
                    "{prediction_layer_count} prediction layers among {block_count}"
                ))
            })?;
        let context_length = integer("context_length")?;
        let embedding_length = integer("embedding_length")?;
        let head_count = integer("attention.head_count")?;
        let kv_head_count = optional_integer("attention.head_count_kv")?.unwrap_or(head_count);
        if head_count == 0 || kv_head_count == 0 || !head_count.is_multiple_of(kv_head_count) {
            return Err(ModelConfigError::Inconsistent(format!(
                "{head_count} query heads cannot be grouped over {kv_head_count} key/value heads"
            )));
        }
        let default_head_length = embedding_length / head_count;
        let key_length = optional_integer("attention.key_length")?.unwrap_or(default_head_length);
        let value_length =
            optional_integer("attention.value_length")?.unwrap_or(default_head_length);
        if key_length == 0 || value_length == 0 {
            return Err(ModelConfigError::Inconsistent(
                "the head dimension is zero".to_owned(),
            ));
        }
        let vocabulary_size = optional_integer("vocab_size")?.or_else(|| {
            file.metadata("tokenizer.ggml.tokens")
                .and_then(|tokens| tokens.as_array())
                .map(|tokens| tokens.len() as u64)
        });
        // The length may be stored as an array of one length per layer.
        let feed_forward_length = match file.metadata(&key("feed_forward_length")) {
            Some(MetadataValue::Array { .. }) => None,
            _ => optional_integer("feed_forward_length")?,
        };
        // The arrays of one value per layer include the prediction layers.
        let mut recurrent = is_hybrid(&architecture)
            .then(|| RecurrentLayers::from_gguf(file, &architecture, block_count))
            .transpose()?;
        let experts = (is_qwen4 || architecture == QWEN35MOE_ARCHITECTURE)
            .then(|| ExpertShape::from_gguf(file, &architecture))
            .transpose()?;
        let hyper_connections = is_qwen4
            .then(|| HyperConnectionShape::from_gguf(file, &architecture))
            .transpose()?;
        let indexer = recurrent
            .as_ref()
            .filter(|_| is_qwen4)
            .map(|recurrent| IndexerShape::from_gguf(file, &architecture, block_count, recurrent))
            .transpose()?;
        if let Some(RecurrentLayers {
            pattern: LayerPattern::PerLayer(layers),
            ..
        }) = &mut recurrent
        {
            layers.truncate(layer_count as usize);
        }
        let ngram = is_qwen4
            .then(|| NgramShape::from_gguf(file, &architecture, layer_count))
            .transpose()?;

        Ok(Self {
            feed_forward_length,
            rope_frequency_base: optional_float("rope.freq_base")?,
            rope_dimension_count: optional_integer("rope.dimension_count")?,
            rms_norm_epsilon: optional_float("attention.layer_norm_rms_epsilon")?,
            architecture,
            layer_count,
            prediction_layer_count,
            context_length,
            embedding_length,
            head_count,
            kv_head_count,
            key_length,
            value_length,
            vocabulary_size,
            recurrent,
            experts,
            hyper_connections,
            indexer,
            ngram,
        })
    }

    /// Number of residual streams.
    pub fn stream_count(&self) -> u64 {
        self.hyper_connections
            .map_or(1, |hyper_connections| hyper_connections.stream_count)
    }

    /// Whether the layers are those of Qwen3.5: Gated DeltaNet or gated
    /// attention.
    pub fn is_hybrid(&self) -> bool {
        is_hybrid(&self.architecture)
    }

    /// Whether the host reference evaluates the architecture.
    pub fn is_host_architecture(&self) -> bool {
        HOST_ARCHITECTURES.contains(&self.architecture.as_str())
    }

    /// Whether the device evaluates the architecture.
    pub fn is_device_architecture(&self) -> bool {
        DEVICE_ARCHITECTURES.contains(&self.architecture.as_str())
    }

    /// Dimensions of layer `layer` if it is recurrent, or `None` if it is an
    /// attention layer.
    pub fn recurrent_layer(&self, layer: u64) -> Option<&DeltaNetShape> {
        self.recurrent
            .as_ref()
            .filter(|recurrent| recurrent.contains(layer))
            .map(|recurrent| &recurrent.shape)
    }

    /// Number of attention layers, each of which holds a key/value cache.
    pub fn attention_layer_count(&self) -> u64 {
        match self.recurrent.as_ref().map(|recurrent| &recurrent.pattern) {
            None => self.layer_count,
            Some(LayerPattern::AttentionInterval(interval)) => self.layer_count / interval,
            Some(LayerPattern::PerLayer(recurrent)) => {
                recurrent.iter().filter(|&&recurrent| !recurrent).count() as u64
            }
        }
    }

    /// Number of recurrent layers.
    pub fn recurrent_layer_count(&self) -> u64 {
        self.layer_count - self.attention_layer_count()
    }

    /// Bytes of recurrent state over all layers: the state matrices and the
    /// convolution histories, that of the n-gram embedding included. Their
    /// size does not depend on the context.
    pub fn recurrent_state_bytes(&self) -> u64 {
        let layers = self.recurrent.as_ref().map_or(0, |recurrent| {
            let shape = recurrent.shape;
            self.recurrent_layer_count()
                * (shape.state_elements() + shape.history_elements()) as u64
        });
        let ngram = self.ngram.as_ref().map_or(0, |ngram| {
            let past_tokens = (ngram.convolution_length - 1) * ngram.ngram_length();
            past_tokens as u64 * self.stream_count() * self.embedding_length
        });
        (layers + ngram) * RECURRENT_STATE_ELEMENT_BYTES
    }

    /// Bytes of recurrent state read and written to generate one token: each
    /// state matrix is read and written once, and of the convolution window
    /// the past tokens are read and the current one is written.
    pub fn recurrent_state_traffic_per_token(&self) -> u64 {
        let layers = self.recurrent.as_ref().map_or(0, |recurrent| {
            let shape = recurrent.shape;
            self.recurrent_layer_count()
                * (2 * shape.state_elements() + shape.convolution_length * shape.channels()) as u64
        });
        let ngram = self.ngram.as_ref().map_or(0, |ngram| {
            ngram.convolution_length as u64 * self.stream_count() * self.embedding_length
        });
        (layers + ngram) * RECURRENT_STATE_ELEMENT_BYTES
    }

    /// Number of query heads that share each key/value head.
    pub fn query_heads_per_kv_head(&self) -> u64 {
        self.head_count / self.kv_head_count
    }

    /// Bytes of key/value cache per token position, over all attention layers, when each
    /// element occupies `element_bytes` bytes.
    pub fn kv_cache_bytes_per_position(&self, element_bytes: u64) -> u64 {
        self.attention_layer_count()
            * self.kv_head_count
            * (self.key_length + self.value_length)
            * element_bytes
    }
}

/// Whether the layers of `architecture` are Gated DeltaNet or gated attention.
fn is_hybrid(architecture: &str) -> bool {
    matches!(
        architecture,
        QWEN35_ARCHITECTURE | QWEN35MOE_ARCHITECTURE | QWEN4_ARCHITECTURE
    )
}

/// Memory traffic and residency of a model, independent of the device.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ModelFootprint {
    /// Total size of the tensor data.
    pub weight_bytes: u64,
    /// Size of the table of the n-gram embedding, which remains in the mapped
    /// file on the host.
    pub ngram_table_bytes: u64,
    /// Bytes of weights read to generate one token. Every weight is read once,
    /// except the token embedding, of which only one row is read, unless it
    /// also serves as the output projection, the table of the n-gram
    /// embedding, of which only a few rows are read, and the routed experts,
    /// of which only those chosen for the token are read.
    pub weight_bytes_per_token: u64,
    /// Bytes of key/value cache per token position, in f16.
    pub kv_cache_bytes_per_position: u64,
    /// The indexer of sparse attention, if any, with the number of attention
    /// layers, each of which has one.
    indexers: Option<(IndexerShape, u64)>,
    /// Greatest number of positions whose keys and values the attention of a
    /// token reads; `None` when it reads all.
    pub attended_positions: Option<u64>,
    /// Bytes of recurrent state, whatever the context.
    pub recurrent_state_bytes: u64,
    /// Bytes of recurrent state read and written to generate one token.
    pub recurrent_state_traffic_per_token: u64,
}

/// Bytes per element of the key/value cache, which is held in f16.
pub const KV_CACHE_ELEMENT_BYTES: u64 = 2;

impl ModelFootprint {
    /// Derives the footprint of the model in `file` with hyperparameters
    /// `config`.
    pub fn new(file: &GgufFile, config: &ModelConfig) -> Self {
        let sizes = file.tensor_sizes();
        let weight_bytes = sizes.iter().sum();
        let embedding_is_streamed = file.tensor(OUTPUT_TENSOR).is_none();
        let weight_bytes_per_token = file
            .tensors
            .iter()
            .zip(&sizes)
            .filter(|(tensor, _)| {
                tensor.name != NGRAM_TABLE_TENSOR
                    && (embedding_is_streamed || tensor.name != TOKEN_EMBEDDING_TENSOR)
            })
            .map(|(tensor, &size)| match &config.experts {
                Some(experts) if tensor.name.ends_with(EXPERT_TENSOR_SUFFIX) => {
                    size / experts.expert_count * experts.used_count
                }
                _ => size,
            })
            .sum();
        let ngram_table_bytes = file
            .tensors
            .iter()
            .zip(&sizes)
            .find(|(tensor, _)| tensor.name == NGRAM_TABLE_TENSOR)
            .map_or(0, |(_, &size)| size);
        Self {
            weight_bytes,
            ngram_table_bytes,
            weight_bytes_per_token,
            kv_cache_bytes_per_position: config.kv_cache_bytes_per_position(KV_CACHE_ELEMENT_BYTES),
            indexers: config.indexer.map(|indexer| {
                let attention_layers = (0..config.layer_count)
                    .filter(|&layer| config.recurrent_layer(layer).is_none())
                    .count() as u64;
                (indexer, attention_layers)
            }),
            attended_positions: config.indexer.map(|indexer| indexer.attended_positions()),
            recurrent_state_bytes: config.recurrent_state_bytes(),
            recurrent_state_traffic_per_token: config.recurrent_state_traffic_per_token(),
        }
    }

    /// Bytes of key/value cache for a context of `context_length` tokens.
    pub fn kv_cache_bytes(&self, context_length: u64) -> u64 {
        self.kv_cache_bytes_per_position * context_length
    }

    /// Bytes of the f32 keys that the indexers of sparse attention retain of
    /// `context_length` tokens; zero while the indexers have no effect.
    pub fn indexer_key_bytes(&self, context_length: u64) -> u64 {
        self.indexers
            .filter(|(indexer, _)| indexer.is_effective(context_length))
            .map_or(0, |(indexer, attention_layers)| {
                let keys = context_length.div_ceil(indexer.block_length) + indexer.block_length - 1;
                attention_layers * keys * indexer.key_length * 4
            })
    }

    /// Device memory required for the weights, the recurrent state, and the
    /// key/value cache and indexer keys of `context_length` tokens; the table
    /// of the n-gram embedding, activations and scratch space are excluded.
    pub fn resident_bytes(&self, context_length: u64) -> u64 {
        self.weight_bytes - self.ngram_table_bytes
            + self.recurrent_state_bytes
            + self.kv_cache_bytes(context_length)
            + self.indexer_key_bytes(context_length)
    }

    /// Upper bound on the generation rate, in tokens per second, at
    /// `bandwidth` bytes per second, when `context_length` tokens precede the
    /// token being generated. Each generated token reads the streamed weights
    /// and the attended part of the key/value cache once, and reads and writes
    /// the recurrent state; compute, launch overhead and imperfect bandwidth
    /// utilisation all lower the attainable rate.
    pub fn generation_ceiling(&self, bandwidth: f64, context_length: u64) -> f64 {
        let attended_positions = self
            .attended_positions
            .map_or(context_length, |limit| context_length.min(limit));
        let bytes_per_token = self.weight_bytes_per_token
            + self.recurrent_state_traffic_per_token
            + self.kv_cache_bytes(attended_positions);
        bandwidth / bytes_per_token as f64
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gguf::GgmlType;
    use crate::gguf::tests::{GgufBuilder, parse};
    use crate::reference::qwen4::tests::qwen4_model;

    fn small_llama(tied: bool) -> GgufBuilder {
        let builder = GgufBuilder::new()
            .string("general.architecture", "llama")
            .u32("llama.block_count", 2)
            .u32("llama.context_length", 256)
            .u32("llama.embedding_length", 64)
            .u32("llama.feed_forward_length", 128)
            .u32("llama.attention.head_count", 4)
            .u32("llama.attention.head_count_kv", 2)
            .string_array("tokenizer.ggml.tokens", &["a", "b", "c", "d"])
            .tensor(TOKEN_EMBEDDING_TENSOR, &[64, 4], GgmlType::F16)
            .tensor("blk.0.attn_q.weight", &[64, 64], GgmlType::Q8_0);
        if tied {
            builder
        } else {
            builder.tensor(OUTPUT_TENSOR, &[64, 4], GgmlType::F16)
        }
    }

    #[test]
    fn reads_hyperparameters() {
        let file = parse(&small_llama(false).build()).unwrap();
        let config = ModelConfig::from_gguf(&file).unwrap();
        assert_eq!(config.layer_count, 2);
        assert_eq!(config.head_count, 4);
        assert_eq!(config.kv_head_count, 2);
        assert_eq!(config.key_length, 16);
        assert_eq!(config.query_heads_per_kv_head(), 2);
        assert_eq!(config.vocabulary_size, Some(4));
        assert_eq!(config.feed_forward_length, Some(128));
        assert!(config.is_host_architecture() && config.is_device_architecture());
        assert_eq!(config.recurrent, None);
        assert_eq!(config.recurrent_layer(0), None);
        // 2 layers x 2 heads x (16 + 16) x 2 bytes.
        assert_eq!(config.kv_cache_bytes_per_position(2), 256);
    }

    /// The hyperparameters of Qwen3.5 0.8B, with those of `omitted` left out.
    fn qwen35(omitted: &str) -> GgufBuilder {
        [
            ("block_count", 24),
            ("context_length", 262_144),
            ("embedding_length", 1024),
            ("attention.head_count", 8),
            ("attention.head_count_kv", 2),
            ("attention.key_length", 256),
            ("attention.value_length", 256),
            ("ssm.conv_kernel", 4),
            ("ssm.group_count", 16),
            ("ssm.inner_size", 2048),
            ("ssm.state_size", 128),
            ("ssm.time_step_rank", 16),
            ("full_attention_interval", 4),
        ]
        .into_iter()
        .filter(|&(suffix, _)| suffix != omitted)
        .fold(
            GgufBuilder::new().string("general.architecture", "qwen35"),
            |builder, (suffix, value)| builder.u32(&format!("qwen35.{suffix}"), value),
        )
    }

    #[test]
    fn reads_recurrent_layers() {
        let file = parse(&qwen35("").build()).unwrap();
        let config = ModelConfig::from_gguf(&file).unwrap();
        assert!(config.is_host_architecture() && config.is_device_architecture());
        let attention_layers: Vec<u64> = (0..24)
            .filter(|&layer| config.recurrent_layer(layer).is_none())
            .collect();
        assert_eq!(attention_layers, [3, 7, 11, 15, 19, 23]);
        assert_eq!(config.attention_layer_count(), 6);
        assert_eq!(config.recurrent_layer_count(), 18);
        // 6 layers x 2 heads x (256 + 256) x 2 bytes.
        assert_eq!(config.kv_cache_bytes_per_position(2), 12_288);
        // Per layer, 16 matrices of 128 x 128 and 3 tokens of 6144 channels.
        let matrices = 18 * 16 * 128 * 128 * 4;
        let channels = 18 * 6144 * 4;
        assert_eq!(config.recurrent_state_bytes(), matrices + 3 * channels);
        assert_eq!(
            config.recurrent_state_traffic_per_token(),
            2 * matrices + 4 * channels
        );
    }

    #[test]
    fn flags_per_layer_take_precedence_over_the_interval() {
        let flags = |count: usize| -> Vec<bool> { (0..count).map(|layer| layer != 5).collect() };
        for omitted in ["", "full_attention_interval"] {
            let builder =
                qwen35(omitted).bool_array("qwen35.attention.recurrent_layers", &flags(24));
            let config = ModelConfig::from_gguf(&parse(&builder.build()).unwrap()).unwrap();
            let attention_layers: Vec<u64> = (0..24)
                .filter(|&layer| config.recurrent_layer(layer).is_none())
                .collect();
            assert_eq!(attention_layers, [5]);
            assert_eq!(config.attention_layer_count(), 1);
            assert_eq!(config.recurrent_layer_count(), 23);
        }
        let builder = qwen35("").bool_array("qwen35.attention.recurrent_layers", &flags(23));
        assert!(matches!(
            ModelConfig::from_gguf(&parse(&builder.build()).unwrap()),
            Err(ModelConfigError::Inconsistent(_))
        ));
        let builder = qwen35("").u32("qwen35.attention.recurrent_layers", 1);
        assert!(matches!(
            ModelConfig::from_gguf(&parse(&builder.build()).unwrap()),
            Err(ModelConfigError::WrongType(_))
        ));
    }

    #[test]
    fn rejects_incomplete_or_inconsistent_recurrent_layers() {
        for suffix in ["ssm.state_size", "full_attention_interval"] {
            let file = parse(&qwen35(suffix).build()).unwrap();
            assert_eq!(
                ModelConfig::from_gguf(&file),
                Err(ModelConfigError::MissingKey(format!("qwen35.{suffix}")))
            );
        }
        // An interval of zero, value heads that the inner size does not
        // hold, and value heads that the key heads do not divide.
        for (suffix, value) in [
            ("full_attention_interval", 0),
            ("ssm.inner_size", 1024),
            ("ssm.group_count", 5),
        ] {
            let file = parse(
                &qwen35(suffix)
                    .u32(&format!("qwen35.{suffix}"), value)
                    .build(),
            )
            .unwrap();
            assert!(
                matches!(
                    ModelConfig::from_gguf(&file),
                    Err(ModelConfigError::Inconsistent(_))
                ),
                "{suffix}"
            );
        }
        let file = parse(&qwen35("").u32("qwen35.nextn_predict_layers", 1).build()).unwrap();
        assert!(matches!(
            ModelConfig::from_gguf(&file),
            Err(ModelConfigError::Unsupported(_))
        ));
    }

    /// The dimensions of the mixtures of experts of Qwen3.6 35B-A3B, that of
    /// key `replaced` being `value`.
    fn qwen35moe(replaced: &str, value: Option<u32>) -> GgufBuilder {
        [
            ("block_count", 4),
            ("context_length", 262_144),
            ("embedding_length", 256),
            ("attention.head_count", 16),
            ("ssm.conv_kernel", 4),
            ("ssm.group_count", 16),
            ("ssm.inner_size", 4096),
            ("ssm.state_size", 128),
            ("ssm.time_step_rank", 32),
            ("full_attention_interval", 4),
            ("expert_count", 256),
            ("expert_used_count", 8),
            ("expert_feed_forward_length", 512),
            ("expert_shared_feed_forward_length", 512),
        ]
        .into_iter()
        .filter_map(|(suffix, default)| {
            let value = if suffix == replaced { value? } else { default };
            Some((suffix, value))
        })
        .fold(
            GgufBuilder::new().string("general.architecture", QWEN35MOE_ARCHITECTURE),
            |builder, (suffix, value)| builder.u32(&format!("qwen35moe.{suffix}"), value),
        )
    }

    #[test]
    fn reads_experts_and_counts_only_those_used() {
        let builder = qwen35moe("", None)
            .tensor(TOKEN_EMBEDDING_TENSOR, &[256, 4], GgmlType::F16)
            .tensor(OUTPUT_TENSOR, &[256, 4], GgmlType::F16)
            .tensor("blk.0.ffn_gate_inp.weight", &[256, 256], GgmlType::F32)
            .tensor("blk.0.ffn_up_exps.weight", &[256, 512, 256], GgmlType::Q4_K)
            .tensor("blk.0.ffn_up_shexp.weight", &[256, 512], GgmlType::Q8_0);
        let file = parse(&builder.build()).unwrap();
        let config = ModelConfig::from_gguf(&file).unwrap();
        assert_eq!(
            config.experts,
            Some(ExpertShape {
                expert_count: 256,
                used_count: 8,
                feed_forward_length: 512,
                shared_feed_forward_length: 512,
            })
        );
        assert!(config.is_hybrid() && config.recurrent_layer_count() == 3);
        assert!(config.is_host_architecture() && config.is_device_architecture());

        let embedding = 256 * 4 * 2;
        let router = 256 * 256 * 4;
        let expert = 512 * 144;
        let shared = 512 * 8 * 34;
        let footprint = ModelFootprint::new(&file, &config);
        assert_eq!(
            footprint.weight_bytes,
            2 * embedding + router + 256 * expert + shared
        );
        assert_eq!(
            footprint.weight_bytes_per_token,
            embedding + router + 8 * expert + shared
        );
    }

    #[test]
    fn rejects_incomplete_or_inconsistent_experts() {
        let file = parse(&qwen35moe("expert_used_count", None).build()).unwrap();
        assert_eq!(
            ModelConfig::from_gguf(&file),
            Err(ModelConfigError::MissingKey(
                "qwen35moe.expert_used_count".to_owned()
            ))
        );
        for (suffix, value) in [
            ("expert_used_count", 0),
            ("expert_used_count", 257),
            ("expert_feed_forward_length", 0),
        ] {
            let file = parse(&qwen35moe(suffix, Some(value)).build()).unwrap();
            assert!(
                matches!(
                    ModelConfig::from_gguf(&file),
                    Err(ModelConfigError::Inconsistent(_))
                ),
                "{suffix} = {value}"
            );
        }
    }

    #[test]
    fn reads_the_dimensions_of_qwen4() {
        let file = parse(&qwen4_model(true).build()).unwrap();
        let config = ModelConfig::from_gguf(&file).unwrap();
        assert!(config.is_host_architecture() && config.is_device_architecture());
        assert_eq!(config.stream_count(), 3);
        assert_eq!(
            config.hyper_connections,
            Some(HyperConnectionShape {
                stream_count: 3,
                rank: 16
            })
        );
        assert_eq!(
            config.indexer,
            Some(IndexerShape {
                head_count: 3,
                key_length: 16,
                block_length: 2,
                block_count: 2
            })
        );
        // Of 5 tokens at most two blocks of two are complete, and both are
        // chosen.
        let indexer = config.indexer.unwrap();
        assert!(!indexer.is_effective(5) && indexer.is_effective(6));
        let ngram = config.ngram.as_ref().unwrap();
        assert_eq!(
            (ngram.layer, ngram.heads.len(), ngram.row_length),
            (0, 4, 4)
        );
        // One recurrent layer: 16 matrices of 16 x 16 and 3 tokens of 512
        // channels; and, for the n-gram embedding, whose convolution of 2
        // tokens is dilated by 3, 3 tokens of 3 streams of 16.
        assert_eq!(
            config.recurrent_state_bytes(),
            4 * (16 * 16 * 16 + 3 * 512 + 3 * 48)
        );

        // The table of 48 rows of 4 elements stays on the host, and attention
        // reads at most 2 blocks of 2 tokens and an incomplete one.
        let footprint = ModelFootprint::new(&file, &config);
        assert_eq!(footprint.ngram_table_bytes, 768);
        assert_eq!(footprint.attended_positions, Some(5));
        assert_eq!(
            footprint.resident_bytes(0),
            footprint.weight_bytes - 768 + footprint.recurrent_state_bytes
        );
        // Of 16 tokens 8 block keys and one open key, of 16 f32.
        assert_eq!(footprint.indexer_key_bytes(5), 0);
        assert_eq!(footprint.indexer_key_bytes(16), 9 * 64);
        let ceiling = |context| footprint.generation_ceiling(1.0e9, context);
        assert!(ceiling(4) > ceiling(5));
        assert_eq!(ceiling(5), ceiling(16));
    }

    #[test]
    fn rejects_inconsistent_dimensions_of_qwen4() {
        for (suffix, value) in [
            ("hyper_connection.count", 1),
            ("hyper_connection.low_rank", 0),
            ("attention.indexer.top_k", 5),
            ("attention.indexer.head_count", 0),
            ("ple.ngram_size", 2),
            ("ple.heads_per_ngram", 3),
            ("ple.conv_kernel", 0),
        ] {
            let key = format!("{QWEN4_ARCHITECTURE}.{suffix}");
            let builder = qwen4_model(true).without(&key);
            let file = parse(&builder.build()).unwrap();
            assert!(
                matches!(
                    ModelConfig::from_gguf(&file),
                    Err(ModelConfigError::MissingKey(missing)) if missing == key
                ),
                "{suffix} absent"
            );
            let builder = qwen4_model(true).without(&key).u32(&key, value);
            let file = parse(&builder.build()).unwrap();
            assert!(
                matches!(
                    ModelConfig::from_gguf(&file),
                    Err(ModelConfigError::Inconsistent(_))
                ),
                "{suffix} = {value}"
            );
        }
        for (suffix, values) in [
            ("attention.compress_ratios", &[0, 1][..]),
            ("attention.compress_ratios", &[2]),
            ("ple.layers", &[0, 1]),
        ] {
            let key = format!("{QWEN4_ARCHITECTURE}.{suffix}");
            let builder = qwen4_model(true).without(&key).u64_array(&key, values);
            let file = parse(&builder.build()).unwrap();
            assert!(
                matches!(
                    ModelConfig::from_gguf(&file),
                    Err(ModelConfigError::Unsupported(_))
                ),
                "{suffix} = {values:?}"
            );
        }
    }

    #[test]
    fn excludes_untied_embedding_from_streamed_weights() {
        let embedding = 64 * 4 * 2;
        let query = 64 * 2 * 34;

        let untied = parse(&small_llama(false).build()).unwrap();
        let footprint = ModelFootprint::new(&untied, &ModelConfig::from_gguf(&untied).unwrap());
        assert_eq!(footprint.weight_bytes, 2 * embedding + query);
        assert_eq!(footprint.weight_bytes_per_token, embedding + query);

        let tied = parse(&small_llama(true).build()).unwrap();
        let footprint = ModelFootprint::new(&tied, &ModelConfig::from_gguf(&tied).unwrap());
        assert_eq!(footprint.weight_bytes_per_token, embedding + query);
        assert_eq!(footprint.resident_bytes(10), embedding + query + 2560);
        let ceiling = footprint.generation_ceiling(1.0e9, 0);
        assert_eq!(ceiling, 1.0e9 / (embedding + query) as f64);
    }

    #[test]
    fn rejects_values_of_the_wrong_type() {
        // An integer base frequency, a negative count, a floating-point
        // dimension and a list of head counts, each under an optional key.
        let mut head_counts = 4_u32.to_le_bytes().to_vec();
        head_counts.extend_from_slice(&1_u64.to_le_bytes());
        head_counts.extend_from_slice(&2_u32.to_le_bytes());
        let cases = [
            (
                "llama.rope.freq_base",
                4,
                1_000_000_u32.to_le_bytes().to_vec(),
            ),
            ("llama.vocab_size", 5, (-1_i32).to_le_bytes().to_vec()),
            (
                "llama.attention.key_length",
                6,
                16.0_f32.to_le_bytes().to_vec(),
            ),
            ("llama.attention.value_length", 9, head_counts),
        ];
        for (key, type_code, payload) in cases {
            let file = parse(&small_llama(true).raw(key, type_code, payload).build()).unwrap();
            let error = ModelConfig::from_gguf(&file).unwrap_err();
            assert!(
                matches!(&error, ModelConfigError::WrongType(error) if error.key == key),
                "{key}: {error:?}"
            );
        }
    }

    #[test]
    fn accepts_feed_forward_lengths_per_layer() {
        let mut lengths = 4_u32.to_le_bytes().to_vec();
        lengths.extend_from_slice(&1_u64.to_le_bytes());
        lengths.extend_from_slice(&128_u32.to_le_bytes());
        let file = parse(
            &GgufBuilder::new()
                .string("general.architecture", "llama")
                .u32("llama.block_count", 1)
                .u32("llama.context_length", 1)
                .u32("llama.embedding_length", 64)
                .u32("llama.attention.head_count", 4)
                .raw("llama.feed_forward_length", 9, lengths)
                .build(),
        )
        .unwrap();
        let config = ModelConfig::from_gguf(&file).unwrap();
        assert_eq!(config.feed_forward_length, None);
    }

    #[test]
    fn rejects_missing_and_inconsistent_hyperparameters() {
        let file = parse(&GgufBuilder::new().build()).unwrap();
        assert_eq!(
            ModelConfig::from_gguf(&file),
            Err(ModelConfigError::MissingArchitecture)
        );

        let file = parse(
            &GgufBuilder::new()
                .string("general.architecture", "llama")
                .build(),
        )
        .unwrap();
        assert_eq!(
            ModelConfig::from_gguf(&file),
            Err(ModelConfigError::MissingKey("llama.block_count".to_owned()))
        );

        let file = parse(
            &GgufBuilder::new()
                .string("general.architecture", "llama")
                .u32("llama.block_count", 1)
                .u32("llama.context_length", 1)
                .u32("llama.embedding_length", 64)
                .u32("llama.attention.head_count", 4)
                .u32("llama.attention.head_count_kv", 3)
                .build(),
        )
        .unwrap();
        assert!(matches!(
            ModelConfig::from_gguf(&file),
            Err(ModelConfigError::Inconsistent(_))
        ));
    }
}
