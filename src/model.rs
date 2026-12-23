//! Transformer hyperparameters read from GGUF metadata, and the memory and
//! bandwidth a model requires.
//!
//! GGUF stores hyperparameters under keys prefixed by the architecture name,
//! for example `llama.block_count`. The keys read here are common to the
//! decoder-only architectures of the Llama family (`llama`, `qwen2` and
//! others that share the same tensor layout).

use std::fmt;

use crate::gguf::{GgufFile, MetadataTypeError, MetadataValue};

/// Architectures that the first milestone of the inference engine targets.
pub const TARGET_ARCHITECTURES: &[&str] = &["llama", "qwen2"];

/// Name of the token-embedding tensor in the GGUF tensor-naming convention.
pub const TOKEN_EMBEDDING_TENSOR: &str = "token_embd.weight";

/// Name of the output (logit) projection tensor. When absent, the output
/// projection reuses the token embedding (tied embeddings).
pub const OUTPUT_TENSOR: &str = "output.weight";

/// Failure to derive a [`ModelConfig`] from GGUF metadata.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ModelConfigError {
    /// `general.architecture` is absent or not a string.
    MissingArchitecture,
    /// A required key is absent.
    MissingKey(String),
    /// A key, required or optional, holds a value of the wrong type.
    WrongType(MetadataTypeError),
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

/// Hyperparameters of a decoder-only transformer.
#[derive(Clone, Debug, PartialEq)]
pub struct ModelConfig {
    pub architecture: String,
    /// Number of transformer layers (`block_count`).
    pub layer_count: u64,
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

        let layer_count = integer("block_count")?;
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

        Ok(Self {
            feed_forward_length,
            rope_frequency_base: optional_float("rope.freq_base")?,
            rope_dimension_count: optional_integer("rope.dimension_count")?,
            rms_norm_epsilon: optional_float("attention.layer_norm_rms_epsilon")?,
            architecture,
            layer_count,
            context_length,
            embedding_length,
            head_count,
            kv_head_count,
            key_length,
            value_length,
            vocabulary_size,
        })
    }

    /// Whether the architecture is one the first milestone targets.
    pub fn is_target_architecture(&self) -> bool {
        TARGET_ARCHITECTURES.contains(&self.architecture.as_str())
    }

    /// Number of query heads that share each key/value head.
    pub fn query_heads_per_kv_head(&self) -> u64 {
        self.head_count / self.kv_head_count
    }

    /// Bytes of key/value cache per token position, over all layers, when each
    /// element occupies `element_bytes` bytes.
    pub fn kv_cache_bytes_per_position(&self, element_bytes: u64) -> u64 {
        self.layer_count
            * self.kv_head_count
            * (self.key_length + self.value_length)
            * element_bytes
    }
}

/// Memory traffic and residency of a model, independent of the device.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ModelFootprint {
    /// Total size of the tensor data.
    pub weight_bytes: u64,
    /// Bytes of weights read to generate one token. Every weight is read once,
    /// except the token embedding, of which only one row is read, unless it
    /// also serves as the output projection.
    pub weight_bytes_per_token: u64,
    /// Bytes of key/value cache per token position, in f16.
    pub kv_cache_bytes_per_position: u64,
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
            .filter(|(tensor, _)| embedding_is_streamed || tensor.name != TOKEN_EMBEDDING_TENSOR)
            .map(|(_, size)| size)
            .sum();
        Self {
            weight_bytes,
            weight_bytes_per_token,
            kv_cache_bytes_per_position: config.kv_cache_bytes_per_position(KV_CACHE_ELEMENT_BYTES),
        }
    }

    /// Bytes of key/value cache for a context of `context_length` tokens.
    pub fn kv_cache_bytes(&self, context_length: u64) -> u64 {
        self.kv_cache_bytes_per_position * context_length
    }

    /// Device memory required for the weights and a key/value cache of
    /// `context_length` tokens; activations and scratch space are excluded.
    pub fn resident_bytes(&self, context_length: u64) -> u64 {
        self.weight_bytes + self.kv_cache_bytes(context_length)
    }

    /// Upper bound on the generation rate, in tokens per second, at
    /// `bandwidth` bytes per second, when `context_length` tokens precede the
    /// token being generated. Each generated token reads the streamed weights
    /// and the whole key/value cache once; compute, launch overhead and
    /// imperfect bandwidth utilisation all lower the attainable rate.
    pub fn generation_ceiling(&self, bandwidth: f64, context_length: u64) -> f64 {
        let bytes_per_token = self.weight_bytes_per_token + self.kv_cache_bytes(context_length);
        bandwidth / bytes_per_token as f64
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gguf::GgmlType;
    use crate::gguf::tests::{GgufBuilder, parse};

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
        assert!(config.is_target_architecture());
        // 2 layers x 2 heads x (16 + 16) x 2 bytes.
        assert_eq!(config.kv_cache_bytes_per_position(2), 256);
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
