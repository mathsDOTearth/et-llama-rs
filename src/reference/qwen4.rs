//! The parts of the forward pass that only Qwen 4 has: hyper-connections,
//! the indexer of sparse attention and the n-gram embedding.
//!
//! **Hyper-connections.** The residual consists of `n` streams, each starting
//! as the token embedding. In place of `x = x + f(rms_norm(x) * norm)`, each
//! part `f` of a layer, and the output projection, reads a gated mean of the
//! streams, and `f` updates each stream by a weight of its own:
//!
//! ```text
//! h[s] = rms_norm(x[s]) * norm[s]                    (h: all h[s] in sequence)
//! gate = sigmoid(Wup silu(Wdown h / n))              (an element for each of h)
//! i    = 2 sigmoid(Winject h / n)                    (an element per stream)
//! x[s] = x[s] + i[s] f(sum over s of gate[s] h[s] / n)
//! ```
//!
//! **Sparse attention.** The indexer gives each complete block of consecutive
//! tokens one key, the normalised mean of a projection of its tokens. A token
//! attends only to the blocks whose keys score highest against its indexer
//! queries, and to the tokens of the incomplete block to which it belongs.
//! While there are no more complete blocks than may be chosen, this is the
//! attention over every earlier token.
//!
//! **N-gram embedding.** At the input of one layer, the rows `e` that the
//! preceding tokens select from a table ([`crate::ngram`]) are added to the
//! streams, once directly and once through a convolution over earlier tokens:
//!
//! ```text
//! s[i] = (rms_norm(Wkey e)[i] * k[i]) . (rms_norm(x[i]) * q[i]) / sqrt(length)
//! g[i] = sigmoid(sign(s[i]) sqrt(|s[i]|)) Wvalue e
//! x[i] = x[i] + g[i] + silu(convolution(rms_norm(g[i]) * c[i]))
//! ```

use super::{
    ReferenceError, ReferenceModel, add_in_place, rms_norm, rms_norm_heads, routing_margin,
    sigmoid, silu,
};
use crate::delta_net::ConvolutionHistory;
use crate::model::{HyperConnectionShape, IndexerShape, ModelConfig, NGRAM_TABLE_TENSOR};
use crate::ngram::NgramShape;
use crate::weights::{Matrix, ModelWeights, WeightsError};

/// Least magnitude of the score of an n-gram embedding before its square root
/// is taken, as in llama.cpp.
const SMALLEST_GATE_SCORE: f32 = 1e-6;

/// Weights that mix the residual streams into the input of one part of a
/// layer.
#[derive(Clone, Copy, Debug)]
pub struct StreamMixer {
    /// Projection of all streams to the low-rank vector from which the gates
    /// derive.
    pub down: Matrix,
    /// Projection of the low-rank vector to the gate of every element.
    pub up: Matrix,
    /// Projection of all streams to the weight with which the output of the
    /// part is added to each; absent before the output projection, which adds
    /// nothing to the residual.
    pub inject: Option<Matrix>,
}

impl StreamMixer {
    /// Locates the matrices of the mixer named by `prefix`, whose names `name`
    /// derives from their suffixes.
    pub(super) fn load(
        weights: &ModelWeights,
        embedding_length: usize,
        shape: &HyperConnectionShape,
        prefix: &str,
        injects: bool,
        name: &mut impl FnMut(&str) -> String,
    ) -> Result<Self, WeightsError> {
        let stream_count = shape.stream_count as usize;
        let rank = shape.rank as usize;
        let width = stream_count * embedding_length;
        let up = weights.matrix(&name(&format!("{prefix}_up.weight")), rank, width)?;
        let down_name = name(&format!("{prefix}_down.weight"));
        let (down, inject) = if injects {
            let (down, inject) = weights.joined_matrices(
                &name(&format!("{prefix}_down_inject.weight")),
                [&down_name, &name(&format!("{prefix}_inject.weight"))],
                width,
                [rank, stream_count],
            )?;
            (down, Some(inject))
        } else {
            (weights.matrix(&down_name, width, rank)?, None)
        };
        Ok(Self { down, up, inject })
    }
}

/// Weights of the indexer of a sparse attention layer.
pub struct Indexer {
    pub shape: IndexerShape,
    pub query: Matrix,
    pub key: Matrix,
    /// Weight of the RMS normalisation of each query head.
    pub query_norm: Vec<f32>,
    /// Weight of the RMS normalisation of the key of each block.
    pub key_norm: Vec<f32>,
}

impl Indexer {
    /// Locates the tensors of the indexer of one layer.
    pub(super) fn load(
        weights: &ModelWeights,
        embedding_length: usize,
        shape: IndexerShape,
        name: &mut impl FnMut(&str) -> String,
    ) -> Result<Self, WeightsError> {
        let key_length = shape.key_length as usize;
        let query_width = shape.head_count as usize * key_length;
        Ok(Self {
            shape,
            query: weights.matrix(
                &name("indexer.q_proj.weight"),
                embedding_length,
                query_width,
            )?,
            key: weights.matrix(&name("indexer.k_proj.weight"), embedding_length, key_length)?,
            query_norm: weights.vector(&name("indexer.q_norm.weight"), key_length)?,
            key_norm: weights.vector(&name("indexer.k_norm.weight"), key_length)?,
        })
    }
}

/// What the indexer of one layer retains of the earlier tokens.
#[derive(Clone, Default)]
pub(super) struct IndexerState {
    /// Projected keys of the tokens of the incomplete block.
    open_keys: Vec<f32>,
    /// Keys of the complete blocks, normalised and rotated.
    block_keys: Vec<f32>,
}

/// A copy of what later tokens alter in an [`IndexerState`].
pub(super) struct SavedIndexerState {
    open_keys: Vec<f32>,
    /// Elements of the keys of the complete blocks, to which later tokens
    /// only append.
    block_key_elements: usize,
}

impl IndexerState {
    pub(super) fn save(&self) -> SavedIndexerState {
        SavedIndexerState {
            open_keys: self.open_keys.clone(),
            block_key_elements: self.block_keys.len(),
        }
    }

    /// Returns to the state from which `saved` was made, of the same
    /// sequence.
    pub(super) fn restore(&mut self, saved: &SavedIndexerState) {
        self.open_keys.clone_from(&saved.open_keys);
        self.block_keys.truncate(saved.block_key_elements);
    }
}

/// Weights of the n-gram embedding.
pub struct NgramEmbedding {
    pub shape: NgramShape,
    /// The table, of which each hash head selects one row for a token.
    pub table: Matrix,
    /// Projection of the selected rows to a key for each residual stream.
    pub key: Matrix,
    /// Projection of the selected rows to the vector added to the streams.
    pub value: Matrix,
    /// Weight of the RMS normalisation of the key of each stream.
    pub key_norm: Vec<f32>,
    /// Weight of the RMS normalisation of each stream, which serves as query.
    pub query_norm: Vec<f32>,
    /// Weight of the RMS normalisation before the convolution.
    pub convolution_norm: Vec<f32>,
    /// Kernel of the depthwise convolution, the weights of each channel
    /// contiguous, that of the oldest token first. Consecutive weights apply
    /// to tokens [`NgramShape::ngram_length`] apart.
    pub convolution: Vec<f32>,
}

impl NgramEmbedding {
    /// Locates the tensors of the n-gram embedding, those of its layer being
    /// named by `name`.
    pub(super) fn load(
        weights: &ModelWeights,
        config: &ModelConfig,
        shape: &NgramShape,
        name: &mut impl FnMut(&str) -> String,
    ) -> Result<Self, ReferenceError> {
        let embedding_length = config.embedding_length as usize;
        let width = config.stream_count() as usize * embedding_length;
        let row_count = weights
            .tensor_info(NGRAM_TABLE_TENSOR)?
            .dimensions
            .get(1)
            .copied()
            .unwrap_or(0);
        if row_count < shape.addressed_rows() {
            return Err(ReferenceError::Unsupported(format!(
                "a table of {row_count} n-gram rows, of which {} are addressed",
                shape.addressed_rows()
            )));
        }
        let kernel = weights.matrix(&name("ple_conv1d.weight"), shape.convolution_length, width)?;
        let input_length = shape.embedding_length();
        Ok(Self {
            shape: shape.clone(),
            table: weights.matrix(NGRAM_TABLE_TENSOR, shape.row_length, row_count as usize)?,
            key: weights.matrix(&name("ple_key.weight"), input_length, width)?,
            value: weights.matrix(&name("ple_value.weight"), input_length, embedding_length)?,
            key_norm: weights.vector(&name("ple_norm_key.weight"), width)?,
            query_norm: weights.vector(&name("ple_norm_query.weight"), width)?,
            convolution_norm: weights.vector(&name("ple_norm_conv.weight"), width)?,
            convolution: kernel.dequantise(weights),
        })
    }

    /// Writes to `output` the rows of the table that `token`, whose
    /// predecessors are `preceding`, the most recent last, selects:
    /// [`NgramShape::embedding_length`] elements.
    pub fn embed(&self, weights: &ModelWeights, preceding: &[u32], token: u32, output: &mut [f32]) {
        debug_assert_eq!(output.len(), self.shape.embedding_length());
        for (row, output) in self
            .shape
            .rows(preceding, token)
            .into_iter()
            .zip(output.chunks_exact_mut(self.shape.row_length))
        {
            self.table.dequantise_row(weights, row as usize, output);
        }
    }

    /// The convolution history before the first token.
    pub(super) fn history(&self) -> ConvolutionHistory {
        ConvolutionHistory::dilated(
            self.key.output_length,
            self.shape.convolution_length,
            self.shape.ngram_length(),
        )
    }
}

impl ReferenceModel {
    /// Applies [`rms_norm`] to each residual stream of `streams`, with an
    /// element of `weight` for each of theirs.
    fn normalise_streams(&self, streams: &[f32], weight: &[f32]) -> Vec<f32> {
        let mut normalised = vec![0.0; streams.len()];
        for ((stream, weight), normalised) in streams
            .chunks_exact(self.embedding_length)
            .zip(weight.chunks_exact(self.embedding_length))
            .zip(normalised.chunks_exact_mut(self.embedding_length))
        {
            rms_norm(stream, weight, self.rms_norm_epsilon, normalised);
        }
        normalised
    }

    /// Writes to `output` the input that one part of a layer reads from
    /// `residual`: its RMS normalisation or, with hyper-connections, the gated
    /// mean of its normalised streams.
    ///
    /// Returns the weights with which the output of the part is to be added
    /// to each stream; empty for a residual of one stream, to which it is
    /// added unscaled.
    pub(super) fn read_residual(
        &self,
        residual: &[f32],
        norm: &[f32],
        mixer: Option<&StreamMixer>,
        output: &mut [f32],
    ) -> Vec<f32> {
        let Some(mixer) = mixer else {
            rms_norm(residual, norm, self.rms_norm_epsilon, output);
            return Vec::new();
        };
        let streams = self.normalise_streams(residual, norm);
        let mean = output.len() as f32 / residual.len() as f32;
        // The two projections of the streams form one device product.
        let product: Vec<&Matrix> = [Some(&mixer.down), mixer.inject.as_ref()]
            .into_iter()
            .flatten()
            .collect();
        let project = |matrix: &Matrix| {
            let mut projected = vec![0.0; matrix.output_length];
            self.multiply(matrix, &product, &streams, &mut projected);
            projected.iter().map(|x| x * mean).collect::<Vec<f32>>()
        };
        let mut low_rank = project(&mixer.down);
        for x in &mut low_rank {
            *x = silu(*x);
        }
        let gates = self.project(&mixer.up, &low_rank);
        output.fill(0.0);
        for (stream, gates) in streams
            .chunks_exact(output.len())
            .zip(gates.chunks_exact(output.len()))
        {
            for ((out, x), gate) in output.iter_mut().zip(stream).zip(gates) {
                *out += x * sigmoid(*gate) * mean;
            }
        }
        mixer.inject.as_ref().map_or_else(Vec::new, |inject| {
            project(inject).iter().map(|&x| 2.0 * sigmoid(x)).collect()
        })
    }

    /// Adds `addend`, the output of one part of a layer, to `residual` with
    /// the weights that [`Self::read_residual`] returned.
    pub(super) fn update_residual(
        &self,
        residual: &mut [f32],
        addend: &[f32],
        stream_weights: &[f32],
    ) {
        if stream_weights.is_empty() {
            add_in_place(residual, addend);
            return;
        }
        for (stream, weight) in residual.chunks_exact_mut(addend.len()).zip(stream_weights) {
            for (x, addend) in stream.iter_mut().zip(addend) {
                *x += weight * addend;
            }
        }
    }

    /// The positions, in ascending order, to which the token at `position`
    /// attends, `input` being its normalised residual. The state of the
    /// indexer is first extended by the token.
    ///
    /// A block may be chosen from its last token on. Of blocks of equal score
    /// the earlier is preferred.
    ///
    /// The second value is the [`routing_margin`] of the scores: the
    /// difference between the smallest score chosen and the largest of the
    /// others. It is infinite when every block is chosen, or when the two are
    /// zero: every head then rejects both blocks, and their order decides.
    pub(super) fn choose_positions(
        &self,
        indexer: &Indexer,
        state: &mut IndexerState,
        position: usize,
        input: &[f32],
    ) -> (Vec<usize>, f32) {
        let key_length = indexer.key_norm.len();
        let block_length = indexer.shape.block_length as usize;
        state.open_keys.extend(self.project(&indexer.key, input));
        if state.open_keys.len() == block_length * key_length {
            let mut mean = vec![0.0; key_length];
            for key in state.open_keys.chunks_exact(key_length) {
                add_in_place(&mut mean, key);
            }
            for x in &mut mean {
                *x /= block_length as f32;
            }
            rms_norm_heads(&mut mean, &indexer.key_norm, self.rms_norm_epsilon);
            // The key of a block is placed at the position of its first token.
            self.rope
                .apply(&mut mean, key_length, position + 1 - block_length);
            state.block_keys.extend(mean);
            state.open_keys.clear();
        }

        let complete_blocks = state.block_keys.len() / key_length;
        let block_count = indexer.shape.block_count as usize;
        let mut chosen: Vec<usize> = (0..complete_blocks).collect();
        let mut margin = f32::INFINITY;
        if complete_blocks > block_count {
            let mut query = self.project(&indexer.query, input);
            rms_norm_heads(&mut query, &indexer.query_norm, self.rms_norm_epsilon);
            self.rope.apply(&mut query, key_length, position);
            // The scale 1 / sqrt(key length) does not alter the order.
            let scores: Vec<f32> = state
                .block_keys
                .chunks_exact(key_length)
                .map(|key| {
                    query
                        .chunks_exact(key_length)
                        .map(|head| {
                            let product: f32 = head.iter().zip(key).map(|(q, k)| q * k).sum();
                            product.max(0.0)
                        })
                        .sum()
                })
                .collect();
            chosen.sort_by(|&left, &right| scores[right].total_cmp(&scores[left]));
            if scores[chosen[block_count - 1]] > 0.0 {
                margin = routing_margin(&scores, block_count);
            }
            chosen.truncate(block_count);
            chosen.sort_unstable();
        }
        let positions = chosen
            .into_iter()
            .flat_map(|block| block * block_length..(block + 1) * block_length)
            .chain(complete_blocks * block_length..position + 1)
            .collect();
        (positions, margin)
    }

    /// Adds the n-gram embedding of `token`, whose predecessors are
    /// `preceding`, the most recent last, to every stream of `residual`.
    pub(super) fn inject_ngrams(
        &self,
        ngram: &NgramEmbedding,
        history: &mut ConvolutionHistory,
        preceding: &[u32],
        token: u32,
        residual: &mut [f32],
    ) {
        let mut selected = vec![0.0; ngram.shape.embedding_length()];
        ngram.embed(&self.weights, preceding, token, &mut selected);
        let keys = self.normalise_streams(&self.project(&ngram.key, &selected), &ngram.key_norm);
        let queries = self.normalise_streams(residual, &ngram.query_norm);
        let value = self.project(&ngram.value, &selected);
        let scale = 1.0 / (self.embedding_length as f32).sqrt();
        let gated: Vec<f32> = keys
            .chunks_exact(self.embedding_length)
            .zip(queries.chunks_exact(self.embedding_length))
            .flat_map(|(key, query)| {
                let score = key.iter().zip(query).map(|(k, q)| k * q).sum::<f32>() * scale;
                let gate = gate_of_score(score);
                value.iter().map(move |x| x * gate)
            })
            .collect();
        let mut convolved = self.normalise_streams(&gated, &ngram.convolution_norm);
        history.convolve(&ngram.convolution, &mut convolved);
        for ((x, gated), convolved) in residual.iter_mut().zip(&gated).zip(&convolved) {
            *x += gated + silu(*convolved);
        }
    }
}

/// The gate of an n-gram embedding, the sigmoid of the signed square root of
/// `score`; one half for a score of zero.
fn gate_of_score(score: f32) -> f32 {
    if score == 0.0 {
        return 0.5;
    }
    sigmoid(score.abs().max(SMALLEST_GATE_SCORE).sqrt().copysign(score))
}

#[cfg(test)]
pub(crate) mod tests {
    use std::collections::HashMap;

    use super::*;
    use crate::gguf::GgmlType;
    use crate::gguf::tests::GgufBuilder;
    use crate::model::{QWEN4_ARCHITECTURE, TOKEN_EMBEDDING_TENSOR};
    use crate::reference::TokenMixer;
    use crate::reference::tests::randomise_tensor;

    const LENGTH: usize = 16;
    const STREAMS: usize = 3;
    const WIDTH: usize = STREAMS * LENGTH;
    const RANK: usize = 16;
    const EPSILON: f64 = 1e-6;
    /// Tokens of the vocabulary of [`qwen4_model`].
    pub(crate) const VOCABULARY: u64 = 48;

    /// A model of the Qwen 4 architecture with one recurrent layer, at which
    /// the n-gram embedding enters, and one attention layer that chooses 2
    /// blocks of 2 tokens. The residual has 3 streams of 16 elements.
    ///
    /// Projections of one input are stored `joined`, as llama.cpp writes them,
    /// or as separate tensors.
    pub(crate) fn qwen4_model(joined: bool) -> GgufBuilder {
        let key = |suffix: &str| format!("{QWEN4_ARCHITECTURE}.{suffix}");
        let mut builder = GgufBuilder::new()
            .string("general.architecture", QWEN4_ARCHITECTURE)
            .f32(&key("attention.layer_norm_rms_epsilon"), EPSILON as f32);
        for (suffix, value) in [
            ("block_count", 2),
            ("context_length", 16),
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
            ("expert_count", 4),
            ("expert_used_count", 2),
            ("expert_feed_forward_length", 32),
            ("expert_shared_feed_forward_length", 48),
            ("hyper_connection.count", STREAMS as u32),
            ("hyper_connection.low_rank", RANK as u32),
            ("attention.indexer.head_count", 3),
            ("attention.indexer.key_length", 16),
            ("attention.indexer.top_k", 4),
            ("ple.ngram_size", 3),
            ("ple.heads_per_ngram", 2),
            ("ple.conv_kernel", 2),
            ("ple.eos_token_id", 3),
            ("embedding_length_per_layer_input", 4),
        ] {
            builder = builder.u32(&key(suffix), value);
        }
        builder = builder
            .bool_array(&key("attention.recurrent_layers"), &[true, false])
            .u64_array(&key("attention.compress_ratios"), &[0, 2])
            .u64_array(&key("ple.layers"), &[0])
            .u64_array(
                &key("ple.layer_multipliers"),
                &[23_703_573_157_769, 20_109_073_645_365, 8_052_911_324_071],
            )
            .u64_array(&key("ple.head_offsets"), &[0, 7, 18, 31])
            .u64_array(&key("ple.head_vocab_sizes"), &[7, 11, 13, 17]);

        let whole: [(&str, &[u64]); 4] = [
            (TOKEN_EMBEDDING_TENSOR, &[16, VOCABULARY]),
            (NGRAM_TABLE_TENSOR, &[4, 48]),
            ("output_hc_norm.weight", &[48]),
            ("output_hc_up.weight", &[16, 48]),
        ];
        for (name, dimensions) in whole {
            builder = builder.tensor(name, dimensions, GgmlType::F32);
        }
        builder = builder.tensor("output_hc_down.weight", &[48, 16], GgmlType::F32);

        let both: [(&str, &[u64]); 12] = [
            ("hc_attn_norm.weight", &[48]),
            ("hc_attn_up.weight", &[16, 48]),
            ("hc_ffn_norm.weight", &[48]),
            ("hc_ffn_up.weight", &[16, 48]),
            ("ffn_gate_inp.weight", &[16, 4]),
            ("ffn_gate_exps.weight", &[16, 32, 4]),
            ("ffn_up_exps.weight", &[16, 32, 4]),
            ("ffn_down_exps.weight", &[32, 16, 4]),
            ("ffn_gate_inp_shexp.weight", &[16]),
            ("ffn_gate_shexp.weight", &[16, 48]),
            ("ffn_up_shexp.weight", &[16, 48]),
            ("ffn_down_shexp.weight", &[48, 16]),
        ];
        let recurrent: [(&str, &[u64]); 11] = [
            ("ssm_conv1d.weight", &[4, 512]),
            ("ssm_dt.bias", &[16]),
            ("ssm_a", &[16]),
            ("ssm_norm.weight", &[16]),
            ("ssm_out.weight", &[256, 16]),
            ("ple_key.weight", &[16, 48]),
            ("ple_value.weight", &[16, 16]),
            ("ple_norm_key.weight", &[48]),
            ("ple_norm_query.weight", &[48]),
            ("ple_norm_conv.weight", &[48]),
            ("ple_conv1d.weight", &[2, 48]),
        ];
        let attention: [(&str, &[u64]); 10] = [
            ("attn_q.weight", &[16, 64]),
            ("attn_k.weight", &[16, 16]),
            ("attn_v.weight", &[16, 16]),
            ("attn_q_norm.weight", &[16]),
            ("attn_k_norm.weight", &[16]),
            ("attn_output.weight", &[32, 16]),
            ("indexer.q_proj.weight", &[16, 48]),
            ("indexer.k_proj.weight", &[16, 16]),
            ("indexer.q_norm.weight", &[16]),
            ("indexer.k_norm.weight", &[16]),
        ];
        for (layer, mixer) in [&recurrent[..], &attention[..]].into_iter().enumerate() {
            for (suffix, dimensions) in both.iter().chain(mixer) {
                builder =
                    builder.tensor(&format!("blk.{layer}.{suffix}"), dimensions, GgmlType::F32);
            }
        }
        for (name, columns, parts) in JOINED {
            if joined {
                let rows = parts[0].1 + parts[1].1;
                builder = builder.tensor(name, &[columns, rows], GgmlType::F32);
            } else {
                for (part, rows) in parts {
                    builder = builder.tensor(part, &[columns, rows], GgmlType::F32);
                }
            }
        }
        builder
    }

    /// Name and number of rows of a projection.
    type Projection = (&'static str, u64);

    /// Tensors that join two projections: name, columns, and the projections.
    const JOINED: [(&str, u64, [Projection; 2]); 6] = [
        (
            "blk.0.attn_qkv_gate.weight",
            16,
            [
                ("blk.0.attn_qkv.weight", 512),
                ("blk.0.attn_gate.weight", 256),
            ],
        ),
        (
            "blk.0.ssm_beta_alpha.weight",
            16,
            [
                ("blk.0.ssm_beta.weight", 16),
                ("blk.0.ssm_alpha.weight", 16),
            ],
        ),
        (
            "blk.0.hc_attn_down_inject.weight",
            48,
            [
                ("blk.0.hc_attn_down.weight", 16),
                ("blk.0.hc_attn_inject.weight", 3),
            ],
        ),
        (
            "blk.0.hc_ffn_down_inject.weight",
            48,
            [
                ("blk.0.hc_ffn_down.weight", 16),
                ("blk.0.hc_ffn_inject.weight", 3),
            ],
        ),
        (
            "blk.1.hc_attn_down_inject.weight",
            48,
            [
                ("blk.1.hc_attn_down.weight", 16),
                ("blk.1.hc_attn_inject.weight", 3),
            ],
        ),
        (
            "blk.1.hc_ffn_down_inject.weight",
            48,
            [
                ("blk.1.hc_ffn_down.weight", 16),
                ("blk.1.hc_ffn_inject.weight", 3),
            ],
        ),
    ];

    /// The model of [`qwen4_model`] with every tensor pseudo-random, and the
    /// values of the tensors by name.
    fn random_model() -> (ReferenceModel, HashMap<String, Vec<f64>>) {
        let mut bytes = qwen4_model(true).build();
        let names: Vec<String> = crate::gguf::tests::parse(&bytes)
            .unwrap()
            .tensors
            .iter()
            .map(|tensor| tensor.name.clone())
            .collect();
        let values = (1..)
            .zip(&names)
            .map(|(seed, name)| (name.clone(), randomise_tensor(&mut bytes, name, seed)))
            .collect();
        let model = ReferenceModel::load(ModelWeights::from_bytes(&bytes)).unwrap();
        (model, values)
    }

    fn wave(length: usize, phase: f64) -> Vec<f64> {
        (0..length)
            .map(|index| f64::from(((index as f64 * 0.7 + phase).sin() * 3.0) as f32))
            .collect()
    }

    fn narrow(values: &[f64]) -> Vec<f32> {
        values.iter().map(|&x| x as f32).collect()
    }

    fn product(matrix: &[f64], input: &[f64]) -> Vec<f64> {
        matrix
            .chunks_exact(input.len())
            .map(|row| dot(row, input))
            .collect()
    }

    fn dot(left: &[f64], right: &[f64]) -> f64 {
        left.iter().zip(right).map(|(l, r)| l * r).sum()
    }

    fn logistic(x: f64) -> f64 {
        1.0 / (1.0 + (-x).exp())
    }

    /// Each group of `group` elements divided by its root mean square and
    /// multiplied by `weight`, which repeats if it is shorter.
    fn normalised(values: &[f64], weight: &[f64], group: usize) -> Vec<f64> {
        values
            .chunks_exact(group)
            .flat_map(|values| {
                let rms = (dot(values, values) / group as f64 + EPSILON).sqrt();
                values.iter().map(move |x| x / rms)
            })
            .zip(weight.iter().cycle())
            .map(|(x, w)| x * w)
            .collect()
    }

    fn assert_close(values: &[f32], expected: &[f64]) {
        assert_eq!(values.len(), expected.len());
        for (index, (&value, expected)) in values.iter().zip(expected).enumerate() {
            assert!(
                (f64::from(value) - expected).abs() < 2e-5,
                "element {index}: {value} against {expected}"
            );
        }
    }

    #[test]
    fn mixes_and_updates_the_streams() {
        let (model, tensors) = random_model();
        let layer = &model.layers()[1];
        let residual = wave(WIDTH, 0.3);
        let streams = normalised(&residual, &tensors["blk.1.hc_ffn_norm.weight"], LENGTH);
        let joined = product(&tensors["blk.1.hc_ffn_down_inject.weight"], &streams);
        let low_rank: Vec<f64> = joined[..RANK]
            .iter()
            .map(|x| x / 3.0 * logistic(x / 3.0))
            .collect();
        let gates = product(&tensors["blk.1.hc_ffn_up.weight"], &low_rank);
        let expected: Vec<f64> = (0..LENGTH)
            .map(|element| {
                (0..STREAMS)
                    .map(|stream| stream * LENGTH + element)
                    .map(|index| streams[index] * logistic(gates[index]) / 3.0)
                    .sum()
            })
            .collect();

        let mut updated = narrow(&residual);
        let mut mixed = vec![f32::NAN; LENGTH];
        let weights = model.read_residual(
            &updated,
            &layer.feed_forward_norm,
            layer.feed_forward_streams.as_ref(),
            &mut mixed,
        );
        assert_close(&mixed, &expected);

        let addend = wave(LENGTH, 1.1);
        model.update_residual(&mut updated, &narrow(&addend), &weights);
        let expected: Vec<f64> = residual
            .iter()
            .enumerate()
            .map(|(index, x)| {
                x + 2.0 * logistic(joined[RANK + index / LENGTH] / 3.0) * addend[index % LENGTH]
            })
            .collect();
        assert_close(&updated, &expected);
    }

    #[test]
    fn chooses_the_blocks_of_highest_score() {
        let (model, tensors) = random_model();
        let TokenMixer::Attention(attention) = &model.layers()[1].mixer else {
            panic!("layer 1 is an attention layer");
        };
        let indexer = attention.indexer.as_ref().unwrap();
        let tensor = |suffix: &str| &tensors[&format!("blk.1.indexer.{suffix}.weight")];
        // Dimensions i and i + 2 are rotated by position / 10000^(i / 2).
        let rotated = |vector: &[f64], position: usize| -> Vec<f64> {
            let mut result = vector.to_vec();
            for head in result.as_chunks_mut::<16>().0 {
                for (pair, frequency) in [(0, 1.0), (1, 0.01)] {
                    let (sine, cosine) = (position as f64 * frequency).sin_cos();
                    let (x0, x1) = (head[pair], head[pair + 2]);
                    head[pair] = x0 * cosine - x1 * sine;
                    head[pair + 2] = x0 * sine + x1 * cosine;
                }
            }
            result
        };

        let mut state = IndexerState::default();
        let mut inputs: Vec<Vec<f64>> = Vec::new();
        let mut dropped_blocks = 0;
        for position in 0..16_usize {
            inputs.push(wave(LENGTH, position as f64 * 1.9));
            let complete = position.div_ceil(2);
            let query = normalised(
                &product(tensor("q_proj"), &inputs[position]),
                tensor("q_norm"),
                16,
            );
            let query = rotated(&query, position);
            let mut scored: Vec<(f64, usize)> = (0..complete)
                .map(|block| {
                    let keys =
                        [0, 1].map(|member| product(tensor("k_proj"), &inputs[2 * block + member]));
                    let mean: Vec<f64> = keys[0]
                        .iter()
                        .zip(&keys[1])
                        .map(|(first, second)| (first + second) / 2.0)
                        .collect();
                    let key = rotated(&normalised(&mean, tensor("k_norm"), 16), 2 * block);
                    let score = query
                        .as_chunks::<16>()
                        .0
                        .iter()
                        .map(|head| dot(head, &key).max(0.0))
                        .sum();
                    (score, block)
                })
                .collect();
            scored.sort_by(|left, right| right.0.total_cmp(&left.0));
            let mut expected: Vec<usize> = scored
                .iter()
                .take(2)
                .flat_map(|&(_, block)| [2 * block, 2 * block + 1])
                .collect();
            expected.extend(2 * complete..position + 1);
            expected.sort_unstable();

            let (positions, margin) =
                model.choose_positions(indexer, &mut state, position, &narrow(&inputs[position]));
            assert_eq!(positions, expected, "position {position}");
            if complete > 2 && scored[1].0 > 0.0 {
                let expected = scored[1].0 - scored[2].0;
                assert!((f64::from(margin) - expected).abs() < 1e-3);
            } else {
                assert_eq!(margin, f32::INFINITY);
            }
            if position < 5 {
                assert_eq!(positions.len(), position + 1);
            } else if !positions.contains(&(2 * complete - 1)) {
                dropped_blocks += 1;
            }
        }
        // The choice is not merely that of the most recent blocks.
        assert!(dropped_blocks > 0);
    }

    /// Until more blocks are complete than are chosen, their number has no
    /// effect on the logits.
    #[test]
    fn limits_the_attended_blocks() {
        let logits = |block_count| {
            let model = random_model().0.with_attended_blocks(block_count);
            assert_eq!(model.config().indexer.unwrap().block_count, block_count);
            let mut session = model.session(16);
            let logits: Vec<Vec<f32>> = [1, 5, 2, 7, 4, 9]
                .iter()
                .map(|&token| session.evaluate_with_logits(token).unwrap().to_vec())
                .collect();
            (logits, session.smallest_selection_margin())
        };
        let (every, margin) = logits(8);
        assert_eq!(margin, f32::INFINITY);
        let (one, _) = logits(1);
        // The second block is complete at the fourth token.
        assert_eq!(every[..3], one[..3]);
        assert_ne!(every[3..], one[3..]);
    }

    #[test]
    fn injects_the_ngram_embedding() {
        let (model, tensors) = random_model();
        let ngram = model.ngram().unwrap();
        let tensor = |suffix: &str| &tensors[&format!("blk.0.ple_{suffix}.weight")];
        let mut history = ngram.history();
        let tokens = [5, 1, 3, 7, 2, 2, 11, 0];
        let mut convolution_inputs: Vec<Vec<f64>> = Vec::new();
        for (position, &token) in tokens.iter().enumerate() {
            let selected: Vec<f64> = ngram
                .shape
                .rows(&tokens[..position], token)
                .iter()
                .flat_map(|&row| tensors[NGRAM_TABLE_TENSOR][row as usize * 4..][..4].to_vec())
                .collect();
            let residual = wave(WIDTH, position as f64);
            let keys = normalised(
                &product(tensor("key"), &selected),
                tensor("norm_key"),
                LENGTH,
            );
            let queries = normalised(&residual, tensor("norm_query"), LENGTH);
            let value = product(tensor("value"), &selected);
            let gated: Vec<f64> = (0..WIDTH)
                .map(|index| {
                    let stream = index / LENGTH * LENGTH..(index / LENGTH + 1) * LENGTH;
                    let score = dot(&keys[stream.clone()], &queries[stream]) / 4.0;
                    logistic(score.signum() * score.abs().sqrt()) * value[index % LENGTH]
                })
                .collect();
            convolution_inputs.push(normalised(&gated, tensor("norm_conv"), LENGTH));
            let expected: Vec<f64> = (0..WIDTH)
                .map(|channel| {
                    let kernel = &tensor("conv1d")[2 * channel..];
                    let earlier = position
                        .checked_sub(3)
                        .map_or(0.0, |earlier| convolution_inputs[earlier][channel]);
                    let sum =
                        kernel[0] * earlier + kernel[1] * convolution_inputs[position][channel];
                    residual[channel] + gated[channel] + sum * logistic(sum)
                })
                .collect();

            let mut updated = narrow(&residual);
            model.inject_ngrams(
                ngram,
                &mut history,
                &tokens[..position],
                token,
                &mut updated,
            );
            assert_close(&updated, &expected);
        }
        assert_eq!(gate_of_score(0.0), 0.5);
        assert!(gate_of_score(-1e-9) < 0.5 && gate_of_score(1e-9) > 0.5);
    }

    /// Sequences in alternation, each with its saved state, compute what each
    /// computes alone.
    #[test]
    fn alternates_between_sequences() {
        let (model, _) = random_model();
        let sequences = [[1, 2, 3, 1, 5, 4], [7, 2, 6, 3, 3, 5], [2, 1, 1, 4, 6, 2]];
        let expected = sequences.map(|tokens| {
            let mut session = model.session(tokens.len());
            tokens.map(|token| session.evaluate_with_logits(token).unwrap().to_vec())
        });
        let mut session = model.session(6);
        for position in 0..6 {
            // The first sequence selected is that of the new session.
            for index in [0, 2, 1] {
                session.select_sequence(index);
                assert_eq!(session.position(), position);
                if position == 2 + index {
                    session.save();
                }
                let logits = session
                    .evaluate_with_logits(sequences[index][position])
                    .unwrap();
                assert_eq!(logits, expected[index][position]);
            }
        }
        // A copy, which continues as the sequence would from its position.
        session.restore();
        session.copy_sequence_to(3);
        session.select_sequence(4);
        session.copy_sequence_from(3);
        assert_eq!((session.position(), session.saved_position()), (3, None));
        for position in 3..6 {
            let logits = session.evaluate_with_logits(sequences[1][position]);
            assert_eq!(logits.unwrap(), expected[1][position]);
        }
        session.select_sequence(1);
        assert_eq!((session.position(), session.saved_position()), (3, Some(3)));
        // One of the host, and the present one.
        session.discard_sequence(2);
        session.discard_sequence(1);
        for index in [1, 2] {
            session.select_sequence(index);
            assert_eq!((session.position(), session.saved_position()), (0, None));
        }
        session.select_sequence(0);
        assert_eq!((session.position(), session.saved_position()), (6, Some(2)));
    }

    /// A state saved within and between blocks of the indexer, after more
    /// blocks than are attended, repeats the evaluation of later tokens.
    #[test]
    fn returns_to_a_saved_state() {
        let (model, _) = random_model();
        let tokens = [1, 2, 3, 1, 5, 4, 7, 2, 6, 3, 3, 5, 1, 4, 2, 2];
        let mut uninterrupted = model.session(tokens.len());
        let expected = tokens
            .map(|token| uninterrupted.evaluate_with_logits(token).unwrap().to_vec())
            .to_vec();
        for saved_position in 1..12 {
            let mut session = model.session(tokens.len());
            assert_eq!(session.saved_position(), None);
            for &token in &tokens[..saved_position] {
                session.evaluate(token).unwrap();
            }
            session.save();
            let mut evaluate = |tokens: &[u32]| -> Vec<Vec<f32>> {
                session.restore();
                assert_eq!(session.position(), saved_position);
                tokens
                    .iter()
                    .map(|&token| session.evaluate_with_logits(token).unwrap().to_vec())
                    .collect()
            };
            let remainder = &tokens[saved_position..];
            let expected = &expected[saved_position..];
            // Other tokens must leave no trace.
            let other: Vec<u32> = remainder.iter().map(|token| 8 - token).collect();
            assert_ne!(evaluate(&other), expected);
            assert_eq!(evaluate(remainder), expected);
        }
    }

    /// The tensors that join two projections and the separate ones give the
    /// same logits, which depend on the tokens before the current one.
    #[test]
    fn evaluates_joined_and_separate_projections() {
        let (joined, tensors) = random_model();
        assert!(
            matches!(&joined.layers()[0].mixer, TokenMixer::DeltaNet(mixer) if mixer.sigmoid_gate)
        );
        let mut bytes = qwen4_model(false).build();
        let file = crate::gguf::tests::parse(&bytes).unwrap();
        for info in &file.tensors {
            let values = JOINED
                .iter()
                .find_map(|(name, columns, parts)| {
                    let split = (columns * parts[0].1) as usize;
                    match parts.map(|(part, _)| part == info.name) {
                        [true, _] => Some(&tensors[*name][..split]),
                        [_, true] => Some(&tensors[*name][split..]),
                        _ => None,
                    }
                })
                .unwrap_or_else(|| &tensors[&info.name]);
            let start = (file.parts[0].data_offset + info.offset) as usize;
            for (element, &value) in bytes[start..start + 4 * values.len()]
                .as_chunks_mut::<4>()
                .0
                .iter_mut()
                .zip(values)
            {
                *element = (value as f32).to_le_bytes();
            }
        }
        let separate = ReferenceModel::load(ModelWeights::from_bytes(&bytes)).unwrap();
        let mut sessions = [joined.session(12), separate.session(12)];
        for token in [5, 1, 3, 7, 2, 2, 11, 0, 4, 9, 8] {
            let [first, second] = &mut sessions;
            let logits = first.evaluate_with_logits(token).unwrap();
            assert!(logits.iter().all(|logit| logit.is_finite()));
            assert_eq!(logits, second.evaluate_with_logits(token).unwrap());
        }
        let after_context = sessions[0].evaluate_with_logits(6).unwrap().to_vec();
        let mut fresh = joined.session(1);
        assert_ne!(after_context, fresh.evaluate_with_logits(6).unwrap());
    }

    #[test]
    fn rejects_an_ngram_table_of_too_few_rows() {
        let key = format!("{QWEN4_ARCHITECTURE}.ple.head_vocab_sizes");
        let builder = qwen4_model(true)
            .without(&key)
            .u64_array(&key, &[7, 11, 13, 18]);
        let error = crate::reference::tests::load(builder).err().unwrap();
        assert!(error.to_string().contains("48 n-gram rows"), "{error}");
    }
}
