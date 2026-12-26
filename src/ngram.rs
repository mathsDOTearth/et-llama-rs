//! The n-gram embedding of Qwen 4: a table of learned rows addressed by hashes
//! of the most recent tokens.
//!
//! For every n-gram length `n` from 2 to the greatest, the current token `t0`
//! and its `n - 1` predecessors are combined, in 64-bit arithmetic without
//! overflow checks, as
//!
//! ```text
//! mixed = (t0 * multiplier[0]) ^ ... ^ (t[n-1] * multiplier[n-1])
//! ```
//!
//! and several hash heads each select the row `offset + mixed % rows` of the
//! table, `rows` being a prime of the head's own. The selected rows of all
//! heads, concatenated, are the embedding of the token. The table has far more
//! rows than any prompt addresses, so that it is read from the mapped file and
//! never held elsewhere.

use crate::gguf::GgufFile;
use crate::model::ModelConfigError;

/// Greatest n-gram length accepted, as in llama.cpp.
const MAX_NGRAM_LENGTH: usize = 8;

/// The range of table rows that one hash head addresses.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct HashHead {
    /// First row.
    pub offset: u64,
    /// Number of rows.
    pub row_count: u64,
}

/// Hyperparameters of the n-gram embedding.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct NgramShape {
    /// Layer at whose input the embedding enters the residual.
    pub layer: u64,
    /// Number of hash heads for each n-gram length.
    pub heads_per_length: usize,
    /// Multiplier of each token of an n-gram, that of the current token first.
    /// Their number is the greatest n-gram length.
    pub multipliers: Vec<u64>,
    /// The hash heads, those of the shortest n-grams first.
    pub heads: Vec<HashHead>,
    /// Elements of one row of the table.
    pub row_length: usize,
    /// Token that ends a document: neither it nor any token before it enters
    /// the n-grams of a later token.
    pub end_of_document: u32,
    /// Tokens spanned by the convolution of the injected embedding.
    pub convolution_length: usize,
}

impl NgramShape {
    /// Reads the hyperparameters of the n-gram embedding of `architecture`, a
    /// model of `layer_count` layers.
    pub(crate) fn from_gguf(
        file: &GgufFile,
        architecture: &str,
        layer_count: u64,
    ) -> Result<Self, ModelConfigError> {
        let key = |suffix: &str| format!("{architecture}.{suffix}");
        let missing = |suffix: &str| ModelConfigError::MissingKey(key(suffix));
        let integer = |suffix: &str| {
            file.optional_u64(&key(suffix))?
                .ok_or_else(|| missing(suffix))
        };
        let integers = |suffix: &str| {
            file.optional_u64_array(&key(suffix))?
                .ok_or_else(|| missing(suffix))
        };
        let layers = integers("ple.layers")?;
        let &[layer] = layers.as_slice() else {
            return Err(ModelConfigError::Unsupported(format!(
                "an n-gram embedding that enters at the layers {layers:?}"
            )));
        };
        let ngram_length = integer("ple.ngram_size")? as usize;
        let offsets = integers("ple.head_offsets")?;
        let row_counts = integers("ple.head_vocab_sizes")?;
        let shape = Self {
            layer,
            heads_per_length: integer("ple.heads_per_ngram")? as usize,
            multipliers: integers("ple.layer_multipliers")?,
            heads: offsets
                .iter()
                .zip(&row_counts)
                .map(|(&offset, &row_count)| HashHead { offset, row_count })
                .collect(),
            row_length: integer("embedding_length_per_layer_input")? as usize,
            end_of_document: u32::try_from(integer("ple.eos_token_id")?)
                .map_err(|_| ModelConfigError::Inconsistent(key("ple.eos_token_id")))?,
            convolution_length: integer("ple.conv_kernel")? as usize,
        };
        let inconsistent = |reason: String| {
            Err(ModelConfigError::Inconsistent(format!(
                "n-gram embedding: {reason}"
            )))
        };
        if !(2..=MAX_NGRAM_LENGTH).contains(&ngram_length)
            || shape.multipliers.len() != ngram_length
        {
            return inconsistent(format!(
                "{} multipliers for n-grams of up to {ngram_length} tokens",
                shape.multipliers.len()
            ));
        }
        let head_count = (ngram_length - 1).checked_mul(shape.heads_per_length);
        if shape.heads.is_empty()
            || head_count != Some(offsets.len())
            || head_count != Some(row_counts.len())
        {
            return inconsistent(format!(
                "{} offsets and {} sizes for {} heads of each of {} n-gram lengths",
                offsets.len(),
                row_counts.len(),
                shape.heads_per_length,
                ngram_length - 1
            ));
        }
        let mut next_row = 0;
        for head in &shape.heads {
            let end = head.offset.checked_add(head.row_count);
            match end {
                Some(end) if head.row_count > 0 && head.offset >= next_row => next_row = end,
                _ => return inconsistent(format!("{head:?} is empty or overlaps another")),
            }
        }
        if layer >= layer_count || shape.row_length == 0 || shape.convolution_length == 0 {
            return inconsistent(format!(
                "layer {layer} of {layer_count}, rows of {} elements, convolution over {} tokens",
                shape.row_length, shape.convolution_length
            ));
        }
        Ok(shape)
    }

    /// Greatest n-gram length.
    pub fn ngram_length(&self) -> usize {
        self.multipliers.len()
    }

    /// Number of predecessors of a token on which its embedding depends.
    pub fn preceding_tokens(&self) -> usize {
        self.ngram_length() - 1
    }

    /// Appends `token` to `preceding`, the predecessors of the next token,
    /// and drops those on which its embedding does not depend.
    pub fn extend_context(&self, preceding: &mut Vec<u32>, token: u32) {
        preceding.push(token);
        let surplus = preceding.len().saturating_sub(self.preceding_tokens());
        preceding.drain(..surplus);
    }

    /// Elements of the embedding of a token: one row for each hash head.
    pub fn embedding_length(&self) -> usize {
        self.heads.len() * self.row_length
    }

    /// Number of rows that the hash heads can address.
    pub fn addressed_rows(&self) -> u64 {
        self.heads
            .last()
            .map_or(0, |head| head.offset + head.row_count)
    }

    /// The table row that each hash head selects for `token`, whose
    /// predecessors in the sequence are `preceding`, the most recent last.
    /// Only the last [`Self::preceding_tokens`] of them are used.
    pub fn rows(&self, preceding: &[u32], token: u32) -> Vec<u64> {
        // From the first missing or end-of-document predecessor on, every
        // token is taken as the end of a document. The current token does not
        // cut its own context.
        let mut predecessors = preceding
            .iter()
            .rev()
            .copied()
            .take_while(|&predecessor| predecessor != self.end_of_document);
        let mut mixed = u64::from(token).wrapping_mul(self.multipliers[0]);
        let mut rows = Vec::with_capacity(self.heads.len());
        for (multiplier, heads) in self.multipliers[1..]
            .iter()
            .zip(self.heads.chunks_exact(self.heads_per_length))
        {
            let predecessor = predecessors.next().unwrap_or(self.end_of_document);
            mixed ^= u64::from(predecessor).wrapping_mul(*multiplier);
            rows.extend(
                heads
                    .iter()
                    .map(|head| head.offset + mixed % head.row_count),
            );
        }
        rows
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const END: u32 = 9;

    fn shape() -> NgramShape {
        NgramShape {
            layer: 1,
            heads_per_length: 2,
            multipliers: vec![23_703_573_157_769, 20_109_073_645_365, 8_052_911_324_071],
            heads: [(0, 101), (101, 103), (204, 107), (400, 109)]
                .map(|(offset, row_count)| HashHead { offset, row_count })
                .into(),
            row_length: 8,
            end_of_document: END,
            convolution_length: 4,
        }
    }

    /// The rows for the tokens `context`, the current one first, with the
    /// products taken modulo 2^64 in 128-bit arithmetic.
    fn rows_of(context: [u32; 3]) -> Vec<u64> {
        let shape = shape();
        let product = |index: usize| {
            let product = u128::from(context[index]) * u128::from(shape.multipliers[index]);
            (product % (1 << 64)) as u64
        };
        let bigram = product(0) ^ product(1);
        let trigram = bigram ^ product(2);
        vec![
            bigram % 101,
            101 + bigram % 103,
            204 + trigram % 107,
            400 + trigram % 109,
        ]
    }

    #[test]
    fn hashes_ngrams() {
        let shape = shape();
        // The products exceed 64 bits for tokens of this magnitude.
        let [first, second, third] = [248_000, 247_001, 3];
        for (preceding, token, context) in [
            (&[7, first, second][..], third, [third, second, first]),
            (&[], third, [third, END, END]),
            (&[second], third, [third, second, END]),
            // The end of a document hides the tokens before it.
            (&[first, END], third, [third, END, END]),
            (&[END, second], third, [third, second, END]),
            // The current token does not cut its own context.
            (&[first, second], END, [END, second, first]),
            (&[first, u32::MAX], u32::MAX, [u32::MAX, u32::MAX, first]),
        ] {
            assert_eq!(shape.rows(preceding, token), rows_of(context));
        }
    }

    #[test]
    fn measures_the_table() {
        let shape = shape();
        assert_eq!(shape.preceding_tokens(), 2);
        assert_eq!(shape.embedding_length(), 32);
        assert_eq!(shape.addressed_rows(), 509);
    }
}
