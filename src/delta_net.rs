//! The recurrence of Gated DeltaNet, the linear attention of Qwen3.5,
//! Qwen3.6 and Qwen 4, in f32.
//!
//! In place of a key/value cache that grows with the context, each value head
//! holds a square state matrix `S` of fixed size, mapping keys to values. A
//! token with query `q`, key `k` and value `v` updates and reads it:
//!
//! ```text
//! S = exp(g) S                       (decay, g <= 0)
//! S = S + beta (v - S k) k^T         (replace the value stored under k)
//! output = S q / sqrt(head length)
//! ```
//!
//! Row `j` of `S` yields element `j` of the output and depends on no other
//! row, so that the state is read and written once per token and may be
//! divided over workers by rows as well as by heads.
//!
//! The queries, keys and values first pass through a causal depthwise
//! convolution over the most recent tokens ([`ConvolutionHistory`]).

use rayon::prelude::*;

/// Dimensions of a Gated DeltaNet layer.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DeltaNetShape {
    /// Length of each query, key and value head.
    pub head_length: usize,
    /// Number of query heads and of key heads.
    pub key_heads: usize,
    /// Number of value heads, a multiple of `key_heads`. Value head `h` uses
    /// query and key head `h % key_heads`.
    pub value_heads: usize,
    /// Tokens spanned by the convolution, the current one included.
    pub convolution_length: usize,
}

impl DeltaNetShape {
    /// Elements of the queries, and of the keys, of one token.
    pub fn key_elements(&self) -> usize {
        self.key_heads * self.head_length
    }

    /// Elements of the values, and of the output, of one token.
    pub fn value_elements(&self) -> usize {
        self.value_heads * self.head_length
    }

    /// Channels of the convolution: the queries, keys and values of one token.
    pub fn channels(&self) -> usize {
        2 * self.key_elements() + self.value_elements()
    }

    /// Elements of the state matrices of every head.
    pub fn state_elements(&self) -> usize {
        self.value_elements() * self.head_length
    }

    /// Elements of the convolution history.
    pub fn history_elements(&self) -> usize {
        (self.convolution_length - 1) * self.channels()
    }
}

/// The inputs of the most recent tokens to a causal depthwise convolution.
#[derive(Clone, Debug)]
pub struct ConvolutionHistory {
    channels: usize,
    /// Distance, in tokens, between consecutive weights of the kernel.
    dilation: usize,
    /// `(convolution_length - 1) * dilation` tokens of `channels` elements,
    /// oldest first; zero before the first token.
    inputs: Vec<f32>,
}

impl ConvolutionHistory {
    /// The history of the convolution of a Gated DeltaNet layer.
    pub fn new(shape: &DeltaNetShape) -> Self {
        Self::dilated(shape.channels(), shape.convolution_length, 1)
    }

    /// The history of a convolution of `channels` channels whose
    /// `convolution_length` weights apply to the current token and to those
    /// `dilation`, `2 * dilation`, ... tokens before it.
    pub fn dilated(channels: usize, convolution_length: usize, dilation: usize) -> Self {
        Self {
            channels,
            dilation,
            inputs: vec![0.0; (convolution_length - 1) * dilation * channels],
        }
    }

    /// Replaces `values`, the channels of the current token, by their
    /// convolution with `kernel`, and appends the original values to the
    /// history in place of the oldest token.
    ///
    /// `kernel` holds the `convolution_length` weights of each channel
    /// contiguously, that of the oldest token first.
    pub fn convolve(&mut self, kernel: &[f32], values: &mut [f32]) {
        let channels = self.channels;
        let past_tokens = self.inputs.len() / channels;
        assert_eq!(values.len(), channels);
        let convolution_length = past_tokens / self.dilation + 1;
        assert_eq!(kernel.len(), channels * convolution_length);
        // The window of past tokens followed by the current one.
        self.inputs.extend_from_slice(values);
        for (channel, (value, weights)) in values
            .iter_mut()
            .zip(kernel.chunks_exact(convolution_length))
            .enumerate()
        {
            *value = weights
                .iter()
                .enumerate()
                .map(|(tap, weight)| self.inputs[tap * self.dilation * channels + channel] * weight)
                .sum();
        }
        self.inputs.drain(..channels);
    }
}

/// Normalises `vector` to unit Euclidean length: `x / sqrt(sum(x^2) +
/// epsilon)`.
pub fn l2_normalise(vector: &mut [f32], epsilon: f32) {
    let sum_of_squares: f64 = vector.iter().map(|&x| f64::from(x) * f64::from(x)).sum();
    let scale = (1.0 / (sum_of_squares + f64::from(epsilon)).sqrt()) as f32;
    for x in vector {
        *x *= scale;
    }
}

/// `ln(1 + e^x)`.
pub fn softplus(x: f32) -> f32 {
    // Written so that e^x does not overflow for large x.
    x.max(0.0) + (-x.abs()).exp().ln_1p()
}

fn inner_product(left: &[f32], right: &[f32]) -> f32 {
    left.iter().zip(right).map(|(l, r)| l * r).sum()
}

/// The state matrices of the value heads of one layer.
#[derive(Clone, Debug)]
pub struct DeltaNetState {
    shape: DeltaNetShape,
    /// `value_heads` matrices of `head_length x head_length` elements,
    /// row-major, a row for each element of the value; zero before the first
    /// token.
    matrices: Vec<f32>,
}

impl DeltaNetState {
    pub fn new(shape: DeltaNetShape) -> Self {
        Self {
            shape,
            matrices: vec![0.0; shape.state_elements()],
        }
    }

    /// Advances the state by one token and writes the output of every value
    /// head to `output`.
    ///
    /// `queries` and `keys` hold the heads of the token, normalised;
    /// `log_decay` and `update_rate` hold `g` and `beta` of each value head.
    pub fn step(
        &mut self,
        queries: &[f32],
        keys: &[f32],
        values: &[f32],
        log_decay: &[f32],
        update_rate: &[f32],
        output: &mut [f32],
    ) {
        let DeltaNetShape {
            head_length,
            key_heads,
            value_heads,
            ..
        } = self.shape;
        assert_eq!(queries.len(), self.shape.key_elements());
        assert_eq!(keys.len(), self.shape.key_elements());
        assert_eq!(values.len(), self.shape.value_elements());
        assert_eq!(output.len(), self.shape.value_elements());
        assert_eq!(
            (log_decay.len(), update_rate.len()),
            (value_heads, value_heads)
        );
        let scale = 1.0 / (head_length as f32).sqrt();

        self.matrices
            .par_chunks_exact_mut(head_length * head_length)
            .zip(output.par_chunks_exact_mut(head_length))
            .enumerate()
            .for_each(|(head, (matrix, output))| {
                let key_start = head % key_heads * head_length;
                let query = &queries[key_start..key_start + head_length];
                let key = &keys[key_start..key_start + head_length];
                let value = &values[head * head_length..(head + 1) * head_length];
                let decay = log_decay[head].exp();
                for ((row, out), value) in matrix
                    .chunks_exact_mut(head_length)
                    .zip(output.iter_mut())
                    .zip(value)
                {
                    for element in row.iter_mut() {
                        *element *= decay;
                    }
                    let correction = (value - inner_product(row, key)) * update_rate[head];
                    for (element, k) in row.iter_mut().zip(key) {
                        *element += correction * k;
                    }
                    *out = inner_product(row, query) * scale;
                }
            });
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const SHAPE: DeltaNetShape = DeltaNetShape {
        head_length: 4,
        key_heads: 1,
        value_heads: 2,
        convolution_length: 3,
    };

    #[test]
    fn counts_elements() {
        assert_eq!(SHAPE.key_elements(), 4);
        assert_eq!(SHAPE.value_elements(), 8);
        assert_eq!(SHAPE.channels(), 16);
        assert_eq!(SHAPE.state_elements(), 32);
        assert_eq!(SHAPE.history_elements(), 32);
    }

    #[test]
    fn convolves_the_oldest_token_with_the_first_weight() {
        let shape = DeltaNetShape {
            head_length: 1,
            key_heads: 1,
            value_heads: 1,
            convolution_length: 3,
        };
        let mut history = ConvolutionHistory::new(&shape);
        // Three channels, whose kernels differ.
        let kernel = [100.0, 10.0, 1.0, 0.0, 0.0, 1.0, 1.0, 0.0, 0.0];
        let mut results = Vec::new();
        for token in 1..=4 {
            let mut values = [token as f32; 3];
            history.convolve(&kernel, &mut values);
            results.push(values);
        }
        assert_eq!(
            results,
            [
                [1.0, 1.0, 0.0],
                [12.0, 2.0, 0.0],
                [123.0, 3.0, 1.0],
                [234.0, 4.0, 2.0]
            ]
        );
    }

    #[test]
    fn dilates_the_convolution() {
        // Weights for the tokens four before, two before and the current.
        let kernel = [100.0, 10.0, 1.0];
        let mut history = ConvolutionHistory::dilated(1, 3, 2);
        let results: Vec<f32> = (1..=6)
            .map(|token| {
                let mut value = [token as f32];
                history.convolve(&kernel, &mut value);
                value[0]
            })
            .collect();
        assert_eq!(results, [1.0, 2.0, 13.0, 24.0, 135.0, 246.0]);
    }

    #[test]
    fn retrieves_replaces_and_decays_values() {
        let first_key = [1.0, 0.0, 0.0, 0.0];
        let second_key = [0.0, 1.0, 0.0, 0.0];
        let mut state = DeltaNetState::new(SHAPE);
        let mut output = [0.0; 8];
        let keep = [0.0, 0.0];
        let replace = [1.0, 1.0];

        // The scale is 1 / sqrt(4). Both value heads share the key head.
        let stored = [2.0, 4.0, 6.0, 8.0, 10.0, 12.0, 14.0, 16.0];
        state.step(
            &first_key,
            &first_key,
            &stored,
            &keep,
            &replace,
            &mut output,
        );
        assert_eq!(output, [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0]);

        // A value stored under an orthogonal key leaves the first intact.
        state.step(
            &first_key,
            &second_key,
            &[1.0; 8],
            &keep,
            &replace,
            &mut output,
        );
        assert_eq!(output, [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0]);

        // Rate 1 replaces the value under the key; rate 0 retains it, decayed
        // by one half in the second head.
        let log_decay = [0.0, 0.5_f32.ln()];
        state.step(
            &first_key,
            &first_key,
            &[2.0; 8],
            &log_decay,
            &[1.0, 0.0],
            &mut output,
        );
        assert_eq!(output, [1.0, 1.0, 1.0, 1.0, 2.5, 3.0, 3.5, 4.0]);
    }

    #[test]
    fn normalises_and_evaluates_softplus() {
        let mut vector = [3.0, 4.0];
        l2_normalise(&mut vector, 0.0);
        assert!((vector[0] - 0.6).abs() < 1e-6 && (vector[1] - 0.8).abs() < 1e-6);
        let mut zero = [0.0; 2];
        l2_normalise(&mut zero, 1e-6);
        assert_eq!(zero, [0.0; 2]);

        assert!((softplus(0.0) - std::f32::consts::LN_2).abs() < 1e-6);
        assert!((softplus(1.0) - 1.313_261_7).abs() < 1e-6);
        assert_eq!(softplus(200.0), 200.0);
        assert!(softplus(-200.0) >= 0.0 && softplus(-200.0) < 1e-30);
    }
}
