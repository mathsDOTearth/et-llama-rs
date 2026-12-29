//! The multi-token prediction layer of Qwen 4, which drafts tokens for the
//! model to verify.
//!
//! The model, having evaluated the token at position `p - 1`, holds its
//! residual `r` and proposes the token at position `p`. From `r` and that
//! token, the prediction layer proposes the token at position `p + 1` without
//! an evaluation of the model:
//!
//! ```text
//! e    = rms_norm(embedding of the token at p) * embedding_norm
//! h    = rms_norm(r) * residual_norm                 (one mean square for all streams)
//! x[s] = W [e; h[s]]                                 (for each stream s)
//! x    = layer(x)                                    (an attention layer, at position p)
//! logits = output(mean of the streams of x)          (the output matrix of the model)
//! ```
//!
//! The attention of the layer has a key/value cache and an indexer of its own,
//! so that the layer must evaluate every token of the sequence. The residual
//! preceding the first token is zero. To draft a further token, the layer is
//! applied to its own proposal, `x` taking the place of `r`; when the model
//! has evaluated that proposal, the position is evaluated again from the
//! residual of the model.

use super::{
    Layer, LayerState, ReferenceError, ReferenceModel, SavedLayerState, StreamMixer, rms_norm,
};
use crate::model::{ModelConfig, ModelConfigError};
use crate::weights::{Matrix, ModelWeights};

/// Weights of the prediction layer.
pub struct PredictionLayer {
    /// Weight of the RMS normalisation of the token embedding.
    pub embedding_norm: Vec<f32>,
    /// Weight of the RMS normalisation of the preceding residual, whose mean
    /// square extends over all streams.
    pub residual_norm: Vec<f32>,
    /// Projection of the two normalised vectors, the embedding first, to one
    /// stream of the residual.
    pub projection: Matrix,
    /// The layer applied to the projected residual.
    pub layer: Layer,
    /// Weight of the RMS normalisation of each stream before the output
    /// projection.
    pub output_norm: Vec<f32>,
    /// Weights that mix the streams into the input of the output projection.
    pub output_streams: StreamMixer,
}

impl PredictionLayer {
    /// Locates the tensors of the layer, whose names `name` derives from their
    /// suffixes.
    pub(super) fn load(
        weights: &ModelWeights,
        config: &ModelConfig,
        name: &mut impl FnMut(&str) -> String,
    ) -> Result<Self, ReferenceError> {
        let embedding_length = config.embedding_length as usize;
        let shape = config.hyper_connections.ok_or_else(|| {
            ReferenceError::Config(ModelConfigError::Unsupported(
                "a prediction layer without hyper-connections".to_owned(),
            ))
        })?;
        let residual_length = shape.stream_count as usize * embedding_length;
        Ok(Self {
            embedding_norm: weights.vector(&name("nextn.enorm.weight"), embedding_length)?,
            residual_norm: weights.vector(&name("nextn.hnorm.weight"), residual_length)?,
            projection: weights.matrix(
                &name("nextn.eh_proj.weight"),
                2 * embedding_length,
                embedding_length,
            )?,
            layer: Layer::load(weights, config, None, name)?,
            output_norm: weights.vector(&name("nextn.hc_head_norm.weight"), residual_length)?,
            output_streams: StreamMixer::load(
                weights,
                embedding_length,
                &shape,
                "nextn.hc_head",
                false,
                name,
            )?,
        })
    }
}

/// State and working buffers of the prediction layer for one sequence.
pub struct PredictionSession<'model> {
    model: &'model ReferenceModel,
    prediction: &'model PredictionLayer,
    capacity: usize,
    position: usize,
    state: LayerState,
    residual: Vec<f32>,
    normalised: Vec<f32>,
    projected: Vec<f32>,
    logits: Vec<f32>,
    saved: Option<(usize, SavedLayerState)>,
}

impl<'model> PredictionSession<'model> {
    pub(super) fn new(
        model: &'model ReferenceModel,
        prediction: &'model PredictionLayer,
        capacity: usize,
    ) -> Self {
        Self {
            model,
            prediction,
            capacity,
            position: 0,
            state: LayerState::new(model, &prediction.layer, capacity),
            residual: vec![0.0; prediction.residual_norm.len()],
            normalised: vec![0.0; model.embedding_length],
            projected: vec![0.0; model.embedding_length],
            logits: vec![0.0; model.vocabulary_size()],
            saved: None,
        }
    }

    /// Evaluates `token` at the next position. `preceding` is the residual of
    /// the token before it: that of the model
    /// ([`ReferenceSession::residual`](super::ReferenceSession::residual)),
    /// zero before the first token, or `None` for that which this layer
    /// computed for its last token.
    ///
    /// # Panics
    ///
    /// If `preceding` is not of the length of the residual.
    pub fn evaluate(
        &mut self,
        preceding: Option<&[f32]>,
        token: u32,
    ) -> Result<(), ReferenceError> {
        let model = self.model;
        if self.position >= self.capacity {
            return Err(ReferenceError::ContextFull(self.capacity));
        }
        let length = model.embedding_length;
        let epsilon = model.rms_norm_epsilon;
        let mut embedding = vec![0.0; length];
        model.embed(token, &mut embedding)?;
        // The two normalised vectors in sequence, the second being replaced
        // for each stream.
        let mut input = vec![0.0; 2 * length];
        rms_norm(
            &embedding,
            &self.prediction.embedding_norm,
            epsilon,
            &mut input[..length],
        );
        let preceding = preceding.unwrap_or(&self.residual);
        assert_eq!(preceding.len(), self.prediction.residual_norm.len());
        let mut streams = vec![0.0; preceding.len()];
        rms_norm(
            preceding,
            &self.prediction.residual_norm,
            epsilon,
            &mut streams,
        );
        let projection = &self.prediction.projection;
        for (output, stream) in self
            .residual
            .chunks_exact_mut(length)
            .zip(streams.chunks_exact(length))
        {
            input[length..].copy_from_slice(stream);
            model.multiply(projection, &[projection], &input, output);
        }
        model.apply_layer(
            &self.prediction.layer,
            &mut self.state,
            self.position,
            &mut self.residual,
            (&mut self.normalised, &mut self.projected),
        );
        self.position += 1;
        Ok(())
    }

    /// The logits of the token that follows the last one evaluated.
    pub fn logits(&mut self) -> &[f32] {
        let model = self.model;
        model.read_residual(
            &self.residual,
            &self.prediction.output_norm,
            Some(&self.prediction.output_streams),
            &mut self.normalised,
        );
        model.multiply(
            &model.output,
            &[&model.output],
            &self.normalised,
            &mut self.logits,
        );
        &self.logits
    }

    /// Number of positions evaluated so far.
    pub fn position(&self) -> usize {
        self.position
    }

    /// Saves the state at the present position, in place of any saved before.
    /// The residual of the last token is not part of it: the evaluation after
    /// [`restore`](Self::restore) requires that of the model.
    pub fn save(&mut self) {
        self.saved = Some((self.position, self.state.save()));
    }

    /// Returns to the saved state, which remains saved.
    ///
    /// # Panics
    ///
    /// If no state is saved.
    pub fn restore(&mut self) {
        let (position, state) = self.saved.as_ref().expect("a state is saved");
        self.state.restore(state);
        self.position = *position;
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use crate::gguf::tests::{GgufBuilder, parse};
    use crate::gguf::{GgmlType, GgufError};
    use crate::model::{QWEN4_ARCHITECTURE, TOKEN_EMBEDDING_TENSOR};
    use crate::reference::qwen4::tests::{VOCABULARY, qwen4_model};
    use crate::reference::tests::randomise_tensor;
    use crate::weights::WeightsError;

    const TOKENS: [u32; 12] = [5, 1, 3, 7, 2, 2, 11, 0, 4, 9, 8, 6];

    /// `builder`, a model of [`qwen4_model`], with the metadata of a
    /// prediction layer after its two layers.
    fn describe_prediction_layer(builder: GgufBuilder) -> GgufBuilder {
        let key = |suffix: &str| format!("{QWEN4_ARCHITECTURE}.{suffix}");
        [
            "block_count",
            "attention.recurrent_layers",
            "attention.compress_ratios",
        ]
        .iter()
        .fold(builder, |builder, suffix| builder.without(&key(suffix)))
        .u32(&key("block_count"), 3)
        .u32(&key("nextn_predict_layers"), 1)
        .bool_array(&key("attention.recurrent_layers"), &[true, false, false])
        .u64_array(&key("attention.compress_ratios"), &[0, 2, 2])
    }

    /// The tensors of the prediction layer: those of the attention layer of
    /// `model` and its own.
    fn prediction_tensors(model: &[u8]) -> Vec<(String, Vec<u64>)> {
        let layer = parse(model)
            .unwrap()
            .tensors
            .into_iter()
            .filter_map(|tensor| {
                let suffix = tensor.name.strip_prefix("blk.1.")?;
                Some((format!("blk.2.{suffix}"), tensor.dimensions))
            });
        let own: [(&str, &[u64]); 6] = [
            ("enorm", &[16]),
            ("hnorm", &[48]),
            ("eh_proj", &[32, 16]),
            ("hc_head_norm", &[48]),
            ("hc_head_down", &[48, 16]),
            ("hc_head_up", &[16, 48]),
        ];
        layer
            .chain(own.map(|(name, dimensions)| {
                (format!("blk.2.nextn.{name}.weight"), dimensions.to_vec())
            }))
            .collect()
    }

    /// Fills every tensor of a file with values that depend on its name alone.
    fn randomise(mut bytes: Vec<u8>) -> Vec<u8> {
        for tensor in parse(&bytes).unwrap().tensors {
            let seed = tensor
                .name
                .bytes()
                .fold(7_u64, |seed, byte| seed * 31 % 1_000_003 + u64::from(byte));
            randomise_tensor(&mut bytes, &tensor.name, seed);
        }
        bytes
    }

    /// The bytes of a file that holds the prediction layer of
    /// [`qwen4_model`] and a copy of the token embedding.
    fn separate_prediction_layer() -> GgufBuilder {
        // The hyperparameters are taken from a model without its tensors.
        let mut builder = describe_prediction_layer(qwen4_model(true).without_tensors()).tensor(
            TOKEN_EMBEDDING_TENSOR,
            &[16, VOCABULARY],
            GgmlType::F32,
        );
        for (name, dimensions) in prediction_tensors(&qwen4_model(true).build()) {
            builder = builder.tensor(&name, &dimensions, GgmlType::F32);
        }
        builder
    }

    /// The model of [`qwen4_model`] with a prediction layer, every tensor
    /// being pseudo-random.
    pub(crate) fn predicting_model() -> ReferenceModel {
        let mut builder = describe_prediction_layer(qwen4_model(true));
        for (name, dimensions) in prediction_tensors(&qwen4_model(true).build()) {
            builder = builder.tensor(&name, &dimensions, GgmlType::F32);
        }
        ReferenceModel::load(ModelWeights::from_bytes(&randomise(builder.build()))).unwrap()
    }

    /// The logits of the prediction layer after each of `TOKENS`.
    fn predictions(model: &ReferenceModel) -> Vec<Vec<f32>> {
        let mut session = model.session(TOKENS.len());
        let mut prediction = model.prediction_session(TOKENS.len()).unwrap();
        TOKENS
            .iter()
            .map(|&token| {
                prediction
                    .evaluate(Some(session.residual()), token)
                    .unwrap();
                session.evaluate(token).unwrap();
                prediction.logits().to_vec()
            })
            .collect()
    }

    #[test]
    fn splits_the_columns_of_the_projection() {
        let model = predicting_model();
        let weights = model.weights();
        let projection = &model.prediction().unwrap().projection;
        let columns = projection.input_length / 2;
        let (first, second) = projection.split_columns(columns).unwrap();
        for row in 0..projection.output_length {
            let mut whole = vec![0.0; 2 * columns];
            projection.dequantise_row(weights, row, &mut whole);
            let mut halves = vec![0.0; 2 * columns];
            let (left, right) = halves.split_at_mut(columns);
            first.dequantise_row(weights, row, left);
            second.dequantise_row(weights, row, right);
            assert_eq!(halves, whole, "row {row}");
        }
        assert!(projection.split_columns(2 * columns).is_none());
    }

    #[test]
    fn joins_a_separate_prediction_layer() {
        let whole = predicting_model();
        let mut weights = ModelWeights::from_bytes(&randomise(qwen4_model(true).build()));
        weights
            .join_prediction_layers(ModelWeights::from_bytes(&randomise(
                separate_prediction_layer().build(),
            )))
            .unwrap();
        let joined = ReferenceModel::load(weights).unwrap();
        assert_eq!(joined.config(), whole.config());
        assert_eq!(joined.config().layer_count, 2);
        assert_eq!(joined.config().attention_layer_count(), 1);
        let expected = predictions(&whole);
        assert!(expected.iter().flatten().all(|logit| logit.is_finite()));
        assert_ne!(expected[0], expected[1]);
        assert_eq!(predictions(&joined), expected);
    }

    /// The prediction layer leaves the forward pass as it is without one.
    #[test]
    fn leaves_the_model_unchanged() {
        let with = predicting_model();
        let without = ReferenceModel::load(ModelWeights::from_bytes(&randomise(
            qwen4_model(true).build(),
        )))
        .unwrap();
        assert!(without.prediction_session(1).is_none());
        let mut sessions = [with.session(TOKENS.len()), without.session(TOKENS.len())];
        for token in TOKENS {
            let [first, second] = &mut sessions;
            assert_eq!(
                first.evaluate_with_logits(token).unwrap(),
                second.evaluate_with_logits(token).unwrap()
            );
        }
    }

    /// Drafts that are withdrawn, within and between blocks of the indexer,
    /// leave no trace in later predictions.
    #[test]
    fn withdraws_drafts() {
        let model = predicting_model();
        let expected = predictions(&model);
        for draft_length in 1..4 {
            let mut session = model.session(TOKENS.len());
            let mut prediction = model
                .prediction_session(TOKENS.len() + draft_length)
                .unwrap();
            for (&token, expected) in TOKENS.iter().zip(&expected) {
                prediction
                    .evaluate(Some(session.residual()), token)
                    .unwrap();
                assert_eq!(prediction.logits(), expected);
                prediction.save();
                for draft in 0..draft_length {
                    prediction.evaluate(None, 12 + draft as u32).unwrap();
                }
                prediction.restore();
                session.evaluate(token).unwrap();
            }
        }
    }

    #[test]
    fn refuses_the_prediction_layer_of_another_model() {
        let key = |suffix: &str| format!("{QWEN4_ARCHITECTURE}.{suffix}");
        let join = |source: GgufBuilder| {
            let mut weights = ModelWeights::from_bytes(&qwen4_model(true).build());
            let joined = weights.join_prediction_layers(ModelWeights::from_bytes(&source.build()));
            (weights, joined)
        };
        let source = separate_prediction_layer;
        let altered =
            |suffix: &str, value: u32| source().without(&key(suffix)).u32(&key(suffix), value);
        for other in [
            altered("nextn_predict_layers", 0),
            altered("nextn_predict_layers", 2),
            altered("block_count", 4),
            altered("expert_used_count", 3),
            source()
                .without(&key("attention.compress_ratios"))
                .u64_array(&key("attention.compress_ratios"), &[2, 2, 2]),
            qwen4_model(true),
        ] {
            assert!(matches!(
                join(other).1,
                Err(WeightsError::Gguf(GgufError::Malformed(_)))
            ));
        }
        let (mut weights, joined) = join(source());
        joined.unwrap();
        assert!(
            weights
                .join_prediction_layers(ModelWeights::from_bytes(&source().build()))
                .is_err(),
            "a second prediction layer"
        );
    }
}
