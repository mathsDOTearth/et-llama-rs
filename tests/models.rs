//! Tests against real model files, which are not part of the repository.
//!
//! Each test reads the path of its model from an environment variable and
//! passes without checking anything when the variable is unset:
//!
//! - `ET_LLAMA_STORIES`: `stories260K.gguf` (TinyStories, SentencePiece, F32);
//! - `ET_LLAMA_QWEN2`: `qwen2.5-0.5b-instruct-q8_0.gguf` (byte-level BPE,
//!   Q8_0, attention biases);
//! - `ET_LLAMA_QWEN35`: `Qwen3.5-0.8B-Q8_0.gguf` (Gated DeltaNet layers, gated
//!   attention);
//! - `ET_LLAMA_QWEN35_4B`: `Qwen3.5-4B-Q8_0.gguf` (two value heads per key
//!   head, layer kinds given per layer);
//! - `ET_LLAMA_QWEN36`: `Qwen3.6-35B-A3B-Q4_K_M.gguf` (mixture of experts);
//! - `ET_LLAMA_QWEN4`: `Qwen4-35B-A3B-Q4_K_M-00001-of-00003.gguf`, with the
//!   other parts beside it (hyper-connections, block-sparse attention, n-gram
//!   embedding);
//! - `ET_LLAMA_QWEN4_PREDICTION`: `mtp-Qwen4-35B-A3B-Q4_K.gguf` (prediction
//!   layer), which requires `ET_LLAMA_QWEN4` as well;
//! - `ET_LLAMA_LLAMA31_8B`: `Meta-Llama-3.1-8B-Instruct-Q4_K_M.gguf` (rotary
//!   frequency factors of `rope_freqs.weight`).
//!
//! ```text
//! ET_LLAMA_STORIES=~/models/stories260K.gguf \
//! ET_LLAMA_QWEN2=~/models/qwen2.5-0.5b-instruct-q8_0.gguf \
//! ET_LLAMA_QWEN35=~/models/Qwen3.5-0.8B-Q8_0.gguf \
//! ET_LLAMA_QWEN35_4B=~/models/Qwen3.5-4B-Q8_0.gguf \
//! ET_LLAMA_QWEN36=~/models/Qwen3.6-35B-A3B-Q4_K_M.gguf \
//! ET_LLAMA_QWEN4=~/models/Qwen4-35B-A3B-Q4_K_M/Qwen4-35B-A3B-Q4_K_M-00001-of-00003.gguf \
//! ET_LLAMA_QWEN4_PREDICTION=~/models/Qwen4-35B-A3B-MTP/mtp-Qwen4-35B-A3B-Q4_K.gguf \
//! ET_LLAMA_LLAMA31_8B=~/models/Meta-Llama-3.1-8B-Instruct-Q4_K_M.gguf \
//!     cargo test --release --test models -- --nocapture
//! ```
//!
//! The expected texts are the greedy continuations that the reference
//! implementation produced when the tests were written; they check that later
//! changes leave the reference unchanged, not agreement with llama.cpp.

use std::path::PathBuf;

use et_llama::reference::{ReferenceModel, greedy};
use et_llama::tokeniser::{TokenId, Tokeniser};
use et_llama::weights::ModelWeights;

/// Path given by the environment variable `variable`, if set.
fn model_path(variable: &str) -> Option<PathBuf> {
    match std::env::var_os(variable) {
        Some(path) => Some(PathBuf::from(path)),
        None => {
            eprintln!("{variable} is not set; test skipped");
            None
        }
    }
}

fn load(path: &PathBuf) -> (ReferenceModel, Tokeniser) {
    let weights = ModelWeights::open(path).expect("model opens");
    let tokeniser = Tokeniser::from_gguf(weights.gguf()).expect("tokeniser loads");
    let model = ReferenceModel::load(weights).expect("model loads");
    (model, tokeniser)
}

/// Greedy continuation of `prompt_tokens` by `count` tokens, stopping early at
/// an end-of-generation token.
fn continue_greedily(
    model: &ReferenceModel,
    tokeniser: &Tokeniser,
    prompt_tokens: &[TokenId],
    count: usize,
) -> Vec<TokenId> {
    let mut session = model.session(prompt_tokens.len() + count);
    let (last, earlier) = prompt_tokens.split_last().expect("prompt is not empty");
    for &token in earlier {
        session.evaluate(token).unwrap();
    }
    let mut next = greedy(session.evaluate_with_logits(*last).unwrap());
    let mut generated = Vec::new();
    while generated.len() < count && !tokeniser.vocabulary().is_end_of_generation(next) {
        generated.push(next);
        next = greedy(session.evaluate_with_logits(next).unwrap());
    }
    generated
}

const ROUND_TRIP_TEXTS: &[&str] = &[
    "Hello, world!",
    "  leading spaces, trailing spaces  ",
    "Tabs\tand\nnew\n\nlines\r\n",
    "Numbers 3.14159 and 1234567890",
    "It's, we'll, they'd, I'M",
    "\u{4f60}\u{597d}\u{ff0c}\u{4e16}\u{754c} caf\u{e9} na\u{ef}ve \u{1f680}",
    "fn main() {\n    println!(\"x\");\n}\n",
];

#[test]
fn stories_tokenises_and_generates() {
    let Some(path) = model_path("ET_LLAMA_STORIES") else {
        return;
    };
    let (model, tokeniser) = load(&path);
    assert_eq!(
        tokeniser.encode("Once upon a time", true, false),
        vec![1, 403, 407, 261, 378]
    );
    for text in ROUND_TRIP_TEXTS.iter().filter(|text| text.is_ascii()) {
        let tokens = tokeniser.encode(text, false, false);
        assert_eq!(tokeniser.decode(&tokens), *text, "tokens {tokens:?}");
    }
    let begin = tokeniser.encode("", true, false);
    assert_eq!(begin, vec![1]);
    let generated = continue_greedily(&model, &tokeniser, &begin, 24);
    let text = tokeniser.decode(&generated);
    assert!(
        text.starts_with("Once upon a time, there was a little girl named Lily."),
        "{text:?}"
    );
}

#[test]
fn qwen2_tokenises_and_generates() {
    let Some(path) = model_path("ET_LLAMA_QWEN2") else {
        return;
    };
    let (model, tokeniser) = load(&path);
    assert_eq!(
        tokeniser.encode("Hello, world!", true, false),
        vec![9707, 11, 1879, 0]
    );
    assert_eq!(
        tokeniser.encode("<|im_start|>user", true, true),
        vec![151644, 872]
    );
    // Byte-level BPE represents every text exactly.
    for text in ROUND_TRIP_TEXTS {
        let tokens = tokeniser.encode(text, false, false);
        assert_eq!(tokeniser.decode(&tokens), *text, "tokens {tokens:?}");
    }
    let prompt = tokeniser.encode("The capital of France is", true, false);
    let generated = continue_greedily(&model, &tokeniser, &prompt, 8);
    let text = tokeniser.decode(&generated);
    assert!(text.starts_with(" Paris."), "{text:?}");
}

#[test]
fn qwen35_tokenises_and_generates() {
    check_qwen35("ET_LLAMA_QWEN35");
}

#[test]
fn qwen35_4b_tokenises_and_generates() {
    check_qwen35("ET_LLAMA_QWEN35_4B");
}

/// The tokeniser of Qwen3.6 is that of Qwen3.5.
#[test]
fn qwen36_tokenises_and_generates() {
    check_qwen35("ET_LLAMA_QWEN36");
}

/// The texts of the check have the same tokens in Qwen4 as in Qwen3.5.
#[test]
fn qwen4_tokenises_and_generates() {
    check_qwen35("ET_LLAMA_QWEN4");
}

/// Number of tokens that the prediction layer drafts in succession.
const DRAFT_LENGTH: usize = 3;

/// The drafts of the prediction layer agree with the greedy continuation of
/// the model as often as is to be expected of a trained layer: another
/// normalisation, position or residual would leave next to no agreement.
#[test]
fn qwen4_prediction_layer_drafts_the_continuation() {
    let (Some(model_file), Some(prediction_file)) = (
        model_path("ET_LLAMA_QWEN4"),
        model_path("ET_LLAMA_QWEN4_PREDICTION"),
    ) else {
        return;
    };
    let mut weights = ModelWeights::open(model_file).expect("model opens");
    weights
        .add_prediction_layers(prediction_file)
        .expect("prediction layer belongs to the model");
    let tokeniser = Tokeniser::from_gguf(weights.gguf()).expect("tokeniser loads");
    let model = ReferenceModel::load(weights).expect("model loads");
    let count = 96;
    let mut accepted = [0; DRAFT_LENGTH];
    let mut attempts = 0;
    for prompt in [
        "The history of the steam engine begins with",
        "/// Returns the greatest common divisor of two integers.\npub fn gcd(",
    ] {
        let prompt = tokeniser.encode(prompt, true, false);
        let capacity = prompt.len() + count + DRAFT_LENGTH;
        let mut session = model.session(capacity);
        let mut prediction = model
            .prediction_session(capacity)
            .expect("layer is present");
        // The tokens of the sequence and, for each position of the
        // continuation, the drafts of the tokens after it.
        let mut tokens = prompt.clone();
        let mut drafts = Vec::new();
        for position in 0..prompt.len() + count {
            let token = tokens[position];
            prediction
                .evaluate(Some(session.residual()), token)
                .unwrap();
            if position >= prompt.len() {
                prediction.save();
                let mut draft = [0; DRAFT_LENGTH];
                for (index, drafted) in draft.iter_mut().enumerate() {
                    *drafted = greedy(prediction.logits());
                    if index + 1 < DRAFT_LENGTH {
                        prediction.evaluate(None, *drafted).unwrap();
                    }
                }
                prediction.restore();
                drafts.push((position, draft));
            }
            let next = greedy(session.evaluate_with_logits(token).unwrap());
            if position + 1 == tokens.len() {
                tokens.push(next);
            }
        }
        for (position, draft) in drafts {
            let Some(continuation) = tokens.get(position + 1..position + 1 + DRAFT_LENGTH) else {
                continue;
            };
            attempts += 1;
            let agreeing = draft
                .iter()
                .zip(continuation)
                .take_while(|(draft, token)| draft == token)
                .count();
            for count in &mut accepted[..agreeing] {
                *count += 1;
            }
        }
        eprintln!("{:?}", tokeniser.decode(&tokens));
        eprintln!("of {attempts} drafts, accepted to each length: {accepted:?}");
    }
    assert!(2 * accepted[0] > attempts, "{accepted:?} of {attempts}");
}

/// The expected tokens are those of llama.cpp. The words written with
/// combining marks distinguish the pre-tokeniser "qwen35" from "qwen2".
fn check_qwen35(model_variable: &str) {
    let Some(path) = model_path(model_variable) else {
        return;
    };
    let (model, tokeniser) = load(&path);
    for (text, expected) in [
        ("Hello, world!", &[9419, 11, 1814, 0][..]),
        (
            "\u{939}\u{93f}\u{928}\u{94d}\u{926}\u{940} \u{92d}\u{93e}\u{937}\u{93e}",
            &[215989, 150127, 177453, 181651, 149050, 23121],
        ),
        ("..\u{301} !\u{301}a", &[486, 52033, 729, 52033, 64]),
    ] {
        assert_eq!(tokeniser.encode(text, true, false), expected, "{text:?}");
    }
    for text in ROUND_TRIP_TEXTS {
        let tokens = tokeniser.encode(text, false, false);
        assert_eq!(tokeniser.decode(&tokens), *text, "tokens {tokens:?}");
    }
    let prompt = tokeniser.encode(
        "The Fibonacci sequence begins 0, 1, 1, 2, 3, 5,",
        true,
        false,
    );
    let generated = continue_greedily(&model, &tokeniser, &prompt, 12);
    let text = tokeniser.decode(&generated);
    assert!(text.starts_with(" 8, 13, 21"), "{text:?}");
}

/// Frequency factor of rotary pair `pair` under the Llama 3 scaling of the
/// published Llama 3.1 configuration (`rope_scaling`: factor 8, low and high
/// frequency factors 1 and 4, original context 8192), from which the
/// converter of llama.cpp computes `rope_freqs.weight`.
fn llama31_frequency_factor(inverse_frequency: f64) -> f64 {
    const FACTOR: f64 = 8.0;
    const LOW_FREQUENCY_FACTOR: f64 = 1.0;
    const HIGH_FREQUENCY_FACTOR: f64 = 4.0;
    const ORIGINAL_CONTEXT: f64 = 8192.0;
    let wavelength = 2.0 * std::f64::consts::PI / inverse_frequency;
    if wavelength < ORIGINAL_CONTEXT / HIGH_FREQUENCY_FACTOR {
        1.0
    } else if wavelength > ORIGINAL_CONTEXT / LOW_FREQUENCY_FACTOR {
        FACTOR
    } else {
        let smooth = (ORIGINAL_CONTEXT / wavelength - LOW_FREQUENCY_FACTOR)
            / (HIGH_FREQUENCY_FACTOR - LOW_FREQUENCY_FACTOR);
        1.0 / ((1.0 - smooth) / FACTOR + smooth)
    }
}

/// The rotary inverse frequencies of Llama 3.1 8B are those of base 500000
/// over 128 dimensions divided by the Llama 3 frequency factors, pair for
/// pair, and without the factors those of base 500000 alone.
#[test]
fn llama31_rotary_frequency_factors() {
    let Some(path) = model_path("ET_LLAMA_LLAMA31_8B") else {
        return;
    };
    let (model, _) = load(&path);
    let rope = model.rope();
    assert_eq!(rope.rotated_dimensions, 128);
    assert_eq!(rope.inverse_frequencies.len(), 64);
    let unscaled = |pair: usize| 500000f64.powf(-2.0 * pair as f64 / 128.0);
    let mut scaled_pairs = 0;
    for (pair, &inverse_frequency) in rope.inverse_frequencies.iter().enumerate() {
        let factor = llama31_frequency_factor(unscaled(pair));
        let expected = unscaled(pair) / factor;
        let relative = (f64::from(inverse_frequency) - expected).abs() / expected;
        assert!(
            relative < 1e-5,
            "pair {pair}: {inverse_frequency} against {expected} (factor {factor})"
        );
        if factor > 1.0 {
            scaled_pairs += 1;
        }
    }
    // The pairs of wavelength above 2048 positions, 29 to 63.
    assert_eq!(scaled_pairs, 35);

    let model = model
        .with_rope_frequency_factors(false)
        .expect("rotary embedding derives without the factors");
    for (pair, &inverse_frequency) in model.rope().inverse_frequencies.iter().enumerate() {
        let relative = (f64::from(inverse_frequency) - unscaled(pair)).abs() / unscaled(pair);
        assert!(
            relative < 1e-5,
            "pair {pair} without factors: {inverse_frequency}"
        );
    }
}
