//! Tests against real model files, which are not part of the repository.
//!
//! Each test reads the path of its model from an environment variable and
//! passes without checking anything when the variable is unset:
//!
//! - `ET_LLAMA_STORIES`: `stories260K.gguf` (TinyStories, SentencePiece, F32);
//! - `ET_LLAMA_QWEN2`: `qwen2.5-0.5b-instruct-q8_0.gguf` (byte-level BPE,
//!   Q8_0, attention biases).
//!
//! ```text
//! ET_LLAMA_STORIES=~/models/stories260K.gguf \
//! ET_LLAMA_QWEN2=~/models/qwen2.5-0.5b-instruct-q8_0.gguf \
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
