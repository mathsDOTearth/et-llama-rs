//! Tokenisers reconstructed from GGUF metadata.
//!
//! Two algorithms are provided, selected by `tokenizer.ggml.model`:
//!
//! - `llama`: SentencePiece-style tokenisation by merging the adjacent pair
//!   of highest score, with fallback to byte tokens ([`sentencepiece`]);
//! - `gpt2`: byte-level byte-pair encoding, after splitting the text into
//!   words with the regular expression of the pre-tokeniser named by
//!   `tokenizer.ggml.pre` ([`byte_pair`]).
//!
//! Both follow the behaviour of llama.cpp, so that token sequences agree with
//! those of the reference implementation. Special tokens (control and
//! user-defined tokens) are split out of the text before either algorithm
//! runs.

pub mod byte_pair;
pub mod sentencepiece;

use std::collections::HashMap;
use std::fmt;

use crate::gguf::{GgufFile, MetadataTypeError, MetadataValue};
use byte_pair::BytePairEncoder;

/// Failure to construct a tokeniser from GGUF metadata.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum TokeniserError {
    /// A required key is absent or of the wrong type.
    MissingKey(&'static str),
    /// An optional key holds a value of the wrong type.
    WrongType(MetadataTypeError),
    /// The tokeniser model or pre-tokeniser is not supported.
    Unsupported(String),
    /// The metadata is inconsistent.
    Malformed(String),
}

impl fmt::Display for TokeniserError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::MissingKey(key) => {
                write!(formatter, "metadata key {key} is absent or malformed")
            }
            Self::WrongType(error) => write!(formatter, "{error}"),
            Self::Unsupported(reason) => write!(formatter, "unsupported tokeniser: {reason}"),
            Self::Malformed(reason) => write!(formatter, "malformed tokeniser: {reason}"),
        }
    }
}

impl std::error::Error for TokeniserError {}

impl From<MetadataTypeError> for TokeniserError {
    fn from(error: MetadataTypeError) -> Self {
        Self::WrongType(error)
    }
}

/// Identifier of a token: its index in the vocabulary.
pub type TokenId = u32;

/// Kind of a vocabulary entry (`tokenizer.ggml.token_type`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TokenKind {
    Normal,
    Unknown,
    /// A special token such as beginning- or end-of-sequence, rendered as
    /// nothing in ordinary output.
    Control,
    /// A special token added to the vocabulary and rendered as its text.
    UserDefined,
    Unused,
    /// A token standing for one byte, written `<0xXX>`.
    Byte,
}

impl TokenKind {
    fn from_code(code: u64) -> Self {
        match code {
            2 => Self::Unknown,
            3 => Self::Control,
            4 => Self::UserDefined,
            5 => Self::Unused,
            6 => Self::Byte,
            _ => Self::Normal,
        }
    }
}

/// Texts of control tokens that end generation in common chat models, in
/// addition to the tokens the metadata names.
const END_OF_GENERATION_TEXTS: &[&str] = &[
    "</s>",
    "<|endoftext|>",
    "<|end_of_text|>",
    "<|eot_id|>",
    "<|eom_id|>",
    "<|im_end|>",
    "<end_of_turn>",
];

/// The token list and special tokens common to both algorithms.
#[derive(Clone, Debug)]
pub struct Vocabulary {
    texts: Vec<String>,
    kinds: Vec<TokenKind>,
    scores: Vec<f32>,
    identifiers: HashMap<String, TokenId>,
    /// Beginning-of-sequence token.
    pub begin_of_sequence: Option<TokenId>,
    /// End-of-sequence token.
    pub end_of_sequence: Option<TokenId>,
    /// Token substituted for text that cannot be represented otherwise.
    pub unknown: Option<TokenId>,
    /// Whether encoding with special tokens prepends `begin_of_sequence`.
    pub add_begin_of_sequence: bool,
    /// Whether encoding with special tokens appends `end_of_sequence`.
    pub add_end_of_sequence: bool,
    end_of_generation: Vec<TokenId>,
    /// Special tokens, longest text first, for splitting them out of text.
    special_tokens: Vec<TokenId>,
}

impl Vocabulary {
    /// Number of tokens.
    pub fn len(&self) -> usize {
        self.texts.len()
    }

    /// Whether the vocabulary is empty.
    pub fn is_empty(&self) -> bool {
        self.texts.is_empty()
    }

    /// Stored text of `token`.
    pub fn text(&self, token: TokenId) -> &str {
        &self.texts[token as usize]
    }

    /// Kind of `token`.
    pub fn kind(&self, token: TokenId) -> TokenKind {
        self.kinds[token as usize]
    }

    /// Score of `token`; zero when the metadata gives none.
    pub fn score(&self, token: TokenId) -> f32 {
        self.scores.get(token as usize).copied().unwrap_or(0.0)
    }

    /// The token whose stored text is `text`.
    pub fn identifier(&self, text: &str) -> Option<TokenId> {
        self.identifiers.get(text).copied()
    }

    /// Whether `token` ends generation.
    pub fn is_end_of_generation(&self, token: TokenId) -> bool {
        self.end_of_generation.contains(&token)
    }

    /// Reads the vocabulary. `default_add_begin_of_sequence` applies when the
    /// metadata does not say whether to add the beginning-of-sequence token.
    fn from_gguf(
        file: &GgufFile,
        default_add_begin_of_sequence: bool,
    ) -> Result<Self, TokeniserError> {
        let texts: Vec<String> = file
            .metadata("tokenizer.ggml.tokens")
            .and_then(MetadataValue::as_array)
            .ok_or(TokeniserError::MissingKey("tokenizer.ggml.tokens"))?
            .iter()
            .map(|value| value.as_str().map(str::to_owned))
            .collect::<Option<_>>()
            .ok_or(TokeniserError::MissingKey("tokenizer.ggml.tokens"))?;
        if texts.is_empty() || texts.len() > TokenId::MAX as usize {
            return Err(TokeniserError::Malformed(format!(
                "{} tokens in the vocabulary",
                texts.len()
            )));
        }
        let kinds = match file.metadata("tokenizer.ggml.token_type") {
            None => vec![TokenKind::Normal; texts.len()],
            Some(value) => value
                .as_array()
                .filter(|values| values.len() == texts.len())
                .and_then(|values| {
                    values
                        .iter()
                        .map(|value| value.as_u64().map(TokenKind::from_code))
                        .collect::<Option<Vec<_>>>()
                })
                .ok_or(TokeniserError::MissingKey("tokenizer.ggml.token_type"))?,
        };
        let scores = match file.metadata("tokenizer.ggml.scores") {
            None => Vec::new(),
            Some(value) => value
                .as_array()
                .filter(|values| values.len() == texts.len())
                .and_then(|values| {
                    values
                        .iter()
                        .map(MetadataValue::as_f32)
                        .collect::<Option<Vec<_>>>()
                })
                .ok_or(TokeniserError::MissingKey("tokenizer.ggml.scores"))?,
        };
        let mut identifiers = HashMap::with_capacity(texts.len());
        for (index, text) in texts.iter().enumerate() {
            // The first occurrence of a duplicated text is kept, as in
            // llama.cpp.
            identifiers.entry(text.clone()).or_insert(index as TokenId);
        }

        let token_count = texts.len() as u64;
        let token_key = |key: &str| -> Result<Option<TokenId>, MetadataTypeError> {
            Ok(file
                .optional_u64(key)?
                .filter(|&token| token < token_count)
                .map(|token| token as TokenId))
        };
        let begin_of_sequence = token_key("tokenizer.ggml.bos_token_id")?;
        let end_of_sequence = token_key("tokenizer.ggml.eos_token_id")?;
        let unknown = token_key("tokenizer.ggml.unknown_token_id")?;

        let mut end_of_generation: Vec<TokenId> = [
            end_of_sequence,
            token_key("tokenizer.ggml.eot_token_id")?,
            token_key("tokenizer.ggml.eom_token_id")?,
        ]
        .into_iter()
        .flatten()
        .collect();
        for text in END_OF_GENERATION_TEXTS {
            if let Some(&token) = identifiers.get(*text)
                && kinds[token as usize] == TokenKind::Control
                && !end_of_generation.contains(&token)
            {
                end_of_generation.push(token);
            }
        }

        let mut special_tokens: Vec<TokenId> = (0..texts.len() as TokenId)
            .filter(|&token| {
                matches!(
                    kinds[token as usize],
                    TokenKind::Control | TokenKind::UserDefined | TokenKind::Unknown
                ) && !texts[token as usize].is_empty()
            })
            .collect();
        special_tokens.sort_by_key(|&token| std::cmp::Reverse(texts[token as usize].len()));

        Ok(Self {
            add_begin_of_sequence: file
                .optional_bool("tokenizer.ggml.add_bos_token")?
                .unwrap_or(default_add_begin_of_sequence),
            add_end_of_sequence: file
                .optional_bool("tokenizer.ggml.add_eos_token")?
                .unwrap_or(false),
            texts,
            kinds,
            scores,
            identifiers,
            begin_of_sequence,
            end_of_sequence,
            unknown,
            end_of_generation,
            special_tokens,
        })
    }
}

/// A piece of text awaiting tokenisation, or a special token already split
/// out of it.
#[derive(Clone, Debug, PartialEq, Eq)]
enum Fragment<'a> {
    Text(&'a str),
    Special(TokenId),
}

#[derive(Clone, Debug)]
enum Algorithm {
    SentencePiece { add_space_prefix: bool },
    BytePair(BytePairEncoder),
}

/// A tokeniser: vocabulary and algorithm.
#[derive(Clone, Debug)]
pub struct Tokeniser {
    vocabulary: Vocabulary,
    algorithm: Algorithm,
}

impl Tokeniser {
    /// Constructs the tokeniser described by the metadata of `file`.
    pub fn from_gguf(file: &GgufFile) -> Result<Self, TokeniserError> {
        let model = file
            .metadata("tokenizer.ggml.model")
            .and_then(MetadataValue::as_str)
            .ok_or(TokeniserError::MissingKey("tokenizer.ggml.model"))?;
        // Only byte-level BPE requires the key; SentencePiece has no
        // pre-tokeniser.
        let pre_tokeniser = file.optional_str("tokenizer.ggml.pre")?;
        // As in llama.cpp, SentencePiece and the Llama 3 tokeniser add the
        // beginning-of-sequence token unless the metadata says otherwise.
        let default_add_begin_of_sequence =
            model == "llama" || matches!(pre_tokeniser, Some("llama-bpe" | "llama3"));
        let vocabulary = Vocabulary::from_gguf(file, default_add_begin_of_sequence)?;
        let algorithm = match model {
            "llama" => Algorithm::SentencePiece {
                add_space_prefix: file
                    .optional_bool("tokenizer.ggml.add_space_prefix")?
                    .unwrap_or(true),
            },
            "gpt2" => {
                let pre_tokeniser =
                    pre_tokeniser.ok_or(TokeniserError::MissingKey("tokenizer.ggml.pre"))?;
                let merges = file
                    .metadata("tokenizer.ggml.merges")
                    .and_then(MetadataValue::as_array)
                    .ok_or(TokeniserError::MissingKey("tokenizer.ggml.merges"))?;
                let merges: Vec<&str> = merges
                    .iter()
                    .map(MetadataValue::as_str)
                    .collect::<Option<_>>()
                    .ok_or(TokeniserError::MissingKey("tokenizer.ggml.merges"))?;
                Algorithm::BytePair(BytePairEncoder::new(&merges, pre_tokeniser)?)
            }
            other => {
                return Err(TokeniserError::Unsupported(format!(
                    "tokenizer.ggml.model {other:?}"
                )));
            }
        };
        Ok(Self {
            vocabulary,
            algorithm,
        })
    }

    /// The vocabulary.
    pub fn vocabulary(&self) -> &Vocabulary {
        &self.vocabulary
    }

    /// Whether encoding prefixes a space to the text, which decoding then
    /// removes from the first token.
    pub fn adds_space_prefix(&self) -> bool {
        matches!(
            self.algorithm,
            Algorithm::SentencePiece {
                add_space_prefix: true
            }
        )
    }

    /// Encodes `text`.
    ///
    /// With `add_special`, the beginning- and end-of-sequence tokens are added
    /// as the metadata directs. User-defined tokens are always recognised in
    /// the text; control tokens (such as `<|im_start|>`) only with
    /// `parse_special`, as needed for a rendered chat template.
    pub fn encode(&self, text: &str, add_special: bool, parse_special: bool) -> Vec<TokenId> {
        self.encode_without(None, text, add_special, parse_special)
    }

    /// As [`encode`](Self::encode) with the special tokens in `text`
    /// recognised, except those interrupted by `marker`. The markers are then
    /// removed, so that the text of such a token is encoded as ordinary text.
    pub(crate) fn encode_marked(
        &self,
        marker: char,
        text: &str,
        add_special: bool,
    ) -> Vec<TokenId> {
        self.encode_without(Some(marker), text, add_special, true)
    }

    /// The texts of the tokens that [`encode`](Self::encode) recognises only
    /// with `parse_special`.
    pub(crate) fn control_token_texts(&self) -> impl Iterator<Item = &str> {
        let vocabulary = &self.vocabulary;
        vocabulary
            .special_tokens
            .iter()
            .filter(|&&token| vocabulary.kind(token) != TokenKind::UserDefined)
            .map(|&token| vocabulary.text(token))
    }

    /// Encodes `text`, from which `marker`, if any, is removed once the
    /// special tokens have been found.
    fn encode_without(
        &self,
        marker: Option<char>,
        text: &str,
        add_special: bool,
        parse_special: bool,
    ) -> Vec<TokenId> {
        let vocabulary = &self.vocabulary;
        let mut output = Vec::new();
        let begin = vocabulary
            .begin_of_sequence
            .filter(|_| add_special && vocabulary.add_begin_of_sequence);
        output.extend(begin);

        // SentencePiece prefixes a space to text that starts the input or
        // follows a special token.
        let mut follows_special = true;
        for fragment in self.split_special_tokens(text, parse_special) {
            match fragment {
                Fragment::Special(token) => {
                    output.push(token);
                    follows_special = true;
                }
                Fragment::Text(text) => {
                    let unmarked = marker
                        .filter(|&marker| text.contains(marker))
                        .map(|marker| text.replace(marker, ""));
                    let text = unmarked.as_deref().unwrap_or(text);
                    match &self.algorithm {
                        Algorithm::SentencePiece { add_space_prefix } => {
                            let prefix = if *add_space_prefix && follows_special {
                                " "
                            } else {
                                ""
                            };
                            sentencepiece::encode(vocabulary, prefix, text, &mut output);
                        }
                        Algorithm::BytePair(encoder) => {
                            encoder.encode(vocabulary, text, &mut output);
                        }
                    }
                    follows_special = false;
                }
            }
        }

        if add_special && vocabulary.add_end_of_sequence {
            output.extend(vocabulary.end_of_sequence);
        }
        output
    }

    /// Splits the special tokens out of `text`, longest first.
    /// Empty text yields no fragments, so that it encodes to the added
    /// special tokens alone.
    fn split_special_tokens<'a>(&self, text: &'a str, parse_special: bool) -> Vec<Fragment<'a>> {
        let mut fragments = if text.is_empty() {
            Vec::new()
        } else {
            vec![Fragment::Text(text)]
        };
        for &token in &self.vocabulary.special_tokens {
            let kind = self.vocabulary.kind(token);
            if !parse_special && kind != TokenKind::UserDefined {
                continue;
            }
            let special_text = self.vocabulary.text(token);
            let mut split = Vec::with_capacity(fragments.len());
            for fragment in fragments {
                let Fragment::Text(mut remaining) = fragment else {
                    split.push(fragment);
                    continue;
                };
                while let Some(position) = remaining.find(special_text) {
                    if position > 0 {
                        split.push(Fragment::Text(&remaining[..position]));
                    }
                    split.push(Fragment::Special(token));
                    remaining = &remaining[position + special_text.len()..];
                }
                if !remaining.is_empty() {
                    split.push(Fragment::Text(remaining));
                }
            }
            fragments = split;
        }
        fragments
    }

    /// Bytes that `token` contributes to decoded text.
    ///
    /// Control tokens contribute nothing unless `render_special` is set. A
    /// byte token contributes a single byte, which may be part of a multi-byte
    /// UTF-8 sequence completed by the following tokens.
    pub fn token_bytes(&self, token: TokenId, render_special: bool) -> Vec<u8> {
        let vocabulary = &self.vocabulary;
        let text = vocabulary.text(token);
        match vocabulary.kind(token) {
            TokenKind::Control | TokenKind::Unused if !render_special => Vec::new(),
            TokenKind::Control | TokenKind::Unused | TokenKind::UserDefined => {
                text.as_bytes().to_vec()
            }
            TokenKind::Unknown => match self.algorithm {
                // llama.cpp renders the unknown token as U+2585.
                Algorithm::SentencePiece { .. } => "\u{2585}".as_bytes().to_vec(),
                Algorithm::BytePair(_) if render_special => text.as_bytes().to_vec(),
                Algorithm::BytePair(_) => Vec::new(),
            },
            TokenKind::Byte => match self.algorithm {
                Algorithm::SentencePiece { .. } => sentencepiece::byte_token_value(text)
                    .map_or_else(|| text.as_bytes().to_vec(), |byte| vec![byte]),
                Algorithm::BytePair(_) => byte_pair::decode_text(text),
            },
            TokenKind::Normal => match self.algorithm {
                Algorithm::SentencePiece { .. } => sentencepiece::unescape(text).into_bytes(),
                Algorithm::BytePair(_) => byte_pair::decode_text(text),
            },
        }
    }

    /// Decodes `tokens` to text, without special tokens.
    ///
    /// The space that SentencePiece prefixes to the input is removed from
    /// the first token. Invalid UTF-8 is replaced by U+FFFD.
    pub fn decode(&self, tokens: &[TokenId]) -> String {
        let mut bytes = Vec::new();
        // Only the first piece that contributes text loses its space.
        let mut strip_pending = self.adds_space_prefix();
        for &token in tokens {
            let piece = self.token_bytes(token, false);
            if piece.is_empty() {
                continue;
            }
            let strip = strip_pending && piece[0] == b' ';
            strip_pending = false;
            bytes.extend_from_slice(if strip { &piece[1..] } else { &piece });
        }
        String::from_utf8_lossy(&bytes).into_owned()
    }
}

/// Accumulates token bytes and releases them as complete UTF-8 text, for
/// streamed output in which a character may span several tokens.
#[derive(Clone, Debug, Default)]
pub struct Utf8Stream {
    pending: Vec<u8>,
}

impl Utf8Stream {
    /// Appends `bytes` and returns the longest prefix of the pending bytes
    /// that is complete text. Bytes that can never begin valid UTF-8 are
    /// released as U+FFFD.
    pub fn push(&mut self, bytes: &[u8]) -> String {
        self.pending.extend_from_slice(bytes);
        let mut text = String::new();
        loop {
            match std::str::from_utf8(&self.pending) {
                Ok(valid) => {
                    text.push_str(valid);
                    self.pending.clear();
                    return text;
                }
                Err(error) => {
                    let valid_length = error.valid_up_to();
                    text.push_str(
                        std::str::from_utf8(&self.pending[..valid_length])
                            .expect("prefix validated"),
                    );
                    match error.error_len() {
                        // An incomplete sequence at the end: wait for more.
                        None => {
                            self.pending.drain(..valid_length);
                            return text;
                        }
                        Some(invalid_length) => {
                            text.push(char::REPLACEMENT_CHARACTER);
                            self.pending.drain(..valid_length + invalid_length);
                        }
                    }
                }
            }
        }
    }

    /// Releases any bytes still pending, replacing an incomplete sequence by
    /// U+FFFD.
    pub fn finish(&mut self) -> String {
        let text = String::from_utf8_lossy(&self.pending).into_owned();
        self.pending.clear();
        text
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use crate::gguf::tests::{GgufBuilder, parse};

    /// Encodes an array of f32 metadata.
    pub(crate) fn f32_array(values: &[f32]) -> Vec<u8> {
        let mut payload = 6_u32.to_le_bytes().to_vec();
        payload.extend_from_slice(&(values.len() as u64).to_le_bytes());
        for value in values {
            payload.extend_from_slice(&value.to_le_bytes());
        }
        payload
    }

    /// Encodes an array of i32 metadata.
    pub(crate) fn i32_array(values: &[i32]) -> Vec<u8> {
        let mut payload = 5_u32.to_le_bytes().to_vec();
        payload.extend_from_slice(&(values.len() as u64).to_le_bytes());
        for value in values {
            payload.extend_from_slice(&value.to_le_bytes());
        }
        payload
    }

    /// Encodes boolean metadata.
    pub(crate) fn boolean(value: bool) -> Vec<u8> {
        vec![u8::from(value)]
    }

    #[test]
    fn streams_utf8_across_tokens() {
        let mut stream = Utf8Stream::default();
        let euro = "\u{20ac}".as_bytes();
        assert_eq!(stream.push(b"a"), "a");
        assert_eq!(stream.push(&euro[..1]), "");
        assert_eq!(stream.push(&euro[1..2]), "");
        assert_eq!(stream.push(&euro[2..]), "\u{20ac}");
        assert_eq!(stream.push(&[0xff, b'b']), "\u{fffd}b");
        assert_eq!(stream.push(&euro[..2]), "");
        assert_eq!(stream.finish(), "\u{fffd}");
    }

    #[test]
    fn requires_a_pre_tokeniser_for_byte_level_bpe_only() {
        let file = |model: &str, pre_tokeniser: Option<&str>| {
            let builder = GgufBuilder::new()
                .string("tokenizer.ggml.model", model)
                .string_array("tokenizer.ggml.tokens", &["a", "b"])
                .string_array("tokenizer.ggml.merges", &["a b"]);
            let builder = match pre_tokeniser {
                Some(name) => builder.string("tokenizer.ggml.pre", name),
                None => builder,
            };
            parse(&builder.build()).unwrap()
        };
        assert_eq!(
            Tokeniser::from_gguf(&file("gpt2", None)).unwrap_err(),
            TokeniserError::MissingKey("tokenizer.ggml.pre")
        );
        assert!(matches!(
            Tokeniser::from_gguf(&file("gpt2", Some("default"))),
            Err(TokeniserError::Unsupported(_))
        ));
        assert!(Tokeniser::from_gguf(&file("gpt2", Some("gpt2"))).is_ok());
        assert!(Tokeniser::from_gguf(&file("llama", None)).is_ok());
        assert!(Tokeniser::from_gguf(&file("llama", Some("default"))).is_ok());
    }

    #[test]
    fn rejects_optional_values_of_the_wrong_type() {
        for key in [
            "tokenizer.ggml.add_bos_token",
            "tokenizer.ggml.eos_token_id",
            "tokenizer.ggml.add_space_prefix",
        ] {
            let bytes = GgufBuilder::new()
                .string("tokenizer.ggml.model", "llama")
                .string_array("tokenizer.ggml.tokens", &["a", "b"])
                .string(key, "1")
                .build();
            assert!(matches!(
                Tokeniser::from_gguf(&parse(&bytes).unwrap()),
                Err(TokeniserError::WrongType(error)) if error.key == key
            ));
        }
    }

    #[test]
    fn splits_special_tokens_and_finds_end_of_generation() {
        let tokens = ["<s>", "</s>", "<|im_start|>", "<tool>", "a", "b"];
        let bytes = GgufBuilder::new()
            .string("tokenizer.ggml.model", "llama")
            .string_array("tokenizer.ggml.tokens", &tokens)
            .raw(
                "tokenizer.ggml.token_type",
                9,
                i32_array(&[3, 3, 3, 4, 1, 1]),
            )
            .raw(
                "tokenizer.ggml.scores",
                9,
                f32_array(&[0.0, 0.0, 0.0, 0.0, -1.0, -2.0]),
            )
            .u32("tokenizer.ggml.bos_token_id", 0)
            .u32("tokenizer.ggml.eos_token_id", 1)
            .raw("tokenizer.ggml.add_space_prefix", 7, boolean(false))
            .build();
        let tokeniser = Tokeniser::from_gguf(&parse(&bytes).unwrap()).unwrap();
        let vocabulary = tokeniser.vocabulary();
        assert!(vocabulary.add_begin_of_sequence);
        assert!(vocabulary.is_end_of_generation(1));
        assert!(!vocabulary.is_end_of_generation(0));

        // The user-defined token is always split out; the control token only
        // when special tokens are parsed.
        assert_eq!(
            tokeniser.split_special_tokens("a<tool>b<|im_start|>", false),
            vec![
                Fragment::Text("a"),
                Fragment::Special(3),
                Fragment::Text("b<|im_start|>")
            ]
        );
        assert_eq!(
            tokeniser.split_special_tokens("a<tool>b<|im_start|>", true),
            vec![
                Fragment::Text("a"),
                Fragment::Special(3),
                Fragment::Text("b"),
                Fragment::Special(2)
            ]
        );
        assert_eq!(tokeniser.encode("ab<tool>", true, false), vec![0, 4, 5, 3]);
        assert_eq!(tokeniser.encode("", true, false), vec![0]);
        assert_eq!(tokeniser.decode(&[0, 4, 3, 5, 1]), "a<tool>b");
        assert_eq!(tokeniser.token_bytes(1, true), b"</s>");
    }
}
