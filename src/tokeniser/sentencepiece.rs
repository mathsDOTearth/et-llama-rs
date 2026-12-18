//! SentencePiece-style tokenisation (`tokenizer.ggml.model = llama`).
//!
//! Spaces are replaced by U+2581 and the text is split into characters. The
//! adjacent pair whose concatenation is a token of highest score is merged
//! repeatedly (ties going to the leftmost pair) until no pair concatenates to
//! a token. A final symbol that is not a token is emitted as byte tokens
//! `<0xXX>`, or as the unknown token if the vocabulary has no byte tokens.
//! This is the algorithm of llama.cpp's `llm_tokenizer_spm`.

use std::cmp::Ordering;
use std::collections::BinaryHeap;

use super::{TokenId, Vocabulary};

/// The character that stands for a space in SentencePiece vocabularies.
pub const SPACE_MARKER: char = '\u{2581}';

/// Replaces U+2581 by a space.
pub fn unescape(text: &str) -> String {
    text.replace(SPACE_MARKER, " ")
}

/// The byte that a token text of the form `<0xXX>` stands for.
pub fn byte_token_value(text: &str) -> Option<u8> {
    let digits = text.strip_prefix("<0x")?.strip_suffix('>')?;
    if digits.len() != 2 {
        return None;
    }
    u8::from_str_radix(digits, 16).ok()
}

/// A run of text in the symbol list, linked to its neighbours.
#[derive(Clone, Copy, Debug)]
struct Symbol {
    start: usize,
    length: usize,
    previous: Option<usize>,
    next: Option<usize>,
}

/// A candidate merge of symbol `left` with its right neighbour `right`.
#[derive(Clone, Copy, Debug)]
struct Bigram {
    left: usize,
    right: usize,
    score: f32,
    length: usize,
}

impl PartialEq for Bigram {
    fn eq(&self, other: &Self) -> bool {
        self.cmp(other) == Ordering::Equal
    }
}

impl Eq for Bigram {}

impl PartialOrd for Bigram {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl Ord for Bigram {
    /// Higher score first; among equal scores, the leftmost pair first.
    fn cmp(&self, other: &Self) -> Ordering {
        self.score
            .total_cmp(&other.score)
            .then_with(|| other.left.cmp(&self.left))
    }
}

/// Encodes `prefix` followed by `text`, appending the tokens to `output`.
pub(super) fn encode(vocabulary: &Vocabulary, prefix: &str, text: &str, output: &mut Vec<TokenId>) {
    let escaped: String = prefix
        .chars()
        .chain(text.chars())
        .map(|character| {
            if character == ' ' {
                SPACE_MARKER
            } else {
                character
            }
        })
        .collect();
    if escaped.is_empty() {
        return;
    }

    let mut symbols: Vec<Symbol> = escaped
        .char_indices()
        .map(|(start, character)| Symbol {
            start,
            length: character.len_utf8(),
            previous: None,
            next: None,
        })
        .collect();
    let symbol_count = symbols.len();
    for (index, symbol) in symbols.iter_mut().enumerate() {
        symbol.previous = index.checked_sub(1);
        symbol.next = (index + 1 < symbol_count).then_some(index + 1);
    }

    let mut queue = BinaryHeap::new();
    let try_add = |queue: &mut BinaryHeap<Bigram>,
                   symbols: &[Symbol],
                   left: Option<usize>,
                   right: Option<usize>| {
        let (Some(left), Some(right)) = (left, right) else {
            return;
        };
        let start = symbols[left].start;
        let length = symbols[left].length + symbols[right].length;
        if let Some(token) = vocabulary.identifier(&escaped[start..start + length]) {
            queue.push(Bigram {
                left,
                right,
                score: vocabulary.score(token),
                length,
            });
        }
    };
    for index in 1..symbol_count {
        try_add(&mut queue, &symbols, Some(index - 1), Some(index));
    }

    while let Some(bigram) = queue.pop() {
        let (left, right) = (symbols[bigram.left], symbols[bigram.right]);
        // Skip a pair of which either symbol has since been merged.
        if left.length == 0 || right.length == 0 || left.length + right.length != bigram.length {
            continue;
        }
        symbols[bigram.left].length += right.length;
        symbols[bigram.right].length = 0;
        symbols[bigram.left].next = right.next;
        if let Some(next) = right.next {
            symbols[next].previous = Some(bigram.left);
        }
        try_add(&mut queue, &symbols, left.previous, Some(bigram.left));
        try_add(&mut queue, &symbols, Some(bigram.left), right.next);
    }

    let mut current = Some(0);
    while let Some(index) = current {
        let symbol = symbols[index];
        let piece = &escaped[symbol.start..symbol.start + symbol.length];
        match vocabulary.identifier(piece) {
            Some(token) => output.push(token),
            None => {
                for byte in piece.bytes() {
                    let byte_token = vocabulary
                        .identifier(&format!("<0x{byte:02X}>"))
                        .or(vocabulary.unknown);
                    output.extend(byte_token);
                }
            }
        }
        current = symbol.next;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gguf::tests::{GgufBuilder, parse};
    use crate::tokeniser::Tokeniser;
    use crate::tokeniser::tests::{f32_array, i32_array};

    fn tokeniser() -> Tokeniser {
        // Scores favour "ab" over "bc", so "abc" becomes "ab" + "c".
        let tokens = [
            "<unk>",
            "<s>",
            "</s>",
            "<0xC3>",
            "<0xA9>",
            "\u{2581}",
            "a",
            "b",
            "c",
            "ab",
            "bc",
            "\u{2581}ab",
            "abc",
        ];
        let kinds = [2, 3, 3, 6, 6, 1, 1, 1, 1, 1, 1, 1, 1];
        let scores = [
            0.0, 0.0, 0.0, 0.0, 0.0, -1.0, -2.0, -2.0, -2.0, -3.0, -4.0, -5.0, -6.0,
        ];
        let bytes = GgufBuilder::new()
            .string("tokenizer.ggml.model", "llama")
            .string_array("tokenizer.ggml.tokens", &tokens)
            .raw("tokenizer.ggml.token_type", 9, i32_array(&kinds))
            .raw("tokenizer.ggml.scores", 9, f32_array(&scores))
            .u32("tokenizer.ggml.unknown_token_id", 0)
            .u32("tokenizer.ggml.bos_token_id", 1)
            .u32("tokenizer.ggml.eos_token_id", 2)
            .build();
        Tokeniser::from_gguf(&parse(&bytes).unwrap()).unwrap()
    }

    #[test]
    fn merges_by_score() {
        let tokeniser = tokeniser();
        // "\u{2581}abc": "ab" (-3) merges first and consumes the "b" of "bc";
        // "\u{2581}ab" (-5) then outranks "abc" (-6), leaving "c" alone.
        assert_eq!(tokeniser.encode("abc", true, false), vec![1, 11, 8]);
        assert_eq!(tokeniser.encode("bc", false, false), vec![5, 10]);
        assert_eq!(tokeniser.decode(&[1, 11, 8]), "abc");
        // Only the space added by encoding is removed.
        assert_eq!(tokeniser.encode("  ab", false, false), vec![5, 5, 11]);
        assert_eq!(tokeniser.decode(&[5, 5, 11]), "  ab");
    }

    #[test]
    fn falls_back_to_bytes() {
        let tokeniser = tokeniser();
        // U+00E9 is encoded as C3 A9, both of which are byte tokens; "d" has
        // no byte token and becomes the unknown token.
        assert_eq!(tokeniser.encode("\u{e9}d", false, false), vec![5, 3, 4, 0]);
        assert_eq!(tokeniser.decode(&[5, 3, 4]), "\u{e9}");
        assert_eq!(byte_token_value("<0x0A>"), Some(b'\n'));
        assert_eq!(byte_token_value("<0x0>"), None);
    }
}
