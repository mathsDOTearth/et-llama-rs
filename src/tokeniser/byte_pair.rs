//! Byte-level byte-pair encoding (`tokenizer.ggml.model = gpt2`).
//!
//! The text is split into words by the regular expression of the
//! pre-tokeniser. Each byte of a word is mapped to a printable character by
//! the GPT-2 byte-to-character table, so that every byte sequence has a
//! textual form in the vocabulary. Within each word the adjacent pair of
//! lowest merge rank is merged repeatedly (ties going to the leftmost pair)
//! until no pair has a rank. This is the algorithm of llama.cpp's
//! `llm_tokenizer_bpe`.

use std::cmp::Ordering;
use std::collections::{BinaryHeap, HashMap};
use std::sync::OnceLock;

use fancy_regex::Regex;

use super::{TokenId, TokeniserError, Vocabulary};

/// Word-splitting expression of the Qwen2 tokeniser (`qwen2`).
const QWEN2_PATTERN: &str = r"(?:'[sS]|'[tT]|'[rR][eE]|'[vV][eE]|'[mM]|'[lL][lL]|'[dD])|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+";

/// Word-splitting expression of the Qwen3.5 tokeniser (`qwen35`), which
/// differs from that of Qwen2 in admitting combining marks to words.
const QWEN35_PATTERN: &str = r"(?:'[sS]|'[tT]|'[rR][eE]|'[vV][eE]|'[mM]|'[lL][lL]|'[dD])|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+|\p{N}| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+";

/// Word-splitting expression of the Llama 3 tokeniser (`llama-bpe`), which
/// differs from that of Qwen2 in grouping up to three digits.
const LLAMA3_PATTERN: &str = r"(?:'[sS]|'[tT]|'[rR][eE]|'[vV][eE]|'[mM]|'[lL][lL]|'[dD])|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+";

/// Word-splitting expression of the GPT-2 tokeniser (`gpt2`).
const GPT2_PATTERN: &str =
    r"'s|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)";

/// The GPT-2 table from bytes to characters, and its inverse.
struct ByteTable {
    characters: [char; 256],
    bytes: HashMap<char, u8>,
}

/// Returns the GPT-2 byte-to-character table.
///
/// Printable bytes (`!` to `~`, `\u{a1}` to `\u{ac}` and `\u{ae}` to
/// `\u{ff}`) map to the character of the same code; the remaining bytes map,
/// in increasing order, to U+0100 onwards.
fn byte_table() -> &'static ByteTable {
    static TABLE: OnceLock<ByteTable> = OnceLock::new();
    TABLE.get_or_init(|| {
        let mut characters = ['\0'; 256];
        let mut next_substitute = 0x100_u32;
        for byte in 0..=255_u8 {
            let printable = matches!(byte, b'!'..=b'~' | 0xa1..=0xac | 0xae..=0xff);
            characters[byte as usize] = if printable {
                char::from(byte)
            } else {
                let substitute = char::from_u32(next_substitute).expect("valid code point");
                next_substitute += 1;
                substitute
            };
        }
        let bytes = characters
            .iter()
            .enumerate()
            .map(|(byte, &character)| (character, byte as u8))
            .collect();
        ByteTable { characters, bytes }
    })
}

/// Maps the bytes of `word` to their GPT-2 characters.
fn encode_bytes(word: &str) -> String {
    let table = byte_table();
    word.bytes()
        .map(|byte| table.characters[byte as usize])
        .collect()
}

/// Maps the characters of a token text back to bytes. Characters outside the
/// table contribute their UTF-8 encoding.
pub fn decode_text(text: &str) -> Vec<u8> {
    let table = byte_table();
    let mut bytes = Vec::with_capacity(text.len());
    for character in text.chars() {
        match table.bytes.get(&character) {
            Some(&byte) => bytes.push(byte),
            None => {
                let mut buffer = [0; 4];
                bytes.extend_from_slice(character.encode_utf8(&mut buffer).as_bytes());
            }
        }
    }
    bytes
}

/// A run of text in the symbol list of a word, linked to its neighbours.
#[derive(Clone, Copy, Debug)]
struct Symbol {
    start: usize,
    length: usize,
    previous: Option<usize>,
    next: Option<usize>,
}

/// A candidate merge of symbol `left` (`left_length` bytes) with its right
/// neighbour `right` (`right_length` bytes).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Bigram {
    rank: u32,
    left: usize,
    right: usize,
    left_length: usize,
    right_length: usize,
}

impl PartialOrd for Bigram {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl Ord for Bigram {
    /// Lower rank first; among equal ranks, the leftmost pair first. The
    /// order is reversed because `BinaryHeap` pops its greatest element.
    fn cmp(&self, other: &Self) -> Ordering {
        other
            .rank
            .cmp(&self.rank)
            .then_with(|| other.left.cmp(&self.left))
            .then_with(|| other.left_length.cmp(&self.left_length))
            .then_with(|| other.right_length.cmp(&self.right_length))
    }
}

/// The merge table and word splitter of a byte-level BPE tokeniser.
#[derive(Clone, Debug)]
pub struct BytePairEncoder {
    /// Rank of each merge, keyed by its two parts joined by a space.
    ranks: HashMap<String, u32>,
    splitter: Regex,
    /// Whether a word that is itself a token is emitted without merging
    /// (Llama 3).
    ignore_merges: bool,
}

impl BytePairEncoder {
    /// Constructs the encoder from the merges (`"left right"`, in rank
    /// order) and the name of the pre-tokeniser (`tokenizer.ggml.pre`).
    ///
    /// The name `default`, which llama.cpp also assumes when the key is
    /// absent, is refused: it denotes word-splitting expressions that are not
    /// implemented here and that degrade the output of most models.
    pub fn new(merges: &[&str], pre_tokeniser: &str) -> Result<Self, TokeniserError> {
        let (pattern, ignore_merges) = match pre_tokeniser {
            "qwen2" => (QWEN2_PATTERN, false),
            "qwen35" => (QWEN35_PATTERN, false),
            "qwen4" => (QWEN35_PATTERN, true),
            "llama-bpe" | "llama3" => (LLAMA3_PATTERN, true),
            "gpt2" => (GPT2_PATTERN, false),
            other => {
                return Err(TokeniserError::Unsupported(format!(
                    "pre-tokeniser {other:?} (supported: qwen2, qwen35, qwen4, llama-bpe, gpt2)"
                )));
            }
        };
        let splitter = Regex::new(pattern)
            .map_err(|error| TokeniserError::Malformed(format!("word pattern: {error}")))?;
        let mut ranks = HashMap::with_capacity(merges.len());
        for (rank, merge) in merges.iter().enumerate() {
            // The parts are separated by the first space after the first
            // character, so that a merge may begin with a space.
            let separator = merge
                .char_indices()
                .skip(1)
                .find(|&(_, character)| character == ' ')
                .map(|(index, _)| index);
            if separator.is_none() {
                return Err(TokeniserError::Malformed(format!(
                    "merge {rank} ({merge:?}) has no separator"
                )));
            }
            ranks.entry((*merge).to_owned()).or_insert(rank as u32);
        }
        Ok(Self {
            ranks,
            splitter,
            ignore_merges,
        })
    }

    /// Splits `text` into words. Text that no alternative of the expression
    /// matches is kept as words of its own, so no input is lost.
    fn split_words<'a>(&self, text: &'a str) -> Vec<&'a str> {
        let mut words = Vec::new();
        let mut position = 0;
        for found in self.splitter.find_iter(text) {
            let Ok(found) = found else {
                // The backtracking limit was exceeded; the remainder is kept
                // as one word.
                break;
            };
            if found.start() > position {
                words.push(&text[position..found.start()]);
            }
            if found.end() > found.start() {
                words.push(found.as_str());
            }
            position = found.end();
        }
        if position < text.len() {
            words.push(&text[position..]);
        }
        words
    }

    fn rank(&self, word: &str, left: Symbol, right: Symbol) -> Option<u32> {
        let mut key = String::with_capacity(left.length + right.length + 1);
        key.push_str(&word[left.start..left.start + left.length]);
        key.push(' ');
        key.push_str(&word[right.start..right.start + right.length]);
        self.ranks.get(&key).copied()
    }

    /// Encodes `text`, appending the tokens to `output`.
    pub(super) fn encode(&self, vocabulary: &Vocabulary, text: &str, output: &mut Vec<TokenId>) {
        for word in self.split_words(text) {
            let word = encode_bytes(word);
            if self.ignore_merges
                && let Some(token) = vocabulary.identifier(&word)
            {
                output.push(token);
                continue;
            }
            self.encode_word(vocabulary, &word, output);
        }
    }

    fn encode_word(&self, vocabulary: &Vocabulary, word: &str, output: &mut Vec<TokenId>) {
        let mut symbols: Vec<Symbol> = word
            .char_indices()
            .map(|(start, character)| Symbol {
                start,
                length: character.len_utf8(),
                previous: None,
                next: None,
            })
            .collect();
        if symbols.is_empty() {
            return;
        }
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
            if let Some(rank) = self.rank(word, symbols[left], symbols[right]) {
                queue.push(Bigram {
                    rank,
                    left,
                    right,
                    left_length: symbols[left].length,
                    right_length: symbols[right].length,
                });
            }
        };
        for index in 1..symbol_count {
            try_add(&mut queue, &symbols, Some(index - 1), Some(index));
        }

        while let Some(bigram) = queue.pop() {
            let (left, right) = (symbols[bigram.left], symbols[bigram.right]);
            // Skip a pair of which either symbol has changed since it was
            // queued: the texts would no longer be those the rank was for.
            if left.length != bigram.left_length
                || right.length != bigram.right_length
                || left.next != Some(bigram.right)
            {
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
            let piece = &word[symbol.start..symbol.start + symbol.length];
            match vocabulary.identifier(piece) {
                Some(token) => output.push(token),
                None => {
                    // A symbol outside the vocabulary is emitted character by
                    // character, omitting characters that are not tokens.
                    for character in piece.chars() {
                        let mut buffer = [0; 4];
                        output.extend(vocabulary.identifier(character.encode_utf8(&mut buffer)));
                    }
                }
            }
            current = symbol.next;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gguf::tests::{GgufBuilder, parse};
    use crate::tokeniser::Tokeniser;

    #[test]
    fn maps_bytes_to_characters_and_back() {
        let table = byte_table();
        assert_eq!(table.characters[b'a' as usize], 'a');
        assert_eq!(table.characters[b' ' as usize], '\u{120}');
        assert_eq!(table.characters[b'\n' as usize], '\u{10a}');
        assert_eq!(table.characters[0xad], '\u{143}');
        assert_eq!(encode_bytes(" h\u{e9}"), "\u{120}h\u{c3}\u{a9}");
        assert_eq!(decode_text("\u{120}h\u{c3}\u{a9}"), " h\u{e9}".as_bytes());
        let all_bytes: Vec<u8> = (0..=255).collect();
        let all_characters: String = all_bytes
            .iter()
            .map(|&byte| table.characters[byte as usize])
            .collect();
        assert_eq!(decode_text(&all_characters), all_bytes);
    }

    #[test]
    fn splits_words_like_qwen2() {
        let encoder = BytePairEncoder::new(&[], "qwen2").unwrap();
        assert_eq!(
            encoder.split_words("Hello, world! It's 2024.\n\n  ok"),
            vec![
                "Hello", ",", " world", "!", " It", "'s", " ", "2", "0", "2", "4", ".\n\n", " ",
                " ok"
            ]
        );
        let llama = BytePairEncoder::new(&[], "llama-bpe").unwrap();
        assert_eq!(llama.split_words("12345"), vec!["123", "45"]);
    }

    #[test]
    fn qwen35_words_include_combining_marks() {
        // "e" with a combining acute accent, within a word.
        let text = "re\u{301}sume\u{301} ok";
        let qwen35 = BytePairEncoder::new(&[], "qwen35").unwrap();
        assert_eq!(
            qwen35.split_words(text),
            vec!["re\u{301}sume\u{301}", " ok"]
        );
        let qwen2 = BytePairEncoder::new(&[], "qwen2").unwrap();
        assert!(qwen2.split_words(text).len() > 2);
    }

    fn tokeniser(pre_tokeniser: &str) -> Tokeniser {
        let tokens = [
            "h",
            "e",
            "l",
            "o",
            "\u{120}",
            "he",
            "ll",
            "hell",
            "hello",
            "\u{120}hello",
            "<|end|>",
            "!",
        ];
        let merges = ["h e", "l l", "he ll", "hell o", "\u{120} hello"];
        let mut token_types = 5_u32.to_le_bytes().to_vec();
        token_types.extend_from_slice(&(tokens.len() as u64).to_le_bytes());
        for index in 0..tokens.len() {
            let kind: i32 = if index == 10 { 3 } else { 1 };
            token_types.extend_from_slice(&kind.to_le_bytes());
        }
        let bytes = GgufBuilder::new()
            .string("tokenizer.ggml.model", "gpt2")
            .string("tokenizer.ggml.pre", pre_tokeniser)
            .string_array("tokenizer.ggml.tokens", &tokens)
            .string_array("tokenizer.ggml.merges", &merges)
            .raw("tokenizer.ggml.token_type", 9, token_types)
            .u32("tokenizer.ggml.eos_token_id", 10)
            .build();
        Tokeniser::from_gguf(&parse(&bytes).unwrap()).unwrap()
    }

    #[test]
    fn merges_by_rank() {
        let tokeniser = tokeniser("qwen2");
        assert_eq!(
            tokeniser.encode("hello hello!", true, false),
            vec![8, 9, 11]
        );
        // "hel" stops at "he" + "l": "hell" requires a second "l".
        assert_eq!(tokeniser.encode("hel", true, false), vec![5, 2]);
        assert_eq!(tokeniser.encode("hello<|end|>", true, true), vec![8, 10]);
        assert_eq!(tokeniser.decode(&[8, 9, 11, 10]), "hello hello!");
        assert!(tokeniser.vocabulary().is_end_of_generation(10));
    }

    #[test]
    fn rejects_unknown_pre_tokeniser() {
        assert!(matches!(
            BytePairEncoder::new(&[], "unheard-of"),
            Err(TokeniserError::Unsupported(_))
        ));
        assert!(matches!(
            BytePairEncoder::new(&[], "default"),
            Err(TokeniserError::Unsupported(_))
        ));
        assert!(matches!(
            BytePairEncoder::new(&["nospace"], "qwen2"),
            Err(TokeniserError::Malformed(_))
        ));
    }
}
