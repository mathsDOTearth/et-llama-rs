//! Proposals copied from repeated text.
//!
//! Source code under revision, quotations and calls of tools repeat long
//! passages of the prompt or of the answer itself. Where the latest tokens of a
//! sequence have occurred in it before, the tokens that followed them then are
//! proposed to follow them again. A copy requires no evaluation of a model, and
//! the evaluation of the tokens proposed shows which of them are right, as for
//! the proposals of a prediction layer ([`crate::generation`]).

use std::collections::HashMap;

use crate::tokeniser::TokenId;

/// Number of latest tokens that must have occurred before. Shorter sequences
/// recur by chance in new text, where few of the tokens copied are right.
pub const MATCH_LENGTH: usize = 12;

/// Number of tokens of the first copy, and of that after one that was wrong.
pub const FIRST_COPY_LENGTH: usize = 3;

/// The tokens of a sequence, indexed by every [`MATCH_LENGTH`] consecutive ones.
#[derive(Clone, Debug)]
pub struct RepeatedText {
    tokens: Vec<TokenId>,
    /// The index of the token after the latest occurrence of each sequence of
    /// tokens.
    following: HashMap<[TokenId; MATCH_LENGTH], usize>,
    /// The index of the token after the previous occurrence of the latest
    /// tokens, if they have occurred before.
    source: Option<usize>,
    /// Greatest number of tokens of a copy.
    limit: usize,
    /// Number of tokens of the next copy.
    copy_length: usize,
}

impl RepeatedText {
    /// An empty sequence, of which at most `limit` tokens are copied at once.
    pub fn new(limit: usize) -> Self {
        Self {
            tokens: Vec::new(),
            following: HashMap::new(),
            source: None,
            limit,
            copy_length: FIRST_COPY_LENGTH.min(limit),
        }
    }

    /// Appends `token` to the sequence.
    pub fn push(&mut self, token: TokenId) {
        self.tokens.push(token);
        // The sequence of tokens is entered only after the earlier occurrence
        // has been read, so that it is never its own source.
        self.source = self
            .tokens
            .last_chunk::<MATCH_LENGTH>()
            .and_then(|latest| self.following.insert(*latest, self.tokens.len()));
    }

    /// At most `count` tokens that followed the latest ones before. A copy that
    /// reaches the end of the sequence continues with the tokens copied.
    pub fn copy(&self, count: usize) -> Vec<TokenId> {
        let Some(source) = self.source else {
            return Vec::new();
        };
        // The source precedes the latest token, so that it is never empty.
        self.tokens[source..]
            .iter()
            .cycle()
            .take(count.min(self.copy_length))
            .copied()
            .collect()
    }

    /// Records whether every token of the last copy was right: if so the next
    /// copy has about twice as many, up to the limit, and otherwise
    /// [`FIRST_COPY_LENGTH`].
    pub fn record_copy(&mut self, is_right: bool) {
        let length = if is_right {
            2 * self.copy_length + 1
        } else {
            FIRST_COPY_LENGTH
        };
        self.copy_length = length.min(self.limit);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn repeated_text(limit: usize, tokens: impl IntoIterator<Item = TokenId>) -> RepeatedText {
        let mut text = RepeatedText::new(limit);
        for token in tokens {
            text.push(token);
        }
        text
    }

    #[test]
    fn copies_what_followed_the_latest_occurrence() {
        let passage = || 100..100 + MATCH_LENGTH as TokenId;
        let first = passage().chain([1, 2, 3, 4]);
        let second = passage().chain([5, 6, 7, 8]);
        let text = repeated_text(8, first.clone().chain(passage()));
        assert_eq!(text.copy(8), [1, 2, 3]);
        assert_eq!(text.copy(2), [1, 2]);
        let text = repeated_text(8, first.chain(second).chain(passage()));
        assert_eq!(text.copy(8), [5, 6, 7]);
    }

    #[test]
    fn shorter_repetitions_are_not_copied() {
        let passage = || 101..100 + MATCH_LENGTH as TokenId;
        let text = repeated_text(8, passage().chain([1, 2, 3]).chain(passage()));
        assert!(text.copy(8).is_empty());
        assert!(RepeatedText::new(8).copy(8).is_empty());
    }

    #[test]
    fn a_copy_continues_a_period_beyond_the_end() {
        let mut text = repeated_text(15, [1, 2].into_iter().cycle().take(MATCH_LENGTH + 2));
        text.record_copy(true);
        assert_eq!(text.copy(15), [1, 2, 1, 2, 1, 2, 1]);
    }

    #[test]
    fn copies_grow_while_they_are_right() {
        let mut text = repeated_text(10, [0; MATCH_LENGTH + 1]);
        let mut lengths = vec![text.copy(64).len()];
        for is_right in [true, true, true, false, true] {
            text.record_copy(is_right);
            lengths.push(text.copy(64).len());
        }
        assert_eq!(lengths, [3, 7, 10, 10, 3, 7]);
        // A limit below the first length holds from the beginning.
        let mut text = repeated_text(2, [0; MATCH_LENGTH + 1]);
        assert_eq!(text.copy(64).len(), 2);
        text.record_copy(false);
        assert_eq!(text.copy(64).len(), 2);
    }
}
