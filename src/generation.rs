//! Generation of text from a sequence evaluated on the device or on the host.
//!
//! [`generate`] continues a prompt; [`PromptCache`] does so without evaluating
//! again what successive prompts have in common, and [`PromptCaches`] for several
//! conversations in alternation; [`Conversation`] holds the messages of a chat
//! and answers them one after another. Each reports its progress and the text
//! through a callback as it becomes available, by which the caller can also end
//! the generation.

use std::error::Error;
use std::fmt;
use std::ops::ControlFlow;
use std::time::{Duration, Instant};

use et_soc1::transport::Transport;

use crate::chat::{
    AnswerSplitter, ChatTemplate, ChatTemplateError, Message, Reasoning, Role, is_answer_tag,
};
use crate::device::DeviceModel;
use crate::reference::ReferenceSession;
use crate::repetition::RepeatedText;
use crate::sampler::Sampler;
use crate::tokeniser::{TokenId, Tokeniser, Utf8Stream};
use crate::tools::Tools;

/// A failure of a sequence, of a template or of a conversation.
pub type GenerationError = Box<dyn Error>;

/// A sequence evaluated one token, or one batch of tokens, at a time.
pub trait Sequence {
    /// Evaluates `token` at the next position.
    fn evaluate(&mut self, token: TokenId) -> Result<(), GenerationError>;

    /// Evaluates `token` at the next position and returns the logits that
    /// predict the following token.
    fn evaluate_with_logits(&mut self, token: TokenId) -> Result<&[f32], GenerationError>;

    /// The number of tokens of a prompt that are best evaluated together.
    fn batch_length(&self) -> usize {
        1
    }

    /// Evaluates `tokens` at the next positions.
    fn evaluate_batch(&mut self, tokens: &[TokenId]) -> Result<(), GenerationError> {
        tokens.iter().try_for_each(|&token| self.evaluate(token))
    }

    /// Evaluates `tokens` at the next positions and returns the logits that
    /// predict the token after the last. Panics if there are none.
    fn evaluate_batch_with_logits(
        &mut self,
        tokens: &[TokenId],
    ) -> Result<&[f32], GenerationError> {
        let (&last, earlier) = tokens.split_last().expect("logits follow a token");
        self.evaluate_batch(earlier)?;
        self.evaluate_with_logits(last)
    }

    /// The number of tokens that [`draft`](Self::draft) proposes at most; zero
    /// if it proposes none.
    fn draft_length(&self) -> usize {
        0
    }

    /// The number of tokens copied from repeated text ([`crate::repetition`])
    /// that a trial may contain; zero if none are to be proposed.
    fn copy_length(&self) -> usize {
        0
    }

    /// Proposes at most `count` tokens to follow `next`, which is to be
    /// evaluated at the next position. The sequence remains as it was.
    fn draft(&mut self, next: TokenId, count: usize) -> Result<Vec<TokenId>, GenerationError> {
        let _ = (next, count);
        Ok(Vec::new())
    }

    /// Evaluates `tokens`, at most one more than the greater of
    /// [`draft_length`](Self::draft_length) and
    /// [`copy_length`](Self::copy_length), at the next positions. The logits
    /// after each of them are those of [`trial_logits`](Self::trial_logits),
    /// until [`end_trial`](Self::end_trial), which must precede any other
    /// evaluation.
    fn evaluate_trial(&mut self, tokens: &[TokenId]) -> Result<(), GenerationError> {
        let _ = tokens;
        Err("the sequence evaluates no trials".into())
    }

    /// The logits after the token of index `index` of the trial. Panics if
    /// there is none.
    fn trial_logits(&self, index: usize) -> &[f32] {
        panic!("no trial has a token {index}")
    }

    /// Ends the trial, of whose tokens the last `withdrawn`, fewer than all,
    /// are withdrawn: the sequence is as if they had not been evaluated.
    fn end_trial(&mut self, withdrawn: usize) -> Result<(), GenerationError> {
        let _ = withdrawn;
        Ok(())
    }

    /// Number of positions evaluated since the sequence began.
    fn position(&self) -> usize;

    /// Largest number of positions.
    fn capacity(&self) -> usize;

    /// Begins a new sequence at position zero, and discards a saved state.
    fn reset(&mut self);

    /// Saves the state at the present position, in place of any saved before.
    fn save(&mut self) -> Result<(), GenerationError>;

    /// The position of the saved state, if any.
    fn saved_position(&self) -> Option<usize>;

    /// Returns to the saved state, which remains saved. Panics if there is
    /// none.
    fn restore(&mut self) -> Result<(), GenerationError>;

    /// Passes to the sequence `index`, from zero, the first being the one
    /// selected at the beginning. The present one is retained with its saved
    /// state; one that has not been selected before is at position zero. If it
    /// fails, `index` is selected, and both sequences are at position zero.
    fn select_sequence(&mut self, index: usize) -> Result<(), GenerationError>;

    /// Makes the sequence `index`, which must not be the present one, a copy of
    /// the present one without its saved state. If it fails, `index` is at
    /// position zero.
    fn copy_sequence_to(&mut self, index: usize) -> Result<(), GenerationError>;

    /// Makes the present sequence a copy of the sequence `index`, which must be
    /// another, without its saved state. If it fails, the present one is at
    /// position zero.
    fn copy_sequence_from(&mut self, index: usize) -> Result<(), GenerationError>;

    /// Discards the tokens and the saved state of the sequence `index`, which
    /// is then at position zero.
    fn discard_sequence(&mut self, index: usize);
}

impl Sequence for ReferenceSession<'_> {
    fn evaluate(&mut self, token: TokenId) -> Result<(), GenerationError> {
        Ok(ReferenceSession::evaluate(self, token)?)
    }

    fn evaluate_with_logits(&mut self, token: TokenId) -> Result<&[f32], GenerationError> {
        Ok(ReferenceSession::evaluate_with_logits(self, token)?)
    }

    fn position(&self) -> usize {
        ReferenceSession::position(self)
    }

    fn capacity(&self) -> usize {
        ReferenceSession::capacity(self)
    }

    fn reset(&mut self) {
        ReferenceSession::reset(self);
    }

    fn save(&mut self) -> Result<(), GenerationError> {
        ReferenceSession::save(self);
        Ok(())
    }

    fn saved_position(&self) -> Option<usize> {
        ReferenceSession::saved_position(self)
    }

    fn restore(&mut self) -> Result<(), GenerationError> {
        ReferenceSession::restore(self);
        Ok(())
    }

    fn select_sequence(&mut self, index: usize) -> Result<(), GenerationError> {
        ReferenceSession::select_sequence(self, index);
        Ok(())
    }

    fn copy_sequence_to(&mut self, index: usize) -> Result<(), GenerationError> {
        ReferenceSession::copy_sequence_to(self, index);
        Ok(())
    }

    fn copy_sequence_from(&mut self, index: usize) -> Result<(), GenerationError> {
        ReferenceSession::copy_sequence_from(self, index);
        Ok(())
    }

    fn discard_sequence(&mut self, index: usize) {
        ReferenceSession::discard_sequence(self, index);
    }
}

impl<Tr: Transport> Sequence for DeviceModel<'_, Tr> {
    fn evaluate(&mut self, token: TokenId) -> Result<(), GenerationError> {
        Ok(DeviceModel::evaluate(self, token)?)
    }

    fn evaluate_with_logits(&mut self, token: TokenId) -> Result<&[f32], GenerationError> {
        Ok(DeviceModel::evaluate_with_logits(self, token)?)
    }

    fn batch_length(&self) -> usize {
        DeviceModel::batch_length(self)
    }

    fn evaluate_batch(&mut self, tokens: &[TokenId]) -> Result<(), GenerationError> {
        Ok(DeviceModel::evaluate_batch(self, tokens)?)
    }

    fn evaluate_batch_with_logits(
        &mut self,
        tokens: &[TokenId],
    ) -> Result<&[f32], GenerationError> {
        Ok(DeviceModel::evaluate_batch_with_logits(self, tokens)?)
    }

    fn draft_length(&self) -> usize {
        DeviceModel::draft_length(self)
    }

    fn copy_length(&self) -> usize {
        DeviceModel::copy_length(self)
    }

    fn draft(&mut self, next: TokenId, count: usize) -> Result<Vec<TokenId>, GenerationError> {
        Ok(DeviceModel::draft(self, next, count)?)
    }

    fn evaluate_trial(&mut self, tokens: &[TokenId]) -> Result<(), GenerationError> {
        DeviceModel::evaluate_trial(self, tokens)?;
        Ok(())
    }

    fn trial_logits(&self, index: usize) -> &[f32] {
        DeviceModel::trial_logits(self, index)
    }

    fn end_trial(&mut self, withdrawn: usize) -> Result<(), GenerationError> {
        DeviceModel::withdraw(self, withdrawn);
        Ok(())
    }

    fn position(&self) -> usize {
        DeviceModel::position(self)
    }

    fn capacity(&self) -> usize {
        DeviceModel::capacity(self)
    }

    fn reset(&mut self) {
        DeviceModel::reset(self);
    }

    fn save(&mut self) -> Result<(), GenerationError> {
        Ok(DeviceModel::save(self)?)
    }

    fn saved_position(&self) -> Option<usize> {
        DeviceModel::saved_position(self)
    }

    fn restore(&mut self) -> Result<(), GenerationError> {
        Ok(DeviceModel::restore(self)?)
    }

    fn select_sequence(&mut self, index: usize) -> Result<(), GenerationError> {
        Ok(DeviceModel::select_sequence(self, index)?)
    }

    fn copy_sequence_to(&mut self, index: usize) -> Result<(), GenerationError> {
        Ok(DeviceModel::copy_sequence_to(self, index)?)
    }

    fn copy_sequence_from(&mut self, index: usize) -> Result<(), GenerationError> {
        Ok(DeviceModel::copy_sequence_from(self, index)?)
    }

    fn discard_sequence(&mut self, index: usize) {
        DeviceModel::discard_sequence(self, index);
    }
}

/// What a generation reports while it runs.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Progress<'a> {
    /// `evaluated` of the `total` prompt tokens have been evaluated, in the
    /// time `elapsed`. Reported after each batch but the last.
    Prompt {
        evaluated: usize,
        total: usize,
        elapsed: Duration,
    },
    /// The prompt has been evaluated; text follows.
    PromptEvaluated,
    /// Text generated since the last report, never empty.
    Text(&'a str),
}

/// Why a generation ended.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum StopReason {
    /// The number of tokens requested was generated.
    TokenLimit,
    /// The model chose an end-of-generation token.
    EndOfGeneration,
    /// The sequence is at its capacity.
    ContextFull,
    /// The callback ended the generation.
    Interrupted,
}

impl fmt::Display for StopReason {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(match self {
            Self::TokenLimit => "token limit",
            Self::EndOfGeneration => "end of generation token",
            Self::ContextFull => "context full",
            Self::Interrupted => "interruption",
        })
    }
}

/// The callback of a generation, which ends it by returning
/// [`ControlFlow::Break`].
pub type Report<'a> = dyn FnMut(Progress<'_>) -> ControlFlow<()> + 'a;

/// A number of tokens proposed to be evaluated together with the one before
/// them.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ProposalCount {
    /// Number of tokens proposed.
    pub proposed: usize,
    /// How many of them were chosen.
    pub accepted: usize,
}

/// The outcome of a generation.
#[derive(Clone, Debug)]
pub struct Generation {
    /// Number of prompt tokens evaluated, less than the prompt if it was
    /// interrupted.
    pub prompt_tokens: usize,
    /// Number of prompt tokens that preceded these and had been evaluated for
    /// an earlier prompt.
    pub cached_tokens: usize,
    /// Time taken to pass to the sequence that holds these, before the prompt
    /// ([`PromptCaches`]).
    pub selection_time: Duration,
    /// Time taken by the prompt, and the choice of the first token.
    pub prompt_time: Duration,
    /// The tokens generated, without the end-of-generation token.
    pub tokens: Vec<TokenId>,
    /// How many of [`tokens`](Self::tokens), from the first, were evaluated.
    /// The last one is not when nothing was to follow it.
    pub evaluated: usize,
    /// The tokens proposed by the sequence ([`Sequence::draft`]).
    pub drafted: ProposalCount,
    /// The tokens proposed as copies of repeated text
    /// ([`crate::repetition`]).
    pub copied: ProposalCount,
    /// Time taken after the prompt.
    pub generation_time: Duration,
    /// Why the generation ended.
    pub stop_reason: StopReason,
}

/// The evaluation of the tokens of a generation, each together with those
/// proposed to follow it: a copy of what followed the latest tokens before, if
/// they have occurred, and otherwise the proposals of the sequence.
///
/// The logits after a token depend on the tokens up to it alone, so that those
/// computed in a trial hold for as long as the tokens chosen are the tokens
/// proposed. Every token is thus chosen from the logits that would have been
/// computed without proposals, which alter only the time taken.
struct Speculation {
    /// The tokens of the trial, empty if there is none.
    trial: Vec<TokenId>,
    /// How many of them, from the first, have been chosen.
    chosen: usize,
    /// Whether the proposals of the trial are copied from repeated text.
    is_copy: bool,
    /// The sequence, if tokens may be copied from it.
    repeated_text: Option<RepeatedText>,
    drafted: ProposalCount,
    copied: ProposalCount,
}

impl Speculation {
    /// For the generation that follows `tokens` in `sequence`.
    fn new(sequence: &dyn Sequence, tokens: impl Iterator<Item = TokenId>) -> Self {
        let repeated_text = (sequence.copy_length() > 0).then(|| {
            let mut text = RepeatedText::new(sequence.copy_length());
            tokens.for_each(|token| text.push(token));
            text
        });
        Self {
            trial: Vec::new(),
            chosen: 0,
            is_copy: false,
            repeated_text,
            drafted: ProposalCount::default(),
            copied: ProposalCount::default(),
        }
    }

    /// Tokens that the sequence has evaluated and that have not been chosen.
    fn unchosen(&self) -> usize {
        self.trial.len() - self.chosen
    }

    /// The logits after `token`, chosen for the next position, after which at
    /// most `remaining` tokens are to be chosen.
    fn evaluate<'a>(
        &mut self,
        sequence: &'a mut dyn Sequence,
        token: TokenId,
        remaining: usize,
    ) -> Result<&'a [f32], GenerationError> {
        if sequence.draft_length() == 0 && self.repeated_text.is_none() {
            return sequence.evaluate_with_logits(token);
        }
        if let Some(text) = &mut self.repeated_text {
            text.push(token);
        }
        if self.trial.get(self.chosen) == Some(&token) {
            self.proposals().accepted += 1;
        } else {
            self.end(sequence)?;
            // The last token chosen need not be evaluated.
            let room = remaining
                .saturating_sub(1)
                .min(sequence.capacity() - sequence.position() - 1);
            let mut trial = vec![token];
            if let Some(text) = &self.repeated_text {
                trial.extend(text.copy(room));
            }
            self.is_copy = trial.len() > 1;
            let draft_length = sequence.draft_length().min(room);
            if !self.is_copy && draft_length > 0 {
                trial.extend(sequence.draft(token, draft_length)?);
            }
            sequence.evaluate_trial(&trial)?;
            self.proposals().proposed += trial.len() - 1;
            self.trial = trial;
        }
        self.chosen += 1;
        Ok(sequence.trial_logits(self.chosen - 1))
    }

    /// The count to which the proposals of the trial belong.
    fn proposals(&mut self) -> &mut ProposalCount {
        if self.is_copy {
            &mut self.copied
        } else {
            &mut self.drafted
        }
    }

    /// Withdraws the tokens that have not been chosen.
    fn end(&mut self, sequence: &mut dyn Sequence) -> Result<(), GenerationError> {
        if !self.trial.is_empty() {
            sequence.end_trial(self.unchosen())?;
            if self.is_copy
                && let Some(text) = &mut self.repeated_text
            {
                text.record_copy(self.chosen == self.trial.len());
            }
            self.trial.clear();
            self.chosen = 0;
        }
        Ok(())
    }
}

/// Evaluates `prompt_tokens` at the next positions of `sequence` and
/// generates at most `token_limit` tokens, each chosen by `sampler`. Tokens
/// that the sequence proposes ([`Sequence::draft`]), or copied from repeated text
/// ([`Sequence::copy_length`]), are evaluated together with the token before
/// them, which does not alter the choices.
///
/// `begins_text` states that the generated text has nothing before it, so
/// that the space which some tokenisers place before the first word is
/// removed. Control tokens are not part of the text, but for the tags that
/// enclose the reasoning of a model.
///
/// # Errors
///
/// An empty prompt, or a failure of the sequence.
pub fn generate(
    sequence: &mut dyn Sequence,
    tokeniser: &Tokeniser,
    prompt_tokens: &[TokenId],
    token_limit: usize,
    begins_text: bool,
    sampler: &mut Sampler,
    report: &mut Report<'_>,
) -> Result<Generation, GenerationError> {
    generate_with_copies(
        sequence,
        tokeniser,
        &[],
        prompt_tokens,
        &[],
        token_limit,
        begins_text,
        sampler,
        report,
    )
}

/// A copy of the state of a sequence made in the evaluation of a prompt.
#[derive(Clone, Copy, Debug)]
enum StateCopy {
    /// By [`Sequence::save`].
    Saved,
    /// To the sequence of this index.
    Sequence(usize),
}

/// [`generate`] after `earlier_tokens`, those evaluated in the sequence before,
/// which also makes each of `copies` before the token of the prompt whose index
/// precedes it.
#[allow(clippy::too_many_arguments)]
fn generate_with_copies(
    sequence: &mut dyn Sequence,
    tokeniser: &Tokeniser,
    earlier_tokens: &[TokenId],
    prompt_tokens: &[TokenId],
    copies: &[(usize, StateCopy)],
    token_limit: usize,
    begins_text: bool,
    sampler: &mut Sampler,
    report: &mut Report<'_>,
) -> Result<Generation, GenerationError> {
    let prompt_start = Instant::now();
    if prompt_tokens.is_empty() {
        return Err("the prompt contains no tokens".into());
    }
    let interrupted_after = |prompt_tokens| Generation {
        prompt_tokens,
        cached_tokens: 0,
        selection_time: Duration::ZERO,
        prompt_time: prompt_start.elapsed(),
        tokens: Vec::new(),
        evaluated: 0,
        drafted: ProposalCount::default(),
        copied: ProposalCount::default(),
        generation_time: Duration::ZERO,
        stop_reason: StopReason::Interrupted,
    };
    let batch_length = sequence.batch_length();
    let mut start = 0;
    let last_batch = loop {
        for &(_, copy) in copies.iter().filter(|(index, _)| *index == start) {
            match copy {
                StateCopy::Saved => sequence.save()?,
                StateCopy::Sequence(index) => sequence.copy_sequence_to(index)?,
            }
        }
        // A batch ends where the state is to be copied.
        let end = copies
            .iter()
            .map(|&(index, _)| index)
            .filter(|&index| index > start)
            .fold(start + batch_length, usize::min);
        if end >= prompt_tokens.len() {
            break &prompt_tokens[start..];
        }
        sequence.evaluate_batch(&prompt_tokens[start..end])?;
        start = end;
        let progress = Progress::Prompt {
            evaluated: end,
            total: prompt_tokens.len(),
            elapsed: prompt_start.elapsed(),
        };
        if report(progress).is_break() {
            return Ok(interrupted_after(end));
        }
    };
    for &token in prompt_tokens {
        sampler.accept(token);
    }
    let mut next_token = sampler.sample(sequence.evaluate_batch_with_logits(last_batch)?);
    let prompt_time = prompt_start.elapsed();
    if report(Progress::PromptEvaluated).is_break() {
        return Ok(interrupted_after(prompt_tokens.len()));
    }

    let generation_start = Instant::now();
    let mut stream = Utf8Stream::default();
    let mut tokens = Vec::new();
    let mut evaluated = 0;
    let sequence_tokens = earlier_tokens.iter().chain(prompt_tokens).copied();
    let mut speculation = Speculation::new(sequence, sequence_tokens);
    let mut strip_leading_space = begins_text && tokeniser.adds_space_prefix();
    let mut report_text = |text: String| {
        if text.is_empty() {
            ControlFlow::Continue(())
        } else {
            report(Progress::Text(&text))
        }
    };
    let stop_reason = loop {
        if token_limit == 0 {
            break StopReason::TokenLimit;
        }
        if tokeniser.vocabulary().is_end_of_generation(next_token) {
            break StopReason::EndOfGeneration;
        }
        let is_tag = is_answer_tag(tokeniser.vocabulary().text(next_token));
        let mut piece = tokeniser.token_bytes(next_token, is_tag);
        if strip_leading_space && !piece.is_empty() {
            if piece[0] == b' ' {
                piece.remove(0);
            }
            strip_leading_space = false;
        }
        tokens.push(next_token);
        if report_text(stream.push(&piece)).is_break() {
            break StopReason::Interrupted;
        }
        if tokens.len() == token_limit {
            break StopReason::TokenLimit;
        }
        if sequence.position() - speculation.unchosen() == sequence.capacity() {
            break StopReason::ContextFull;
        }
        sampler.accept_generated(next_token);
        let remaining = token_limit - tokens.len();
        next_token = sampler.sample(speculation.evaluate(sequence, next_token, remaining)?);
        evaluated += 1;
    };
    speculation.end(sequence)?;
    if stop_reason != StopReason::Interrupted {
        // The generation has ended, whatever the callback returns.
        let _ = report_text(stream.finish());
    }
    Ok(Generation {
        prompt_tokens: prompt_tokens.len(),
        cached_tokens: 0,
        selection_time: Duration::ZERO,
        prompt_time,
        tokens,
        evaluated,
        drafted: speculation.drafted,
        copied: speculation.copied,
        generation_time: generation_start.elapsed(),
        stop_reason,
    })
}

/// The tokens evaluated in a sequence, by which a prompt that begins as they
/// do continues it.
///
/// A prompt that departs from them resumes from the saved state of the
/// sequence if that is no later than the departure, and otherwise begins the
/// sequence again, since the state of a recurrent layer cannot return to an
/// earlier position.
#[derive(Clone, Debug, Default)]
pub struct PromptCache {
    evaluated: Vec<TokenId>,
    /// The position of the saved state of the sequence, if any.
    saved_position: Option<usize>,
}

impl PromptCache {
    /// Continues `prompt_tokens`, a whole prompt, as [`generate`] does.
    /// `sequence` must be the one of the earlier prompts, not used otherwise
    /// since.
    ///
    /// The state is saved before the token of index `expected_departure`,
    /// where the next prompt is expected to depart from this one, unless that
    /// position is already past.
    ///
    /// # Errors
    ///
    /// A prompt that is empty or leaves no room in the context, or a failure
    /// of the sequence.
    #[allow(clippy::too_many_arguments)]
    pub fn generate(
        &mut self,
        sequence: &mut dyn Sequence,
        tokeniser: &Tokeniser,
        prompt_tokens: &[TokenId],
        expected_departure: Option<usize>,
        token_limit: usize,
        sampler: &mut Sampler,
        report: &mut Report<'_>,
    ) -> Result<Generation, GenerationError> {
        self.generate_with_copy(
            sequence,
            tokeniser,
            prompt_tokens,
            expected_departure,
            None,
            token_limit,
            sampler,
            report,
        )
    }

    /// [`generate`](Self::generate), which also copies the state before the
    /// token of index `copy.0` to the sequence `copy.1`, unless that position is
    /// already past.
    #[allow(clippy::too_many_arguments)]
    fn generate_with_copy(
        &mut self,
        sequence: &mut dyn Sequence,
        tokeniser: &Tokeniser,
        prompt_tokens: &[TokenId],
        expected_departure: Option<usize>,
        copy: Option<(usize, usize)>,
        token_limit: usize,
        sampler: &mut Sampler,
        report: &mut Report<'_>,
    ) -> Result<Generation, GenerationError> {
        check_length(prompt_tokens, sequence.capacity())?;
        // Left empty if the evaluation fails, so that the next one begins
        // again.
        let Self {
            mut evaluated,
            saved_position,
        } = std::mem::take(self);
        let retained = retained_length(&evaluated, saved_position, prompt_tokens);
        if retained == 0 {
            sequence.reset();
        } else if retained < evaluated.len() {
            sequence.restore()?;
        }
        evaluated.truncate(retained);
        let cached_tokens = evaluated.len();
        // The penalties regard the whole prompt, and no abandoned answer.
        sampler.forget();
        for &token in &evaluated {
            sampler.accept(token);
        }
        let copies: Vec<(usize, StateCopy)> = [
            expected_departure.map(|position| (position, StateCopy::Saved)),
            copy.map(|(position, index)| (position, StateCopy::Sequence(index))),
        ]
        .into_iter()
        .flatten()
        .filter_map(|(position, copy)| Some((position.checked_sub(cached_tokens)?, copy)))
        .collect();
        let mut generation = generate_with_copies(
            sequence,
            tokeniser,
            &evaluated,
            &prompt_tokens[cached_tokens..],
            &copies,
            token_limit,
            false,
            sampler,
            report,
        )?;
        generation.cached_tokens = cached_tokens;
        evaluated.extend(&prompt_tokens[cached_tokens..][..generation.prompt_tokens]);
        evaluated.extend(&generation.tokens[..generation.evaluated]);
        self.evaluated = evaluated;
        self.saved_position = sequence.saved_position();
        Ok(generation)
    }

    /// Number of leading tokens of `prompt_tokens`, of which there must be at
    /// least one, that need not be evaluated again.
    fn retained_length(&self, prompt_tokens: &[TokenId]) -> usize {
        retained_length(&self.evaluated, self.saved_position, prompt_tokens)
    }
}

/// Number of leading tokens of `prompt` that need not be evaluated again in a
/// sequence of the tokens `evaluated` with a state saved at `saved_position`:
/// all of `evaluated` or those before the saved state, but not the last token of
/// the prompt, whose logits are needed.
fn retained_length(
    evaluated: &[TokenId],
    saved_position: Option<usize>,
    prompt: &[TokenId],
) -> usize {
    let common = common_length(evaluated, prompt).min(prompt.len() - 1);
    if common == evaluated.len() {
        common
    } else {
        saved_position
            .filter(|&position| position <= common)
            .unwrap_or(0)
    }
}

/// Refuses a prompt that is empty or leaves no room in a context of `capacity`
/// tokens.
fn check_length(prompt: &[TokenId], capacity: usize) -> Result<(), GenerationError> {
    if prompt.is_empty() {
        return Err("the prompt contains no tokens".into());
    }
    if prompt.len() >= capacity {
        return Err(format!(
            "the prompt of {} tokens leaves no room for an answer in the context of {capacity}",
            prompt.len(),
        )
        .into());
    }
    Ok(())
}

/// A [`PromptCache`] for each of several sequences, so that conversations that
/// alternate need not be evaluated again.
///
/// A prompt does not state its conversation. It continues the sequence that
/// spares it the most tokens. One that no sequence spares any, as the first of a
/// conversation, takes the place of the sequence used least recently.
///
/// The preamble of a prompt, its instructions and tools, is commonly that of
/// other conversations too. The state after each of the two preambles used most
/// recently is retained in a further sequence, and a new conversation begins
/// from a copy of it.
#[derive(Clone, Debug)]
pub struct PromptCaches {
    /// By the index of the sequence.
    caches: Vec<PromptCache>,
    /// The indices of the sequences, the one used most recently last.
    by_use: Vec<usize>,
    /// The one used most recently last.
    preambles: Vec<Preamble>,
    /// Number of tokens from which the state after a preamble is retained.
    shortest_preamble: usize,
}

/// Number of preambles after which [`PromptCaches`] retains the state. Clients
/// may send requests of their own between those of the user, such as for the
/// title of a conversation, with other instructions.
const PREAMBLE_COUNT: usize = 2;

/// Number of tokens from which the state after a preamble is retained: with
/// fewer, copying it takes a time comparable to their evaluation.
const SHORTEST_PREAMBLE: usize = 32;

/// A sequence retained at the end of a preamble.
#[derive(Clone, Debug)]
struct Preamble {
    /// The index of the sequence.
    sequence: usize,
    /// The tokens evaluated in it; empty if there are none.
    tokens: Vec<TokenId>,
}

impl PromptCaches {
    /// Caches for `count` sequences, at least one.
    ///
    /// # Panics
    ///
    /// If `count` is zero.
    pub fn new(count: usize) -> Self {
        assert!(count > 0, "a prompt requires a sequence");
        Self {
            caches: vec![PromptCache::default(); count],
            // The first sequence, which is selected, is the first to be used.
            by_use: (0..count).collect(),
            preambles: (count..count + PREAMBLE_COUNT)
                .map(|sequence| Preamble {
                    sequence,
                    tokens: Vec::new(),
                })
                .collect(),
            shortest_preamble: SHORTEST_PREAMBLE,
        }
    }

    /// As [`PromptCache::generate`], after selecting among the sequences of
    /// `sequence`, which must be used for these caches alone. The first
    /// `preamble_length` tokens are those that other conversations are expected
    /// to have in common with this one.
    ///
    /// # Errors
    ///
    /// As [`PromptCache::generate`].
    #[allow(clippy::too_many_arguments)]
    pub fn generate(
        &mut self,
        sequence: &mut dyn Sequence,
        tokeniser: &Tokeniser,
        prompt_tokens: &[TokenId],
        preamble_length: Option<usize>,
        expected_departure: Option<usize>,
        token_limit: usize,
        sampler: &mut Sampler,
        report: &mut Report<'_>,
    ) -> Result<Generation, GenerationError> {
        check_length(prompt_tokens, sequence.capacity())?;
        let present = self.by_use[self.by_use.len() - 1];
        let (mut index, retained) = self
            .by_use
            .iter()
            .map(|&index| (index, self.caches[index].retained_length(prompt_tokens)))
            // The least recently used of several equals.
            .rev()
            .max_by_key(|&(_, retained)| retained)
            .expect("there is at least one sequence");
        // The longest preamble that spares the prompt more than a sequence does.
        let preamble = (0..self.preambles.len())
            .filter(|&preamble| {
                let tokens = &self.preambles[preamble].tokens;
                (retained + 1..prompt_tokens.len()).contains(&tokens.len())
                    && prompt_tokens.starts_with(tokens)
            })
            .max_by_key(|&preamble| self.preambles[preamble].tokens.len());
        if preamble.is_some() {
            index = self.by_use[0];
        }
        self.by_use.retain(|&other| other != index);
        self.by_use.push(index);

        let start = Instant::now();
        // What a failure has left need not be retained.
        if self.caches[present].evaluated.is_empty() {
            sequence.discard_sequence(present);
        }
        if retained == 0 || preamble.is_some() {
            self.caches[index] = PromptCache::default();
            sequence.discard_sequence(index);
        }
        if let Err(error) = sequence.select_sequence(index) {
            self.caches[present] = PromptCache::default();
            self.caches[index] = PromptCache::default();
            return Err(error);
        }
        let mut cached = retained;
        if let Some(preamble) = preamble {
            let preamble = self.preambles.remove(preamble);
            let copied = sequence.copy_sequence_from(preamble.sequence);
            if copied.is_ok() {
                cached = preamble.tokens.len();
                self.caches[index].evaluated.clone_from(&preamble.tokens);
            }
            self.preambles.push(preamble);
            copied?;
        }
        let selection_time = start.elapsed();

        // The preamble of this prompt takes the place of that used least
        // recently.
        let shortest = self.shortest_preamble.max(cached + 1);
        let retained_preamble =
            preamble_length.filter(|length| (shortest..prompt_tokens.len()).contains(length));
        let copy = retained_preamble.map(|length| {
            let replaced = &mut self.preambles[0];
            replaced.tokens.clear();
            sequence.discard_sequence(replaced.sequence);
            (length, replaced.sequence)
        });
        let mut generation = self.caches[index].generate_with_copy(
            sequence,
            tokeniser,
            prompt_tokens,
            expected_departure,
            copy,
            token_limit,
            sampler,
            report,
        )?;
        // An evaluation interrupted at the end of the preamble has not copied
        // the state.
        if let Some((length, sequence)) = copy
            && generation.cached_tokens + generation.prompt_tokens > length
        {
            self.preambles.remove(0);
            self.preambles.push(Preamble {
                sequence,
                tokens: prompt_tokens[..length].to_vec(),
            });
        }
        generation.selection_time = selection_time;
        Ok(generation)
    }
}

/// The prompt by which a model answers a conversation.
#[derive(Clone, Debug)]
pub struct ChatPrompt {
    rendered: String,
    tokens: Vec<TokenId>,
    preamble_length: Option<usize>,
    expected_departure: Option<usize>,
}

impl ChatPrompt {
    /// Renders and encodes `messages`, with `tools` offered to the model.
    ///
    /// # Errors
    ///
    /// A template that rejects the conversation or does not set out tools.
    pub fn new(
        messages: &[Message],
        tools: &Tools,
        template: &ChatTemplate,
        tokeniser: &Tokeniser,
        reasoning: &Reasoning,
    ) -> Result<Self, ChatTemplateError> {
        let rendered = template.render(messages, tools, reasoning)?;
        let tokens = template.encode(&rendered, tokeniser);
        let encode = |messages: &[Message]| {
            let rendered = template.render(messages, tools, reasoning).ok()?;
            Some(template.encode(&rendered, tokeniser))
        };
        let expected_departure = expected_common_length(messages, &rendered, &tokens, encode);
        let has_preamble = !tools.is_empty()
            || messages
                .first()
                .is_some_and(|message| message.role == Role::System);
        let preamble_length = has_preamble
            .then(|| preamble_length(messages, &tokens, encode))
            .flatten();
        Ok(Self {
            rendered,
            tokens,
            preamble_length,
            expected_departure,
        })
    }

    /// The tokens of the prompt.
    pub fn tokens(&self) -> &[TokenId] {
        &self.tokens
    }

    /// Number of leading tokens that a conversation of the same instructions
    /// and tools is expected to begin with, for [`PromptCaches::generate`];
    /// `None` without either.
    pub fn preamble_length(&self) -> Option<usize> {
        self.preamble_length
    }

    /// Index of the first token in which the prompt after the next message of
    /// the user is expected to differ, for [`PromptCache::generate`].
    pub fn expected_departure(&self) -> Option<usize> {
        self.expected_departure
    }

    /// Separates the text generated from this prompt into reasoning and
    /// answer.
    pub fn splitter(&self) -> AnswerSplitter {
        AnswerSplitter::new(&self.rendered)
    }
}

/// A chat with a model.
///
/// The whole conversation is rendered for each answer, and evaluated from
/// where it departs from the tokens already evaluated, as far as
/// [`PromptCache`] permits. The templates of Qwen omit the reasoning of
/// earlier answers, so that the last answer is evaluated again.
#[derive(Clone, Debug, Default)]
pub struct Conversation {
    messages: Vec<Message>,
    cache: PromptCache,
}

impl Conversation {
    /// A conversation that begins with the instructions `system`, if any.
    pub fn new(system: Option<&str>) -> Self {
        Self {
            messages: system
                .map(|text| Message::new(Role::System, text))
                .into_iter()
                .collect(),
            cache: PromptCache::default(),
        }
    }

    /// The messages so far.
    pub fn messages(&self) -> &[Message] {
        &self.messages
    }

    /// Discards every message but the system message.
    pub fn clear(&mut self) {
        self.messages.retain(|message| message.role == Role::System);
    }

    /// Answers `text` as the next message of the user with at most
    /// `token_limit` tokens, and adds both to the conversation. `sequence`
    /// must be the one of the earlier answers, not used otherwise since.
    ///
    /// # Errors
    ///
    /// A template that rejects the conversation, a conversation that leaves
    /// no room for an answer, or a failure of the sequence. The messages are
    /// then those before the call.
    #[allow(clippy::too_many_arguments)]
    pub fn answer(
        &mut self,
        text: &str,
        sequence: &mut dyn Sequence,
        tokeniser: &Tokeniser,
        template: &ChatTemplate,
        reasoning: &Reasoning,
        token_limit: usize,
        sampler: &mut Sampler,
        report: &mut Report<'_>,
    ) -> Result<Generation, GenerationError> {
        let mut messages = self.messages.clone();
        messages.push(Message::new(Role::User, text));
        let prompt = ChatPrompt::new(&messages, &Tools::default(), template, tokeniser, reasoning)?;
        let mut answer = String::new();
        let generation = self.cache.generate(
            sequence,
            tokeniser,
            prompt.tokens(),
            prompt.expected_departure(),
            token_limit,
            sampler,
            &mut |progress| {
                if let Progress::Text(text) = progress {
                    answer.push_str(text);
                }
                report(progress)
            },
        )?;
        messages.push(prompt.splitter().message(&answer));
        self.messages = messages;
        Ok(generation)
    }
}

/// Number of leading tokens that `first` and `second` have in common.
fn common_length(first: &[TokenId], second: &[TokenId]) -> usize {
    first
        .iter()
        .zip(second)
        .take_while(|(first, second)| first == second)
        .count()
}

/// Number of leading tokens of `prompt`, the encoding of `rendered`, that the
/// prompt after the next message of the user is expected to repeat, less than
/// all of them. It is found by means of a short answer and message in place of
/// those to come, which `encode` renders after `messages`; `None` if it fails
/// or if there are none.
///
/// Many templates omit the reasoning of earlier answers, or its tags, which
/// the present prompt ends with. The next prompt then departs from the tokens
/// evaluated at the beginning of the present answer.
fn expected_common_length(
    messages: &[Message],
    rendered: &str,
    prompt: &[TokenId],
    encode: impl Fn(&[Message]) -> Option<Vec<TokenId>>,
) -> Option<usize> {
    let mut messages = messages.to_vec();
    messages.push(AnswerSplitter::new(rendered).message("x</think>x"));
    messages.push(Message::new(Role::User, "x"));
    let length = common_length(prompt, &encode(&messages)?).min(prompt.len() - 1);
    (length > 0).then_some(length)
}

/// Number of leading tokens of `prompt`, the encoding of `messages`, that a
/// conversation of the same instructions and tools but another first message is
/// expected to repeat, less than all of them. It is found by means of a message
/// that differs from the first in its first character; `None` if `encode` fails
/// or if there are none.
fn preamble_length(
    messages: &[Message],
    prompt: &[TokenId],
    encode: impl Fn(&[Message]) -> Option<Vec<TokenId>>,
) -> Option<usize> {
    let first = messages
        .iter()
        .position(|message| message.role != Role::System)?;
    let text = if messages[first].content.trim_start().starts_with('x') {
        "y"
    } else {
        "x"
    };
    let mut messages = messages[..first].to_vec();
    messages.push(Message::new(Role::User, text));
    let length = common_length(prompt, &encode(&messages)?).min(prompt.len() - 1);
    (length > 0).then_some(length)
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use crate::gguf::tests::{GgufBuilder, parse};
    use crate::sampler::SamplerSettings;

    pub(crate) const END: TokenId = 5;

    /// A template under which an answer remains as it was evaluated.
    const TEMPLATE: &str = "{% for m in messages %}{% if m.role == 'user' %}a{{ m.content }}b\
        {% else %}{{ m.content }}{% endif %}{% endfor %}";

    /// The letters a to e, then an end-of-generation token.
    pub(crate) fn tokeniser() -> Tokeniser {
        let file = GgufBuilder::new()
            .string("tokenizer.ggml.model", "gpt2")
            .string("tokenizer.ggml.pre", "qwen2")
            .string_array("tokenizer.ggml.tokens", &["a", "b", "c", "d", "e", "<end>"])
            .string_array("tokenizer.ggml.merges", &[])
            .u32("tokenizer.ggml.eos_token_id", END);
        Tokeniser::from_gguf(&parse(&file.build()).unwrap()).unwrap()
    }

    /// A sequence that predicts the tokens of `script` in turn, whatever is
    /// evaluated, and records the evaluations.
    pub(crate) struct Scripted {
        script: Vec<TokenId>,
        predicted: usize,
        evaluated: Vec<TokenId>,
        capacity: usize,
        resets: usize,
        saved: Option<usize>,
        /// The index of the present sequence.
        selected: usize,
        /// The tokens and the saved positions of the others.
        detached: std::collections::HashMap<usize, (Vec<TokenId>, Option<usize>)>,
        fails: bool,
        batch_length: usize,
        /// The number of tokens of each batch evaluated.
        batches: Vec<usize>,
        /// Number of tokens proposed together; every third position of the
        /// proposals departs from the script.
        draft_length: usize,
        copy_length: usize,
        /// Tokens and logits of the present trial.
        trial: Vec<(TokenId, Vec<f32>)>,
        /// The number of tokens of each trial.
        trials: Vec<usize>,
        /// Time taken by each evaluation.
        pub(crate) delay: Duration,
        logits: Vec<f32>,
    }

    impl Scripted {
        pub(crate) fn new(script: &[TokenId], capacity: usize) -> Self {
            Self {
                script: script.to_vec(),
                predicted: 0,
                evaluated: Vec::new(),
                capacity,
                resets: 0,
                saved: None,
                selected: 0,
                detached: Default::default(),
                fails: false,
                batch_length: 1,
                batches: Vec::new(),
                draft_length: 0,
                copy_length: 0,
                trial: Vec::new(),
                trials: Vec::new(),
                delay: Duration::ZERO,
                logits: Vec::new(),
            }
        }
    }

    impl Sequence for Scripted {
        fn evaluate(&mut self, token: TokenId) -> Result<(), GenerationError> {
            if self.fails {
                return Err("failure".into());
            }
            std::thread::sleep(self.delay);
            assert!(self.evaluated.len() < self.capacity);
            self.evaluated.push(token);
            Ok(())
        }

        fn evaluate_with_logits(&mut self, token: TokenId) -> Result<&[f32], GenerationError> {
            self.evaluate(token)?;
            self.logits = vec![0.0; 6];
            self.logits[self.script[self.predicted] as usize] = 1.0;
            self.predicted += 1;
            Ok(&self.logits)
        }

        fn batch_length(&self) -> usize {
            self.batch_length
        }

        fn evaluate_batch(&mut self, tokens: &[TokenId]) -> Result<(), GenerationError> {
            self.batches.push(tokens.len());
            tokens.iter().try_for_each(|&token| self.evaluate(token))
        }

        fn draft_length(&self) -> usize {
            self.draft_length
        }

        fn copy_length(&self) -> usize {
            self.copy_length
        }

        fn draft(&mut self, _: TokenId, count: usize) -> Result<Vec<TokenId>, GenerationError> {
            assert!(self.trial.is_empty(), "a proposal within a trial");
            assert!((1..=self.draft_length).contains(&count));
            let proposed = self.script.iter().enumerate().skip(self.predicted);
            Ok(proposed
                .take(count)
                .map(|(index, &token)| if index % 3 == 2 { token ^ 1 } else { token })
                .collect())
        }

        fn evaluate_trial(&mut self, tokens: &[TokenId]) -> Result<(), GenerationError> {
            assert!(self.trial.is_empty(), "a trial within a trial");
            self.trials.push(tokens.len());
            for &token in tokens {
                let logits = self.evaluate_with_logits(token)?.to_vec();
                self.trial.push((token, logits));
            }
            Ok(())
        }

        fn trial_logits(&self, index: usize) -> &[f32] {
            &self.trial[index].1
        }

        fn end_trial(&mut self, withdrawn: usize) -> Result<(), GenerationError> {
            assert!(withdrawn < self.trial.len());
            self.evaluated.truncate(self.evaluated.len() - withdrawn);
            self.predicted -= withdrawn;
            self.trial.clear();
            Ok(())
        }

        fn position(&self) -> usize {
            self.evaluated.len()
        }

        fn capacity(&self) -> usize {
            self.capacity
        }

        fn reset(&mut self) {
            self.evaluated.clear();
            self.resets += 1;
            self.saved = None;
        }

        fn save(&mut self) -> Result<(), GenerationError> {
            self.saved = Some(self.evaluated.len());
            Ok(())
        }

        fn saved_position(&self) -> Option<usize> {
            self.saved
        }

        fn restore(&mut self) -> Result<(), GenerationError> {
            self.evaluated.truncate(self.saved.unwrap());
            Ok(())
        }

        fn select_sequence(&mut self, index: usize) -> Result<(), GenerationError> {
            let selected = self.detached.remove(&index);
            if index == self.selected {
                return Ok(());
            }
            let (evaluated, saved) = if self.fails {
                self.detached.remove(&self.selected);
                Default::default()
            } else {
                let present = (std::mem::take(&mut self.evaluated), self.saved);
                self.detached.insert(self.selected, present);
                selected.unwrap_or_default()
            };
            self.evaluated = evaluated;
            self.saved = saved;
            self.selected = index;
            if self.fails {
                return Err("failure".into());
            }
            Ok(())
        }

        fn copy_sequence_to(&mut self, index: usize) -> Result<(), GenerationError> {
            assert_ne!(index, self.selected);
            self.detached.insert(index, (self.evaluated.clone(), None));
            Ok(())
        }

        fn copy_sequence_from(&mut self, index: usize) -> Result<(), GenerationError> {
            assert_ne!(index, self.selected);
            self.reset();
            if self.fails {
                return Err("failure".into());
            }
            self.evaluated.clone_from(&self.detached[&index].0);
            Ok(())
        }

        fn discard_sequence(&mut self, index: usize) {
            if index == self.selected {
                self.reset();
            } else {
                self.detached.remove(&index);
            }
        }
    }

    fn greedy() -> Sampler {
        Sampler::new(SamplerSettings::default(), 0).unwrap()
    }

    #[test]
    fn proposals_do_not_alter_the_tokens() {
        let script = [2, 3, 4, 0, 1, 2, 3, 0, 4, 1, 2, 0, END, 0, 0, 0];
        // The end is reached by the end-of-generation token, by the limit of
        // tokens and by the capacity of the context, within trials and between.
        for capacity in 3..=16 {
            for token_limit in 0..=14 {
                let mut plain = Scripted::new(&script, capacity);
                let (expected, expected_text) = run(&mut plain, token_limit);
                for draft_length in 1..=4 {
                    let mut speculative = Scripted::new(&script, capacity);
                    speculative.draft_length = draft_length;
                    let (generation, text) = run(&mut speculative, token_limit);
                    let case = format!("{capacity} {token_limit} {draft_length}");
                    assert_eq!(generation.tokens, expected.tokens, "{case}");
                    assert_eq!(text, expected_text, "{case}");
                    assert_eq!(generation.stop_reason, expected.stop_reason, "{case}");
                    assert_eq!(generation.evaluated, expected.evaluated, "{case}");
                    assert_eq!(speculative.evaluated, plain.evaluated, "{case}");
                    assert_eq!(
                        generation.evaluated,
                        speculative.trials.len() + generation.drafted.accepted,
                        "{case}"
                    );
                }
            }
        }
    }

    #[test]
    fn accepted_proposals_save_evaluations() {
        let mut sequence = Scripted::new(&[2, 3, 4, 0, 1, 2, 3], 16);
        sequence.draft_length = 2;
        let (generation, _) = run(&mut sequence, 6);
        assert_eq!(generation.tokens, [2, 3, 4, 0, 1, 2]);
        // The proposals at indices 2 and 5 of the script are wrong, and none is
        // made for a token that would not be evaluated.
        assert_eq!(sequence.trials, [3, 3]);
        assert_eq!(
            (generation.drafted.proposed, generation.drafted.accepted),
            (4, 3)
        );
    }

    #[test]
    fn copies_do_not_alter_the_tokens() {
        // A passage, which recurs twice with another continuation each time,
        // and a period.
        let passage = [2, 3, 4, 0, 1, 2, 3, 0, 4, 1, 2, 0, 0, 3];
        let mut script = [&passage[..], &[1, 4], &passage, &[2, 2], &passage].concat();
        script.extend([0, 1].repeat(12));
        let length = script.len();
        script.extend([END; 20]);
        for capacity in [length / 2, length, length + 20] {
            for token_limit in [1, 20, 33, 34, 35, 50, length, length + 1] {
                let mut plain = Scripted::new(&script, capacity);
                let (expected, expected_text) = run(&mut plain, token_limit);
                for (draft_length, copy_length) in
                    (0..=3).flat_map(|draft| [1, 3, 8, 15].map(|copy| (draft, copy)))
                {
                    let mut speculative = Scripted::new(&script, capacity);
                    speculative.draft_length = draft_length;
                    speculative.copy_length = copy_length;
                    let (generation, text) = run(&mut speculative, token_limit);
                    let case = format!("{capacity} {token_limit} {draft_length} {copy_length}");
                    assert_eq!(generation.tokens, expected.tokens, "{case}");
                    assert_eq!(text, expected_text, "{case}");
                    assert_eq!(generation.stop_reason, expected.stop_reason, "{case}");
                    assert_eq!(generation.evaluated, expected.evaluated, "{case}");
                    assert_eq!(speculative.evaluated, plain.evaluated, "{case}");
                    let Generation {
                        drafted, copied, ..
                    } = generation;
                    assert_eq!(
                        generation.evaluated,
                        speculative.trials.len() + drafted.accepted + copied.accepted,
                        "{case}"
                    );
                    assert!(
                        speculative
                            .trials
                            .iter()
                            .all(|&trial| trial <= draft_length.max(copy_length) + 1)
                    );
                    if expected.evaluated >= length - 1 {
                        assert!(copied.accepted > copied.proposed / 2, "{case}: {copied:?}");
                    }
                }
            }
        }
    }

    #[test]
    fn a_prompt_evaluated_before_is_copied() {
        let passage = [2, 3, 4, 0, 1, 2, 3, 0, 4, 1, 2, 0, 0, 3, 1, 4, 2];
        let script = [&[3, END], &passage[..], &[END, END, END, END]].concat();
        let mut sequence = Scripted::new(&script, 64);
        sequence.copy_length = 4;
        let mut cache = PromptCache::default();
        let mut answer = |prompt: &[TokenId]| {
            cache
                .generate(
                    &mut sequence,
                    &tokeniser(),
                    prompt,
                    None,
                    32,
                    &mut greedy(),
                    &mut |_| ControlFlow::Continue(()),
                )
                .unwrap()
        };
        let first = answer(&passage);
        assert_eq!(first.copied, ProposalCount::default());
        let prompt = [&passage[..], &[3, 1]].concat();
        let second = answer(&prompt);
        assert_eq!(second.cached_tokens, passage.len() + 1);
        assert_eq!(second.tokens, passage);
        // The passage is recognised after its first MATCH_LENGTH tokens.
        assert!(second.copied.accepted >= 3, "{:?}", second.copied);
    }

    /// Generates from the prompt "ab"; returns the outcome and the text.
    fn run(sequence: &mut Scripted, token_limit: usize) -> (Generation, String) {
        let mut text = String::new();
        let generation = generate(
            sequence,
            &tokeniser(),
            &[0, 1],
            token_limit,
            true,
            &mut greedy(),
            &mut |progress| {
                if let Progress::Text(piece) = progress {
                    text.push_str(piece);
                }
                ControlFlow::Continue(())
            },
        )
        .unwrap();
        (generation, text)
    }

    /// Batches end where the state is saved, and the last one gives the logits.
    #[test]
    fn evaluates_a_prompt_in_batches() {
        let prompt = [0, 1, 0, 1, 0, 1, 0];
        for (save_before, batches, reports) in [
            (None, vec![3, 3, 0], vec![3, 6]),
            (Some(0), vec![3, 3, 0], vec![3, 6]),
            (Some(4), vec![3, 1, 2], vec![3, 4]),
            (Some(6), vec![3, 3, 0], vec![3, 6]),
        ] {
            let mut sequence = Scripted::new(&[END], 9);
            sequence.batch_length = 3;
            let mut evaluated = Vec::new();
            generate_with_copies(
                &mut sequence,
                &tokeniser(),
                &[],
                &prompt,
                &save_before.map_or(vec![], |index| vec![(index, StateCopy::Saved)]),
                4,
                true,
                &mut greedy(),
                &mut |progress| {
                    if let Progress::Prompt {
                        evaluated: count, ..
                    } = progress
                    {
                        evaluated.push(count);
                    }
                    ControlFlow::Continue(())
                },
            )
            .unwrap();
            // The default evaluation of the last batch passes all but its
            // last token as a batch.
            assert_eq!(sequence.batches, batches);
            assert_eq!(evaluated, reports);
            assert_eq!(sequence.evaluated, prompt);
            assert_eq!(sequence.saved, save_before);
        }
    }

    #[test]
    fn generation_stops_for_each_reason() {
        for (token_limit, capacity, stop_reason, text, evaluated) in [
            (9, 9, StopReason::EndOfGeneration, "cde", 3),
            (2, 9, StopReason::TokenLimit, "cd", 1),
            (0, 9, StopReason::TokenLimit, "", 0),
            (9, 3, StopReason::ContextFull, "cd", 1),
        ] {
            let mut sequence = Scripted::new(&[2, 3, 4, END], capacity);
            let (generation, generated) = run(&mut sequence, token_limit);
            assert_eq!(generation.stop_reason, stop_reason);
            assert_eq!(generated, text);
            assert_eq!(generation.tokens.len(), text.len());
            assert_eq!(generation.evaluated, evaluated);
            assert_eq!(sequence.position(), 2 + evaluated);
        }
    }

    #[test]
    fn reasoning_tags_are_generated_as_text() {
        // Every token but the letter is a control token.
        let file = GgufBuilder::new()
            .string("tokenizer.ggml.model", "gpt2")
            .string("tokenizer.ggml.pre", "qwen2")
            .string_array(
                "tokenizer.ggml.tokens",
                &["a", "<think>", "</think>", "<other>", "e", "<end>"],
            )
            .i32_array("tokenizer.ggml.token_type", &[1, 3, 3, 3, 1, 3])
            .string_array("tokenizer.ggml.merges", &[])
            .u32("tokenizer.ggml.eos_token_id", END);
        let tokeniser = Tokeniser::from_gguf(&parse(&file.build()).unwrap()).unwrap();
        let mut text = String::new();
        generate(
            &mut Scripted::new(&[1, 0, 3, 2, 4, END], 9),
            &tokeniser,
            &[0],
            9,
            true,
            &mut greedy(),
            &mut |progress| {
                if let Progress::Text(piece) = progress {
                    text.push_str(piece);
                }
                ControlFlow::Continue(())
            },
        )
        .unwrap();
        assert_eq!(text, "<think>a</think>e");
    }

    #[test]
    fn empty_prompt_is_rejected() {
        let mut sequence = Scripted::new(&[END], 4);
        let result = generate(
            &mut sequence,
            &tokeniser(),
            &[],
            1,
            true,
            &mut greedy(),
            &mut |_| ControlFlow::Continue(()),
        );
        assert!(result.is_err());
    }

    fn answer(
        conversation: &mut Conversation,
        sequence: &mut Scripted,
        template: &str,
        text: &str,
    ) -> Result<Generation, GenerationError> {
        conversation.answer(
            text,
            sequence,
            &tokeniser(),
            &ChatTemplate::new(template, "", "").unwrap(),
            &Reasoning::TemplateDefault,
            9,
            &mut greedy(),
            &mut |_| ControlFlow::Continue(()),
        )
    }

    #[test]
    fn conversation_continues_the_evaluated_sequence() {
        let mut sequence = Scripted::new(&[2, END, 3, END], 20);
        let mut conversation = Conversation::new(None);
        answer(&mut conversation, &mut sequence, TEMPLATE, "e").unwrap();
        assert_eq!(sequence.evaluated, [0, 4, 1, 2]);
        let resets = sequence.resets;
        let second = answer(&mut conversation, &mut sequence, TEMPLATE, "d").unwrap();
        assert_eq!(second.prompt_tokens, 3);
        assert_eq!(sequence.resets, resets);
        assert_eq!(sequence.evaluated, [0, 4, 1, 2, 0, 3, 1, 3]);
        assert_eq!(conversation.messages().len(), 4);
        assert_eq!(conversation.messages()[3].content, "d");
    }

    #[test]
    fn conversation_returns_to_the_state_before_an_altered_answer() {
        // The prompt opens the reasoning with "d", which is omitted from an
        // earlier answer.
        let template = "{% for m in messages %}{% if m.role == 'user' %}a{{ m.content }}b\
            {% else %}{{ m.content }}{% endif %}{% endfor %}d";
        let mut sequence = Scripted::new(&[2, END, 3, END, 4, END], 20);
        let mut conversation = Conversation::new(None);
        answer(&mut conversation, &mut sequence, template, "e").unwrap();
        assert_eq!(sequence.evaluated, [0, 4, 1, 3, 2]);
        assert_eq!(sequence.saved, Some(3));
        let resets = sequence.resets;
        let second = answer(&mut conversation, &mut sequence, template, "a").unwrap();
        assert_eq!(second.prompt_tokens, 5);
        assert_eq!(sequence.evaluated, [0, 4, 1, 2, 0, 0, 1, 3, 3]);
        assert_eq!(sequence.saved, Some(7));
        answer(&mut conversation, &mut sequence, template, "c").unwrap();
        assert_eq!(sequence.evaluated, [0, 4, 1, 2, 0, 0, 1, 3, 0, 2, 1, 3, 4]);
        assert_eq!(sequence.resets, resets);

        // Without its messages the conversation departs before that state.
        conversation.clear();
        sequence.script.extend([2, END]);
        answer(&mut conversation, &mut sequence, template, "b").unwrap();
        assert_eq!(sequence.evaluated, [0, 1, 1, 3, 2]);
        assert_eq!(sequence.resets, resets + 1);
    }

    #[test]
    fn conversation_begins_again_when_the_template_alters_the_past() {
        // The number of messages precedes them, so that no two prompts have a
        // beginning in common.
        let template = "{{ 'abcde'[messages | length] }}{% for m in messages if m.role == 'user' %}\
            a{{ m.content }}{% endfor %}";
        let mut sequence = Scripted::new(&[2, END, 3, END], 20);
        let mut conversation = Conversation::new(None);
        answer(&mut conversation, &mut sequence, template, "e").unwrap();
        let resets = sequence.resets;
        let second = answer(&mut conversation, &mut sequence, template, "d").unwrap();
        assert_eq!(second.prompt_tokens, 5);
        assert_eq!(sequence.resets, resets + 1);
        assert_eq!(sequence.evaluated, [3, 0, 4, 0, 3, 3]);
    }

    #[test]
    fn failed_answer_leaves_the_messages_and_begins_again() {
        let mut sequence = Scripted::new(&[2, END, 3, END], 8);
        let mut conversation = Conversation::new(Some("c"));
        answer(&mut conversation, &mut sequence, TEMPLATE, "e").unwrap();
        let messages = conversation.messages().to_vec();
        // Too long for the context: the sequence is not disturbed.
        assert!(answer(&mut conversation, &mut sequence, TEMPLATE, "eeeeee").is_err());
        assert_eq!(sequence.position(), 5);
        sequence.fails = true;
        assert!(answer(&mut conversation, &mut sequence, TEMPLATE, "").is_err());
        assert_eq!(conversation.messages(), messages);
        sequence.fails = false;
        let retried = answer(&mut conversation, &mut sequence, TEMPLATE, "").unwrap();
        assert_eq!(retried.prompt_tokens, 7);
        conversation.clear();
        assert_eq!(conversation.messages(), &messages[..1]);
    }

    /// Continues `prompt` by one token; returns the numbers of tokens cached
    /// and evaluated.
    fn continue_prompt(
        caches: &mut PromptCaches,
        sequence: &mut Scripted,
        prompt: &[TokenId],
        expected_departure: Option<usize>,
    ) -> Result<(usize, usize), GenerationError> {
        let generation = caches.generate(
            sequence,
            &tokeniser(),
            prompt,
            None,
            expected_departure,
            1,
            &mut greedy(),
            &mut |_| ControlFlow::Continue(()),
        )?;
        assert_eq!(sequence.evaluated, prompt);
        Ok((generation.cached_tokens, generation.prompt_tokens))
    }

    #[test]
    fn alternating_prompts_continue_their_sequences() {
        let mut sequence = Scripted::new(&[4; 20], 16);
        let mut caches = PromptCaches::new(2);
        let mut run = |prompt: &[TokenId], departure| {
            continue_prompt(&mut caches, &mut sequence, prompt, departure).unwrap()
        };
        assert_eq!(run(&[0, 1, 2], None), (0, 3));
        // The beginning in common does not suffice without a saved state.
        assert_eq!(run(&[0, 1, 3, 3], Some(3)), (0, 4));
        assert_eq!(run(&[0, 1, 2, 4], None), (3, 1));
        // From the saved state, and with it retained by the other sequence.
        assert_eq!(run(&[0, 1, 3, 2, 2], None), (3, 2));
        assert_eq!(run(&[0, 1, 2, 4, 4], None), (4, 1));
        assert_eq!(run(&[0, 1, 3, 4], None), (3, 1));
        // A third conversation takes the place of that used least recently.
        assert_eq!(run(&[2, 2], None), (0, 2));
        assert_eq!(run(&[0, 1, 3, 4, 0], None), (4, 1));
        assert_eq!(run(&[0, 1, 2, 4, 4, 0], None), (0, 6));
        assert_eq!(run(&[2, 2, 2], None), (0, 3));
    }

    #[test]
    fn one_sequence_serves_one_conversation() {
        let mut sequence = Scripted::new(&[4; 20], 16);
        let mut caches = PromptCaches::new(1);
        let mut run =
            |prompt: &[TokenId]| continue_prompt(&mut caches, &mut sequence, prompt, None).unwrap();
        assert_eq!(run(&[0, 1]), (0, 2));
        assert_eq!(run(&[0, 1, 2]), (2, 1));
        assert_eq!(run(&[1, 1]), (0, 2));
        assert_eq!(run(&[0, 1, 2, 3]), (0, 4));
    }

    #[test]
    fn a_failure_leaves_the_other_sequences() {
        let mut sequence = Scripted::new(&[4; 20], 16);
        let mut caches = PromptCaches::new(3);
        let mut run = |sequence: &mut Scripted, prompt: &[TokenId]| {
            continue_prompt(&mut caches, sequence, prompt, None)
        };
        run(&mut sequence, &[0, 1]).unwrap();
        run(&mut sequence, &[1, 1]).unwrap();
        // A prompt refused, which selects no sequence.
        assert!(run(&mut sequence, &[2; 16]).is_err());
        assert!(run(&mut sequence, &[]).is_err());
        assert_eq!(sequence.selected, 1);
        // In the evaluation, then in the selection, by which the present
        // sequence and that selected are lost.
        sequence.fails = true;
        assert!(run(&mut sequence, &[1, 1, 1]).is_err());
        assert!(run(&mut sequence, &[2, 2]).is_err());
        sequence.fails = false;
        assert_eq!(run(&mut sequence, &[0, 1, 1]).unwrap(), (2, 1));
        assert_eq!(run(&mut sequence, &[1, 1, 1]).unwrap(), (0, 3));
        assert_eq!(run(&mut sequence, &[2, 2]).unwrap(), (0, 2));
        assert_eq!(run(&mut sequence, &[0, 1, 1, 1]).unwrap(), (3, 1));
    }

    #[test]
    fn conversations_begin_from_a_common_preamble() {
        let mut sequence = Scripted::new(&[4; 40], 16);
        sequence.batch_length = 4;
        let mut caches = PromptCaches::new(2);
        caches.shortest_preamble = 2;
        let mut run = |sequence: &mut Scripted, prompt: &[TokenId], preamble, limit| {
            let generation = caches.generate(
                sequence,
                &tokeniser(),
                prompt,
                Some(preamble),
                Some(prompt.len() - 1),
                1,
                &mut greedy(),
                &mut |progress| match progress {
                    Progress::Prompt { evaluated, .. } if evaluated >= limit => {
                        ControlFlow::Break(())
                    }
                    _ => ControlFlow::Continue(()),
                },
            )?;
            assert_eq!(
                sequence.evaluated,
                prompt[..generation.cached_tokens + generation.prompt_tokens]
            );
            Ok::<_, GenerationError>((generation.cached_tokens, generation.prompt_tokens))
        };
        let all = usize::MAX;
        // Interrupted at the end of the preamble, whose state is not copied.
        assert_eq!(run(&mut sequence, &[3, 3, 3, 0, 1], 3, 3).unwrap(), (0, 3));
        assert_eq!(run(&mut sequence, &[3, 3, 0, 0], 2, all).unwrap(), (0, 4));
        // Of two new conversations with a preamble, each in place of the
        // sequence used least recently.
        assert_eq!(run(&mut sequence, &[0, 1, 2, 3], 3, all).unwrap(), (0, 4));
        assert_eq!(
            run(&mut sequence, &[0, 1, 2, 4, 4], 3, all).unwrap(),
            (3, 2)
        );
        assert_eq!(
            run(&mut sequence, &[0, 1, 2, 0, 0], 3, all).unwrap(),
            (3, 2)
        );
        // The first continues from its saved state rather than the preamble.
        assert_eq!(
            run(&mut sequence, &[0, 1, 2, 4, 1, 1], 3, all).unwrap(),
            (4, 2)
        );
        // A longer preamble begins from the shorter and is retained as well.
        assert_eq!(
            run(&mut sequence, &[0, 1, 2, 1, 1, 0], 5, all).unwrap(),
            (3, 3)
        );
        assert_eq!(
            run(&mut sequence, &[0, 1, 2, 1, 1, 2], 5, all).unwrap(),
            (5, 1)
        );
        // A third takes the place of that used least recently, and one below
        // the shortest length none.
        assert_eq!(run(&mut sequence, &[4, 4, 0], 2, all).unwrap(), (0, 3));
        assert_eq!(run(&mut sequence, &[2, 0], 1, all).unwrap(), (0, 2));
        assert_eq!(
            run(&mut sequence, &[0, 1, 2, 1, 1, 3], 5, all).unwrap(),
            (5, 1)
        );
        assert_eq!(run(&mut sequence, &[2, 1], 1, all).unwrap(), (1, 1));
        assert_eq!(run(&mut sequence, &[1, 1], 1, all).unwrap(), (0, 2));
        assert_eq!(run(&mut sequence, &[0, 1, 2, 2], 3, all).unwrap(), (0, 4));

        // The state after a preamble survives a failure of another sequence.
        sequence.fails = true;
        assert!(run(&mut sequence, &[0, 1, 2, 0], 3, all).is_err());
        sequence.fails = false;
        assert_eq!(run(&mut sequence, &[0, 1, 2, 0], 3, all).unwrap(), (3, 1));
    }

    #[test]
    fn preamble_ends_before_the_first_message() {
        let template = ChatTemplate::new(
            "{% for m in messages %}{% if m.role == 'user' %}a{{ m.content }}b\
             {% else %}d{{ m.content }}{% endif %}{% endfor %}",
            "",
            "",
        )
        .unwrap();
        let preamble_length = |messages: &[(Role, &str)]| {
            let messages: Vec<Message> = messages
                .iter()
                .map(|&(role, text)| Message::new(role, text))
                .collect();
            ChatPrompt::new(
                &messages,
                &Tools::default(),
                &template,
                &tokeniser(),
                &Reasoning::TemplateDefault,
            )
            .unwrap()
            .preamble_length()
        };
        let system = (Role::System, "cc");
        assert_eq!(preamble_length(&[system, (Role::User, "e")]), Some(4));
        assert_eq!(
            preamble_length(&[
                system,
                (Role::User, "e"),
                (Role::Assistant, "e"),
                (Role::User, "c")
            ]),
            Some(4)
        );
        assert_eq!(preamble_length(&[(Role::User, "e")]), None);
        assert_eq!(preamble_length(&[system]), None);
    }

    #[test]
    fn interrupted_generation_is_continued() {
        let prompt = [0, 1, 2, 3];
        let mut sequence = Scripted::new(&[4, 4, END], 9);
        let mut cache = PromptCache::default();
        let mut generate = |sequence: &mut Scripted, report: &mut Report<'_>| {
            cache
                .generate(
                    sequence,
                    &tokeniser(),
                    &prompt,
                    None,
                    9,
                    &mut greedy(),
                    report,
                )
                .unwrap()
        };
        // Within the prompt, then in the text, then not at all.
        let first = generate(&mut sequence, &mut |progress| match progress {
            Progress::Prompt { evaluated: 2, .. } => ControlFlow::Break(()),
            _ => ControlFlow::Continue(()),
        });
        assert_eq!(first.stop_reason, StopReason::Interrupted);
        assert_eq!((first.prompt_tokens, first.cached_tokens), (2, 0));
        assert_eq!(sequence.evaluated, prompt[..2]);
        let resets = sequence.resets;
        let second = generate(&mut sequence, &mut |progress| match progress {
            Progress::Text(_) => ControlFlow::Break(()),
            _ => ControlFlow::Continue(()),
        });
        assert_eq!(second.stop_reason, StopReason::Interrupted);
        assert_eq!((second.prompt_tokens, second.cached_tokens), (2, 2));
        assert_eq!((second.tokens, second.evaluated), (vec![4], 0));
        assert_eq!(sequence.evaluated, prompt);
        assert_eq!(sequence.resets, resets);
        // The logits of the last token are not retained, so that the same
        // prompt begins again without a saved state.
        let third = generate(&mut sequence, &mut |_| ControlFlow::Continue(()));
        assert_eq!(third.stop_reason, StopReason::EndOfGeneration);
        assert_eq!((third.prompt_tokens, third.cached_tokens), (4, 0));
        assert_eq!(sequence.resets, resets + 1);
    }
}
