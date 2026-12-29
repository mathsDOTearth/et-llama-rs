//! Choice of the next token from the logits of a model.
//!
//! The logits are first penalised for tokens that occurred recently, and
//! divided by the temperature. The candidates are then limited to the `top_k`
//! of largest logit, and of these to the smallest set whose probability
//! reaches `top_p`, from which one is drawn in proportion to its probability.
//! The temperature thus precedes the limits, as in the Transformers library
//! and Ollama; llama.cpp applies it after them, which differs only for
//! temperatures other than one.
//!
//! An answer may be restricted to a format ([`Sampler::constrain`]). The tokens
//! that it does not admit are then not candidates.
//!
//! A temperature of zero selects the token of largest logit, as
//! [`greedy`](crate::reference::greedy) does.

use std::cmp::Ordering;
use std::collections::VecDeque;
use std::fmt;

use crate::format::Constraint;

/// Number of latest tokens to which the penalties apply by default, as in
/// llama.cpp and Ollama.
pub const DEFAULT_PENALTY_WINDOW: usize = 64;

/// Number of choices examined one at a time before every token is examined for
/// its conformity to the format, which takes longer.
const EXAMINED_CHOICES: usize = 8;

/// Parameters of a [`Sampler`]. The default is greedy decoding without
/// penalties.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SamplerSettings {
    /// Divisor of the logits; zero selects the largest.
    pub temperature: f32,
    /// Number of candidates of largest logit retained; zero retains all.
    pub top_k: usize,
    /// Probability that the retained candidates must reach, of those that
    /// `top_k` leaves; one retains all.
    pub top_p: f32,
    /// Divisor of the positive logits, and factor of the negative ones, of
    /// the tokens within the penalty window; one has no effect.
    pub repetition_penalty: f32,
    /// Amount subtracted from the logits of the tokens within the penalty
    /// window, however often they occurred; zero has no effect.
    pub presence_penalty: f32,
    /// Number of latest tokens, those of the prompt included, that are
    /// penalised.
    pub penalty_window: usize,
}

impl Default for SamplerSettings {
    fn default() -> Self {
        Self {
            temperature: 0.0,
            top_k: 0,
            top_p: 1.0,
            repetition_penalty: 1.0,
            presence_penalty: 0.0,
            penalty_window: DEFAULT_PENALTY_WINDOW,
        }
    }
}

/// A sampler parameter outside its domain.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum SamplerError {
    /// The temperature is negative or not finite.
    Temperature(f32),
    /// `top_p` is not within (0, 1].
    TopP(f32),
    /// The repetition penalty is not positive and finite.
    RepetitionPenalty(f32),
    /// The presence penalty is not finite.
    PresencePenalty(f32),
}

impl fmt::Display for SamplerError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Temperature(value) => {
                write!(
                    formatter,
                    "the temperature {value} is not zero or positive and finite"
                )
            }
            Self::TopP(value) => write!(formatter, "top-p {value} is not within (0, 1]"),
            Self::RepetitionPenalty(value) => {
                write!(
                    formatter,
                    "the repetition penalty {value} is not positive and finite"
                )
            }
            Self::PresencePenalty(value) => {
                write!(formatter, "the presence penalty {value} is not finite")
            }
        }
    }
}

impl std::error::Error for SamplerError {}

/// The SplitMix64 generator, whose sequence depends on the seed alone, so
/// that a generated text can be reproduced.
#[derive(Clone, Debug)]
struct SplitMix64(u64);

impl SplitMix64 {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut mixed = self.0;
        mixed = (mixed ^ (mixed >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        mixed = (mixed ^ (mixed >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        mixed ^ (mixed >> 31)
    }

    /// A value uniform on [0, 1), of 53 random bits.
    fn uniform(&mut self) -> f64 {
        (self.next() >> 11) as f64 / (1_u64 << 53) as f64
    }
}

/// Chooses tokens according to [`SamplerSettings`], given the tokens of the
/// sequence so far.
#[derive(Clone, Debug)]
pub struct Sampler {
    settings: SamplerSettings,
    random: SplitMix64,
    /// The latest tokens, of which there are at most `penalty_window`.
    recent_tokens: VecDeque<u32>,
    constraint: Option<Constraint>,
}

impl Sampler {
    /// A sampler whose choices are determined by `settings`, `seed` and the
    /// sequence.
    pub fn new(settings: SamplerSettings, seed: u64) -> Result<Self, SamplerError> {
        if !(settings.temperature >= 0.0 && settings.temperature.is_finite()) {
            return Err(SamplerError::Temperature(settings.temperature));
        }
        if !(settings.top_p > 0.0 && settings.top_p <= 1.0) {
            return Err(SamplerError::TopP(settings.top_p));
        }
        if !(settings.repetition_penalty > 0.0 && settings.repetition_penalty.is_finite()) {
            return Err(SamplerError::RepetitionPenalty(settings.repetition_penalty));
        }
        if !settings.presence_penalty.is_finite() {
            return Err(SamplerError::PresencePenalty(settings.presence_penalty));
        }
        Ok(Self {
            settings,
            random: SplitMix64(seed),
            recent_tokens: VecDeque::new(),
            constraint: None,
        })
    }

    /// Restricts the tokens of one answer to those that `constraint` admits.
    pub fn constrain(&mut self, constraint: Constraint) {
        self.constraint = Some(constraint);
    }

    /// Forgets the tokens recorded, for a sequence that begins again. The
    /// random draws continue.
    pub fn forget(&mut self) {
        self.recent_tokens.clear();
    }

    /// Records `token` as the latest of the sequence. One that belongs to the
    /// answer is passed to [`accept_generated`](Self::accept_generated)
    /// instead.
    pub fn accept(&mut self, token: u32) {
        self.recent_tokens.push_back(token);
        while self.recent_tokens.len() > self.settings.penalty_window {
            self.recent_tokens.pop_front();
        }
    }

    /// Records `token`, chosen by [`sample`](Self::sample), as the latest of
    /// the sequence and of the answer.
    pub fn accept_generated(&mut self, token: u32) {
        self.accept(token);
        if let Some(constraint) = &mut self.constraint {
            constraint.follow(token);
        }
    }

    /// The next token given `logits`, which is not recorded: the caller
    /// passes it to [`accept_generated`](Self::accept_generated) if it extends
    /// the sequence.
    ///
    /// Logits that are NaN are never chosen. Of equal logits the earlier
    /// token takes precedence. Token 0 is returned if no logit is a number, but a
    /// token that ends the generation if the answer is restricted.
    pub fn sample(&mut self, logits: &[f32]) -> u32 {
        let mut candidates: Vec<(u32, f32)> = (0..).zip(logits.iter().copied()).collect();
        self.penalise(&mut candidates);
        candidates.retain(|(_, logit)| !logit.is_nan());
        // Taken for the duration of the choice, which alters the generator.
        let Some(constraint) = self.constraint.take() else {
            return self.choose(candidates).unwrap_or(0);
        };
        let token = self.choose_admitted(candidates, &constraint);
        self.constraint = Some(constraint);
        token
    }

    /// The choice among those of `candidates` that `constraint` admits. A
    /// choice that is not admitted is withdrawn from the candidates and another
    /// made.
    fn choose_admitted(&mut self, mut candidates: Vec<(u32, f32)>, constraint: &Constraint) -> u32 {
        if constraint.is_waiting() {
            return self.choose(candidates).unwrap_or(0);
        }
        for _ in 0..EXAMINED_CHOICES {
            match self.choose(candidates.clone()) {
                Some(token) if constraint.admits(token) => return token,
                Some(token) => candidates.retain(|&(other, _)| other != token),
                None => break,
            }
        }
        let count = candidates
            .iter()
            .map(|&(token, _)| token as usize + 1)
            .max();
        let admitted = constraint.admitted(count.unwrap_or(0));
        candidates.retain(|&(token, _)| admitted[token as usize]);
        self.choose(candidates)
            .or_else(|| constraint.end_of_generation())
            .unwrap_or(0)
    }

    /// The choice among `candidates`, whose logits are penalised and not NaN;
    /// `None` if there are none.
    fn choose(&mut self, mut candidates: Vec<(u32, f32)>) -> Option<u32> {
        if self.settings.temperature == 0.0 {
            return candidates
                .into_iter()
                .min_by(by_descending_logit)
                .map(|(token, _)| token);
        }

        let top_k = self.settings.top_k;
        if top_k > 0 && top_k < candidates.len() {
            candidates.select_nth_unstable_by(top_k - 1, by_descending_logit);
            candidates.truncate(top_k);
        }
        // The draw visits the candidates in this order, so that it does not
        // depend on the order in which the selection above leaves them.
        candidates.sort_unstable_by(by_descending_logit);
        let &(first_token, largest) = candidates.first()?;
        if largest.is_infinite() {
            return Some(first_token);
        }

        let temperature = f64::from(self.settings.temperature);
        let weights: Vec<f64> = candidates
            .iter()
            .map(|&(_, logit)| ((f64::from(logit) - f64::from(largest)) / temperature).exp())
            .collect();
        let limit = f64::from(self.settings.top_p) * weights.iter().sum::<f64>();
        let mut retained_weight = 0.0;
        let mut retained_count = 0;
        for weight in &weights {
            retained_weight += weight;
            retained_count += 1;
            if retained_weight >= limit {
                break;
            }
        }

        let mut remainder = self.random.uniform() * retained_weight;
        for (&(token, _), weight) in candidates.iter().zip(&weights).take(retained_count) {
            if remainder < *weight {
                return Some(token);
            }
            remainder -= weight;
        }
        // Reached only if rounding leaves a remainder after the last weight.
        Some(first_token)
    }

    /// Lowers the logits of the recent tokens, each once.
    fn penalise(&self, candidates: &mut [(u32, f32)]) {
        let SamplerSettings {
            repetition_penalty,
            presence_penalty,
            ..
        } = self.settings;
        if repetition_penalty == 1.0 && presence_penalty == 0.0 {
            return;
        }
        let mut tokens: Vec<u32> = self.recent_tokens.iter().copied().collect();
        tokens.sort_unstable();
        tokens.dedup();
        for token in tokens {
            if let Some((_, logit)) = candidates.get_mut(token as usize) {
                if *logit > 0.0 {
                    *logit /= repetition_penalty;
                } else {
                    *logit *= repetition_penalty;
                }
                *logit -= presence_penalty;
            }
        }
    }
}

/// Orders candidates by descending logit, and those of equal logit by token.
/// Neither logit is NaN.
fn by_descending_logit(left: &(u32, f32), right: &(u32, f32)) -> Ordering {
    right
        .1
        .partial_cmp(&left.1)
        .unwrap_or(Ordering::Equal)
        .then(left.0.cmp(&right.0))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::reference::greedy;

    fn sampler(settings: SamplerSettings) -> Sampler {
        Sampler::new(settings, 7).unwrap()
    }

    /// Relative frequencies of `count` tokens over many draws.
    fn frequencies(settings: SamplerSettings, logits: &[f32]) -> Vec<f64> {
        const DRAWS: usize = 40_000;
        let mut sampler = sampler(settings);
        let mut counts = vec![0_usize; logits.len()];
        for _ in 0..DRAWS {
            counts[sampler.sample(logits) as usize] += 1;
        }
        counts
            .iter()
            .map(|&count| count as f64 / DRAWS as f64)
            .collect()
    }

    fn assert_frequencies(actual: &[f64], expected: &[f64]) {
        for (actual, expected) in actual.iter().zip(expected) {
            // About five standard deviations of a frequency near one half.
            assert!(
                (actual - expected).abs() < 0.0125,
                "{actual} against {expected}"
            );
        }
    }

    #[test]
    fn default_settings_are_greedy() {
        let mut sampler = sampler(SamplerSettings::default());
        for logits in [
            vec![1.0, 3.0, 3.0, 2.0],
            vec![-2.0, -1.0],
            vec![0.0, f32::NEG_INFINITY, f32::INFINITY],
        ] {
            assert_eq!(sampler.sample(&logits), greedy(&logits));
        }
        assert_eq!(sampler.sample(&[f32::NAN, 1.0, 2.0]), 2);
        assert_eq!(sampler.sample(&[f32::NAN]), 0);
    }

    #[test]
    fn draws_in_proportion_to_probability() {
        let probabilities = [0.5_f32, 0.3, 0.15, 0.05];
        let logits = probabilities.map(f32::ln);
        let settings = SamplerSettings {
            temperature: 1.0,
            ..SamplerSettings::default()
        };
        assert_frequencies(&frequencies(settings, &logits), &[0.5, 0.3, 0.15, 0.05]);
        // At a temperature of one half the probabilities are squared.
        let sharpened = SamplerSettings {
            temperature: 0.5,
            ..settings
        };
        let total = 0.25 + 0.09 + 0.0225 + 0.0025;
        assert_frequencies(
            &frequencies(sharpened, &logits),
            &[0.25, 0.09, 0.0225, 0.0025].map(|square| square / total),
        );
    }

    #[test]
    fn limits_the_candidates() {
        // In an order that differs from that of the probabilities.
        let logits = [0.05_f32, 0.5, 0.15, 0.3].map(f32::ln);
        let settings = SamplerSettings {
            temperature: 1.0,
            ..SamplerSettings::default()
        };
        let two_largest = SamplerSettings {
            top_k: 2,
            ..settings
        };
        assert_frequencies(
            &frequencies(two_largest, &logits),
            &[0.0, 0.625, 0.0, 0.375],
        );
        // 0.5 and 0.3 fall short of 0.85, so the third is retained.
        let nucleus = SamplerSettings {
            top_p: 0.85,
            ..settings
        };
        assert_frequencies(
            &frequencies(nucleus, &logits),
            &[0.0, 0.5 / 0.95, 0.15 / 0.95, 0.3 / 0.95],
        );
        // Of the two largest, the first holds 0.625.
        let both = SamplerSettings {
            top_k: 2,
            top_p: 0.6,
            ..settings
        };
        assert_eq!(frequencies(both, &logits), [0.0, 1.0, 0.0, 0.0]);
        // The most probable token is retained however small top-p.
        let smallest = SamplerSettings {
            top_p: f32::MIN_POSITIVE,
            ..settings
        };
        assert_eq!(frequencies(smallest, &logits), [0.0, 1.0, 0.0, 0.0]);
        let one = SamplerSettings {
            top_k: 1,
            ..settings
        };
        assert_eq!(frequencies(one, &logits), [0.0, 1.0, 0.0, 0.0]);
    }

    #[test]
    fn excludes_logits_that_are_not_finite() {
        let settings = SamplerSettings {
            temperature: 1.0,
            ..SamplerSettings::default()
        };
        let mut sampler = sampler(settings);
        for _ in 0..100 {
            assert_eq!(sampler.sample(&[f32::NAN, 0.0, f32::NEG_INFINITY]), 1);
            assert_eq!(sampler.sample(&[0.0, f32::INFINITY, f32::NAN]), 1);
        }
        assert_eq!(sampler.sample(&[f32::NAN, f32::NAN]), 0);
        assert_eq!(sampler.sample(&[]), 0);
    }

    #[test]
    fn the_seed_determines_the_sequence() {
        let settings = SamplerSettings {
            temperature: 1.0,
            ..SamplerSettings::default()
        };
        let logits = [0.0; 1000];
        let draw = |seed| {
            let mut sampler = Sampler::new(settings, seed).unwrap();
            (0..16)
                .map(|_| sampler.sample(&logits))
                .collect::<Vec<u32>>()
        };
        assert_eq!(draw(1), draw(1));
        assert_ne!(draw(1), draw(2));
    }

    #[test]
    fn generates_the_reference_sequence() {
        // The first outputs of SplitMix64 for a seed of zero.
        let mut random = SplitMix64(0);
        assert_eq!(random.next(), 0xe220_a839_7b1d_cdaf);
        assert_eq!(random.next(), 0x6e78_9e6a_a1b9_65f4);
    }

    #[test]
    fn penalises_recent_tokens() {
        let mut repetition = sampler(SamplerSettings {
            repetition_penalty: 2.0,
            penalty_window: 2,
            ..SamplerSettings::default()
        });
        let logits = [4.0, 3.0, 1.0];
        assert_eq!(repetition.sample(&logits), 0);
        // Recorded twice, but penalised once: 2 exceeds 1.
        repetition.accept(0);
        repetition.accept(0);
        assert_eq!(repetition.sample(&logits), 1);
        assert_eq!(repetition.sample(&[4.0, 1.5, 1.0]), 0);
        // A negative logit is lowered too.
        assert_eq!(repetition.sample(&[-1.0, -1.5, -3.0]), 1);
        // Two later tokens displace it from the window.
        repetition.accept(2);
        repetition.accept(2);
        assert_eq!(repetition.sample(&logits), 0);

        let mut presence = sampler(SamplerSettings {
            presence_penalty: 1.5,
            ..SamplerSettings::default()
        });
        presence.accept(0);
        // A token beyond the logits is ignored.
        presence.accept(9);
        assert_eq!(presence.sample(&logits), 1);
        assert_eq!(presence.sample(&[4.0, 2.0, 1.0]), 0);
    }

    #[test]
    fn rejects_settings_outside_their_domain() {
        let default = SamplerSettings::default();
        for temperature in [-1.0, f32::NAN, f32::INFINITY] {
            let settings = SamplerSettings {
                temperature,
                ..default
            };
            assert!(matches!(
                Sampler::new(settings, 0),
                Err(SamplerError::Temperature(_))
            ));
        }
        for top_p in [0.0, 1.1, f32::NAN] {
            let settings = SamplerSettings { top_p, ..default };
            assert!(matches!(
                Sampler::new(settings, 0),
                Err(SamplerError::TopP(_))
            ));
        }
        for repetition_penalty in [0.0, -1.0, f32::NAN] {
            let settings = SamplerSettings {
                repetition_penalty,
                ..default
            };
            assert!(matches!(
                Sampler::new(settings, 0),
                Err(SamplerError::RepetitionPenalty(_))
            ));
        }
        let settings = SamplerSettings {
            presence_penalty: f32::NAN,
            ..default
        };
        assert!(matches!(
            Sampler::new(settings, 0),
            Err(SamplerError::PresencePenalty(_))
        ));
    }
}
