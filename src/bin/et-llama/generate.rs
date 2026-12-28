//! `et-llama generate`: greedy text generation.
//!
//! Generation runs on the device by default, through the `decode-rs` operators
//! of et-llm with f16 weights, or on the host through the f32 reference
//! implementation with `--cpu`. With `--compare` the device and the host
//! reference, its weights rounded to f16 as the device rounds them, evaluate
//! the same tokens in lock-step, and the agreement of their logits is
//! reported. The prompt is processed one token at a time, and its progress is
//! reported at intervals; the text is streamed to standard output, and
//! progress and timings are written to standard error.

use std::io::Write;
use std::path::PathBuf;
use std::time::{Duration, Instant};

use et_llama::device::{DeviceModel, MatrixStorage};
use et_llama::model::ModelConfig;
use et_llama::reference::{ReferenceModel, ReferenceSession, WeightRounding, greedy};
use et_llama::tokeniser::{Tokeniser, Utf8Stream};
use et_llama::weights::ModelWeights;
use et_llm::decode::{
    DecodeOperator, KvCacheFormat, LaunchProfile, MatrixShape, MatvecSplitPolicy, PhaseTotal,
};
use et_llm::decoder::{DecodeSchedule, StepPhaseTotal};
use et_soc1::Device;
use et_soc1::transport::Transport;

pub const USAGE: &str = "\
usage: et-llama generate <model.gguf> [options]

Continues a prompt by greedy decoding, on the device unless --cpu is given.

options:
  --prompt <text>     text to continue (default: empty, starting from the
                      beginning-of-sequence token)
  --tokens <count>    largest number of tokens to generate (default: 128);
                      0 evaluates the prompt only
  --context <tokens>  key/value cache capacity (default: prompt and tokens,
                      within the model's context length)
  --parse-special     recognise control tokens, such as <|im_start|>, in the prompt
  --show-tokens       print the prompt tokens to standard error
  --ignore-rope-factors
                      diagnostic: derive the rotary embedding without the
                      frequency factors of rope_freqs.weight (Llama 3), to
                      show whether a comparison is sensitive to them
  --kv-cache <f16|f32>
                      element format of the key/value cache (default: f16,
                      as in llama.cpp), on the device and in the host
                      reference, which rounds as the device does; f32
                      doubles the cache and the bytes that attention reads

device options:
  --kernel <path>     the decode-rs image of et-llm-k-rs (default: the
                      environment variable ET_LLAMA_DECODE_KERNEL)
  --device <index>    device to use (default: 0)
  --shires <count>    shires on which each operator runs (default: every
                      shire from 0 upwards)
  --compare           evaluate the host reference, with the weights held as
                      the device holds them, in lock-step and report the
                      agreement of the logits
  --launches          launch each operator separately instead of running
                      the operators of a token as one program
  --prefetch-lead <bytes>
                      prefetch the weights of each matrix-vector product
                      into L2 this many bytes ahead of their loads
                      (default: 512; 0 disables the prefetch)
  --attention-prefetch-lead <bytes>
                      prefetch the keys and values of each attention into
                      L2 this many bytes ahead of the key loads (default:
                      512; 0 disables the prefetch)
  --phase-profile     record the cycles of each phase of the token programs
                      and report them by operator and matrix shape, with
                      the bytes per cycle of each matrix-vector product
                      (not with --launches)
  --matvec-split <rows>x<cols>=<split>
                      divide the columns of every rows x cols matrix-vector
                      product as <split> gives, in place of et-llm's policy:
                      auto, unsplit, <columns> (every row group in splits of
                      that many columns) or last:<columns> (the row groups of
                      the full rounds of 32 per shire whole, those of the
                      last round in splits of that many columns); columns
                      are multiples of 256 for Q4_K and Q6_K, 32 for Q8_0
                      and 16 for f16. May be repeated for other shapes, for
                      example --matvec-split 28672x4096=last:1024 for the
                      gate and up projection of Llama 3.1 8B

  --f16-weights       convert every matrix to f16 on the device, rather than
                      keeping Q8_0, Q4_K and Q6_K matrices as stored

host options:
  --cpu               run the host reference implementation instead
  --f16-weights       round the reference's weights to f16, as the device
                      does with --f16-weights";

/// Number of tokens generated by default.
const DEFAULT_TOKEN_COUNT: usize = 128;

/// Lead, in bytes, of the rolling L2 prefetch of the matrix-vector weights
/// when `--prefetch-lead` is absent. On aifoundry3, with Qwen2.5 1.5B
/// Q4_K_M, leads of 256 to 1024 bytes take 0.986 to 0.987 of the cycles per
/// token without prefetch, and 2048 bytes 1.012.
const DEFAULT_PREFETCH_LEAD_BYTES: u32 = 512;

/// Lead, in bytes, of the L2 prefetch of the keys and values in attention
/// when `--attention-prefetch-lead` is absent. On aifoundry3, with Qwen2.5
/// 1.5B Q4_K_M, leads of 256 to 1024 bytes reduce the attention phases from
/// 1.56M to 0.82M cycles per token and the token to 0.940 of its cycles
/// without prefetch; 2048 bytes 0.941.
const DEFAULT_ATTENTION_PREFETCH_LEAD_BYTES: u32 = 512;

/// Environment variable naming the decode-rs image when `--kernel` is absent.
const KERNEL_VARIABLE: &str = "ET_LLAMA_DECODE_KERNEL";

/// Interval between the progress reports of the prompt evaluation. A prompt
/// evaluated in less time produces none.
const PROGRESS_INTERVAL: Duration = Duration::from_secs(10);

/// Number of disagreements between device and host listed by `--compare`.
const LISTED_DISAGREEMENTS: usize = 8;

pub struct GenerateOptions {
    model_path: PathBuf,
    on_host: bool,
    f16_weights: bool,
    kernel_path: Option<PathBuf>,
    device_index: u32,
    shire_count: Option<u32>,
    compare: bool,
    launches: bool,
    prefetch_lead_bytes: Option<u32>,
    attention_prefetch_lead_bytes: Option<u32>,
    phase_profile: bool,
    matvec_splits: Vec<(u32, u32, MatvecSplitPolicy)>,
    prompt: String,
    token_count: usize,
    context_length: Option<usize>,
    parse_special: bool,
    show_tokens: bool,
    ignore_rope_factors: bool,
    cache_format: KvCacheFormat,
}

fn parse_number<T: std::str::FromStr>(
    option: &str,
    value: Option<&String>,
    what: &str,
) -> Result<T, String> {
    let value = value.ok_or_else(|| format!("{option} requires a value"))?;
    value
        .parse()
        .map_err(|_| format!("{option} {value:?} is not {what}"))
}

/// Parses the value of `--matvec-split`, `<rows>x<cols>=<split>`, into the
/// shape and its policy.
fn parse_matvec_split(value: &str) -> Result<(u32, u32, MatvecSplitPolicy), String> {
    let malformed = || {
        format!(
            "--matvec-split {value:?} is not <rows>x<cols>=<split>, with <split> auto, \
             unsplit, <columns> or last:<columns>"
        )
    };
    let (shape, split) = value.split_once('=').ok_or_else(malformed)?;
    let (rows, cols) = shape.split_once('x').ok_or_else(malformed)?;
    let rows = rows.trim().parse().map_err(|_| malformed())?;
    let cols = cols.trim().parse().map_err(|_| malformed())?;
    let columns = |text: &str| -> Result<u32, String> {
        match text.parse() {
            Ok(columns) if columns > 0 => Ok(columns),
            _ => Err(malformed()),
        }
    };
    let policy = match split.trim() {
        "auto" => MatvecSplitPolicy::Auto,
        "unsplit" => MatvecSplitPolicy::Unsplit,
        split => match split.strip_prefix("last:") {
            Some(last) => MatvecSplitPolicy::LastRound(columns(last)?),
            None => MatvecSplitPolicy::Columns(columns(split)?),
        },
    };
    Ok((rows, cols, policy))
}

/// Parses the arguments that follow the command name.
pub fn parse_arguments(arguments: &[String]) -> Result<GenerateOptions, String> {
    let mut remaining = arguments.iter();
    let mut options = GenerateOptions {
        model_path: PathBuf::new(),
        on_host: false,
        f16_weights: false,
        kernel_path: None,
        device_index: 0,
        shire_count: None,
        compare: false,
        launches: false,
        prefetch_lead_bytes: None,
        attention_prefetch_lead_bytes: None,
        phase_profile: false,
        matvec_splits: Vec::new(),
        prompt: String::new(),
        token_count: DEFAULT_TOKEN_COUNT,
        context_length: None,
        parse_special: false,
        show_tokens: false,
        ignore_rope_factors: false,
        cache_format: KvCacheFormat::F16,
    };
    let mut model_path = None;
    while let Some(argument) = remaining.next() {
        match argument.as_str() {
            "--cpu" => options.on_host = true,
            "--f16-weights" => options.f16_weights = true,
            "--kernel" => {
                options.kernel_path = Some(PathBuf::from(
                    remaining.next().ok_or("--kernel requires a value")?,
                ));
            }
            "--device" => {
                options.device_index =
                    parse_number("--device", remaining.next(), "a device index")?;
            }
            "--shires" => {
                options.shire_count = Some(parse_number(
                    "--shires",
                    remaining.next(),
                    "a number of shires",
                )?);
            }
            "--compare" => options.compare = true,
            "--launches" => options.launches = true,
            "--prefetch-lead" => {
                options.prefetch_lead_bytes = Some(parse_number(
                    "--prefetch-lead",
                    remaining.next(),
                    "a number of bytes",
                )?);
            }
            "--attention-prefetch-lead" => {
                options.attention_prefetch_lead_bytes = Some(parse_number(
                    "--attention-prefetch-lead",
                    remaining.next(),
                    "a number of bytes",
                )?);
            }
            "--phase-profile" => options.phase_profile = true,
            "--matvec-split" => {
                let split =
                    parse_matvec_split(remaining.next().ok_or("--matvec-split requires a value")?)?;
                options
                    .matvec_splits
                    .retain(|&(rows, cols, _)| (rows, cols) != (split.0, split.1));
                options.matvec_splits.push(split);
            }
            "--prompt" => {
                options.prompt = remaining.next().ok_or("--prompt requires a value")?.clone();
            }
            "--tokens" => {
                options.token_count =
                    parse_number("--tokens", remaining.next(), "a number of tokens")?;
            }
            "--context" => {
                options.context_length = Some(parse_number(
                    "--context",
                    remaining.next(),
                    "a number of tokens",
                )?);
            }
            "--parse-special" => options.parse_special = true,
            "--show-tokens" => options.show_tokens = true,
            "--ignore-rope-factors" => options.ignore_rope_factors = true,
            "--kv-cache" => {
                options.cache_format = match remaining.next().map(String::as_str) {
                    Some("f32") => KvCacheFormat::F32,
                    Some("f16") => KvCacheFormat::F16,
                    Some(other) => return Err(format!("--kv-cache {other:?} is not f32 or f16")),
                    None => return Err("--kv-cache requires a value".into()),
                };
            }
            option if option.starts_with("--") => return Err(format!("unknown option {option}")),
            path if model_path.is_none() => model_path = Some(PathBuf::from(path)),
            extra => return Err(format!("unexpected argument {extra:?}")),
        }
    }
    options.model_path = model_path.ok_or("no model file given")?;
    if options.on_host {
        if options.compare
            || options.launches
            || options.prefetch_lead_bytes.is_some()
            || options.attention_prefetch_lead_bytes.is_some()
            || options.phase_profile
            || !options.matvec_splits.is_empty()
            || options.kernel_path.is_some()
            || options.shire_count.is_some()
        {
            return Err(
                "--compare, --launches, --prefetch-lead, --attention-prefetch-lead, \
                 --phase-profile, --matvec-split, --kernel and --shires apply to the device, \
                 not --cpu"
                    .into(),
            );
        }
    } else {
        if options.phase_profile && options.launches {
            return Err("--phase-profile records the phases of programs, not --launches".into());
        }
        if options.kernel_path.is_none() {
            options.kernel_path = std::env::var_os(KERNEL_VARIABLE).map(PathBuf::from);
        }
        if options.kernel_path.is_none() {
            return Err(format!(
                "generation on the device requires the decode-rs image: give --kernel or set \
                 {KERNEL_VARIABLE} (or use --cpu)"
            ));
        }
    }
    Ok(options)
}

fn rate(tokens: usize, seconds: f64) -> f64 {
    if seconds > 0.0 {
        tokens as f64 / seconds
    } else {
        0.0
    }
}

/// A sequence evaluated one token at a time, on the host or on the device.
trait Sequence {
    fn evaluate(&mut self, token: u32) -> Result<(), String>;
    fn evaluate_with_logits(&mut self, token: u32) -> Result<&[f32], String>;
    fn position(&self) -> usize;
    fn capacity(&self) -> usize;
}

impl Sequence for ReferenceSession<'_> {
    fn evaluate(&mut self, token: u32) -> Result<(), String> {
        ReferenceSession::evaluate(self, token).map_err(|error| error.to_string())
    }

    fn evaluate_with_logits(&mut self, token: u32) -> Result<&[f32], String> {
        ReferenceSession::evaluate_with_logits(self, token).map_err(|error| error.to_string())
    }

    fn position(&self) -> usize {
        ReferenceSession::position(self)
    }

    fn capacity(&self) -> usize {
        ReferenceSession::capacity(self)
    }
}

impl<Tr: Transport> Sequence for DeviceModel<'_, Tr> {
    fn evaluate(&mut self, token: u32) -> Result<(), String> {
        DeviceModel::evaluate(self, token).map_err(|error| error.to_string())
    }

    fn evaluate_with_logits(&mut self, token: u32) -> Result<&[f32], String> {
        DeviceModel::evaluate_with_logits(self, token).map_err(|error| error.to_string())
    }

    fn position(&self) -> usize {
        DeviceModel::position(self)
    }

    fn capacity(&self) -> usize {
        DeviceModel::capacity(self)
    }
}

/// One evaluation at which the device and the host chose different tokens.
struct Disagreement {
    /// Position of the evaluated token.
    position: usize,
    device_token: u32,
    host_token: u32,
    /// Host logit of its own choice less its logit of the device's choice.
    host_margin: f32,
}

/// Agreement of device and host logits over the evaluations compared.
#[derive(Default)]
struct Comparison {
    evaluations: usize,
    agreements: usize,
    largest_difference: f32,
    largest_logit: f32,
    disagreements: Vec<Disagreement>,
}

impl Comparison {
    fn record(&mut self, position: usize, device: &[f32], host: &[f32]) {
        self.evaluations += 1;
        for (&device_logit, &host_logit) in device.iter().zip(host) {
            // f32::max ignores a NaN operand, so a NaN difference is recorded
            // as infinite.
            let difference = (device_logit - host_logit).abs();
            self.largest_difference = if difference.is_nan() {
                f32::INFINITY
            } else {
                self.largest_difference.max(difference)
            };
            self.largest_logit = self.largest_logit.max(host_logit.abs());
        }
        let device_token = greedy(device);
        let host_token = greedy(host);
        if device_token == host_token {
            self.agreements += 1;
        } else {
            self.disagreements.push(Disagreement {
                position,
                device_token,
                host_token,
                host_margin: host[host_token as usize] - host[device_token as usize],
            });
        }
    }

    fn report(&self) {
        eprintln!(
            "compare: {} of {} greedy choices agree; largest logit difference {:.4} \
             (largest host logit magnitude {:.2})",
            self.agreements, self.evaluations, self.largest_difference, self.largest_logit
        );
        for disagreement in self.disagreements.iter().take(LISTED_DISAGREEMENTS) {
            eprintln!(
                "compare: position {}: device chose {}, host chose {} (host margin {:.4})",
                disagreement.position,
                disagreement.device_token,
                disagreement.host_token,
                disagreement.host_margin
            );
        }
        if self.disagreements.len() > LISTED_DISAGREEMENTS {
            eprintln!(
                "compare: {} further disagreements not listed",
                self.disagreements.len() - LISTED_DISAGREEMENTS
            );
        }
    }
}

/// The device and the f16-rounded host reference evaluating the same tokens.
/// The device's logits are returned, so that the device's choices drive the
/// sequence.
struct Lockstep<'a, Tr: Transport> {
    device: DeviceModel<'a, Tr>,
    host: ReferenceSession<'a>,
    comparison: Comparison,
}

impl<Tr: Transport> Sequence for Lockstep<'_, Tr> {
    fn evaluate(&mut self, token: u32) -> Result<(), String> {
        Sequence::evaluate(&mut self.device, token)?;
        Sequence::evaluate(&mut self.host, token)
    }

    fn evaluate_with_logits(&mut self, token: u32) -> Result<&[f32], String> {
        let position = self.device.position();
        let device = Sequence::evaluate_with_logits(&mut self.device, token)?;
        let host = Sequence::evaluate_with_logits(&mut self.host, token)?;
        self.comparison.record(position, device, host);
        Ok(device)
    }

    fn position(&self) -> usize {
        self.device.position()
    }

    fn capacity(&self) -> usize {
        self.device.capacity()
    }
}

/// Timings of the prompt and generation phases.
struct Timings {
    prompt_tokens: usize,
    prompt_seconds: f64,
    generated: usize,
    evaluated: usize,
    generation_seconds: f64,
    stop_reason: &'static str,
}

/// Progress of the prompt evaluation, due for report once per
/// [`PROGRESS_INTERVAL`].
struct PromptProgress {
    prompt_tokens: usize,
    next_report: Duration,
}

impl PromptProgress {
    fn new(prompt_tokens: usize) -> Self {
        Self {
            prompt_tokens,
            next_report: PROGRESS_INTERVAL,
        }
    }

    /// The report due after `evaluated` tokens in `elapsed`, if any. The
    /// remaining time assumes the mean rate so far.
    fn report(&mut self, evaluated: usize, elapsed: Duration) -> Option<String> {
        if elapsed < self.next_report || evaluated == 0 || evaluated >= self.prompt_tokens {
            return None;
        }
        self.next_report = elapsed + PROGRESS_INTERVAL;
        let seconds = elapsed.as_secs_f64();
        let remaining = seconds / evaluated as f64 * (self.prompt_tokens - evaluated) as f64;
        Some(format!(
            "prompt: {evaluated} of {} tokens in {seconds:.0} s ({:.1} tokens/s), about \
             {remaining:.0} s remaining",
            self.prompt_tokens,
            rate(evaluated, seconds)
        ))
    }
}

/// Evaluates the prompt and generates greedily, streaming the text. The
/// prompt is written to standard output once it has been evaluated, so that
/// the progress reports do not interrupt the text on a terminal.
fn generate(
    sequence: &mut dyn Sequence,
    tokeniser: &Tokeniser,
    options: &GenerateOptions,
    prompt_tokens: &[u32],
) -> Result<Timings, String> {
    let prompt_start = Instant::now();
    let (last_prompt_token, earlier_prompt_tokens) =
        prompt_tokens.split_last().expect("prompt is not empty");
    let mut progress = PromptProgress::new(prompt_tokens.len());
    for (index, &token) in earlier_prompt_tokens.iter().enumerate() {
        sequence.evaluate(token)?;
        if let Some(report) = progress.report(index + 1, prompt_start.elapsed()) {
            eprintln!("{report}");
        }
    }
    let mut next_token = greedy(sequence.evaluate_with_logits(*last_prompt_token)?);
    let prompt_seconds = prompt_start.elapsed().as_secs_f64();

    let mut stdout = std::io::stdout().lock();
    let _ = write!(stdout, "{}", options.prompt);
    let _ = stdout.flush();

    let generation_start = Instant::now();
    let mut stream = Utf8Stream::default();
    let mut generated = 0;
    let mut evaluated = 0;
    let mut strip_leading_space = options.prompt.is_empty() && tokeniser.adds_space_prefix();
    let stop_reason = loop {
        if options.token_count == 0 {
            break "token limit";
        }
        if tokeniser.vocabulary().is_end_of_generation(next_token) {
            break "end of generation token";
        }
        let mut piece = tokeniser.token_bytes(next_token, false);
        if strip_leading_space && !piece.is_empty() {
            if piece[0] == b' ' {
                piece.remove(0);
            }
            strip_leading_space = false;
        }
        let _ = write!(stdout, "{}", stream.push(&piece));
        let _ = stdout.flush();
        generated += 1;
        if generated == options.token_count {
            break "token limit";
        }
        if sequence.position() == sequence.capacity() {
            break "context full";
        }
        next_token = greedy(sequence.evaluate_with_logits(next_token)?);
        evaluated += 1;
    };
    let _ = writeln!(stdout, "{}", stream.finish());
    Ok(Timings {
        prompt_tokens: prompt_tokens.len(),
        prompt_seconds,
        generated,
        evaluated,
        generation_seconds: generation_start.elapsed().as_secs_f64(),
        stop_reason,
    })
}

fn report_timings(timings: &Timings) {
    eprintln!(
        "prompt: {} tokens in {:.2} s ({:.1} tokens/s)",
        timings.prompt_tokens,
        timings.prompt_seconds,
        rate(timings.prompt_tokens, timings.prompt_seconds)
    );
    // The first generated token comes from the evaluation of the prompt's
    // last token, so the rate counts the evaluations of this phase.
    eprintln!(
        "generation: {} tokens, {} evaluated in {:.2} s ({:.1} tokens/s); stopped at {}",
        timings.generated,
        timings.evaluated,
        timings.generation_seconds,
        rate(timings.evaluated, timings.generation_seconds),
        timings.stop_reason
    );
}

/// Reports the device cycles of each operator per evaluated token, as
/// launches and as program phases, and the clock frequency that the cycles
/// imply over the wall-clock time `seconds`.
fn report_profile(
    profile: &LaunchProfile,
    tokens: usize,
    seconds: f64,
    boot_frequency_mhz: Option<u32>,
) {
    if tokens == 0 {
        return;
    }
    let per_token = |value: u64| value as f64 / tokens as f64;
    let total_cycles = profile.cycles().max(1) as f64;
    eprintln!(
        "device: {:.0} launches and {:.0} cycles per token",
        per_token(profile.launches()),
        per_token(profile.cycles())
    );
    for &operator in DecodeOperator::ALL {
        let total = profile.total(operator);
        if total.launches == 0 {
            continue;
        }
        eprintln!(
            "  {:<12} {:>5.0} launches {:>11.0} cycles per token ({:>4.1}%)",
            operator.name(),
            per_token(total.launches),
            per_token(total.cycles),
            100.0 * total.cycles as f64 / total_cycles
        );
    }
    if profile.phases() > 0 {
        let phase_cycles = DecodeOperator::ALL
            .iter()
            .map(|&operator| profile.phase_total(operator).cycles)
            .sum::<u64>()
            .max(1) as f64;
        eprintln!(
            "device: {:.0} program phases and {:.0} phase cycles per token, each phase \
             including the barrier that follows it",
            per_token(profile.phases()),
            per_token(phase_cycles as u64)
        );
        for &operator in DecodeOperator::ALL {
            let total = profile.phase_total(operator);
            if total.phases == 0 {
                continue;
            }
            eprintln!(
                "  {:<12} {:>5.0} phases {:>13.0} cycles per token ({:>4.1}%)",
                operator.name(),
                per_token(total.phases),
                per_token(total.cycles),
                100.0 * total.cycles as f64 / phase_cycles
            );
        }
    }
    if seconds > 0.0 {
        eprintln!(
            "{}",
            clock_report(profile.cycles(), seconds, boot_frequency_mhz)
        );
    }
}

/// States the lower bound on the mean Minion clock given by `cycles` of
/// launches within `seconds` of wall-clock time. The launches do not overlap,
/// so their cycles cannot exceed the clock times the elapsed time. The
/// firmware varies the clock with power and temperature and reports only its
/// boot value, so the share of the time spent in launches is not known.
fn clock_report(cycles: u64, seconds: f64, boot_frequency_mhz: Option<u32>) -> String {
    let boot = boot_frequency_mhz
        .filter(|&frequency| frequency > 0)
        .map_or(String::new(), |frequency| {
            format!(" ({frequency} MHz at boot)")
        });
    format!(
        "device: {:.1}M cycles of launches in {seconds:.2} s, a mean Minion clock of at least \
         {:.0} MHz{boot}",
        cycles as f64 / 1.0e6,
        cycles as f64 / seconds / 1.0e6
    )
}

/// Totals of the phases of one operator and matrix shape.
struct PhaseGroup {
    operator: DecodeOperator,
    matrix: Option<MatrixShape>,
    /// Phase indices of the program with this operator and matrix.
    slots: usize,
    total: PhaseTotal,
}

/// Reports the cycles per evaluated token of the phases of the token
/// programs grouped by operator and matrix shape, in order of first
/// appearance in the program, and for each matrix-vector product the bytes
/// of weights read per cycle.
fn report_phase_profile(phases: &[StepPhaseTotal], tokens: usize) {
    if tokens == 0 || phases.is_empty() {
        return;
    }
    let mut groups: Vec<PhaseGroup> = Vec::new();
    for entry in phases.iter().filter(|entry| entry.total.phases > 0) {
        match groups
            .iter_mut()
            .find(|group| group.operator == entry.operator && group.matrix == entry.matrix)
        {
            Some(group) => {
                group.slots += 1;
                group.total.phases += entry.total.phases;
                group.total.cycles += entry.total.cycles;
            }
            None => groups.push(PhaseGroup {
                operator: entry.operator,
                matrix: entry.matrix,
                slots: 1,
                total: entry.total,
            }),
        }
    }
    let per_token = |value: u64| value as f64 / tokens as f64;
    let total_cycles = groups
        .iter()
        .map(|group| group.total.cycles)
        .sum::<u64>()
        .max(1);
    eprintln!(
        "device: {:.0} phase cycles per token by operator and matrix ({} phases per \
         program), each phase including the barrier that follows it",
        per_token(total_cycles),
        phases.len()
    );
    for group in &groups {
        let PhaseTotal { phases, cycles } = group.total;
        let matrix = group.matrix.map_or(String::new(), |matrix| {
            format!("{:?} {} x {}", matrix.format, matrix.rows, matrix.cols)
        });
        let rate = group.matrix.map_or(String::new(), |matrix| {
            format!(
                ", {:>6.1} MB {:>6.1} B/cycle",
                per_token(matrix.bytes() * phases) / 1.0e6,
                (matrix.bytes() * phases) as f64 / cycles.max(1) as f64
            )
        });
        eprintln!(
            "  {:<12} {matrix:<20} {:>4} slots {:>6.1} phases {:>11.0} cycles per token \
             ({:>4.1}%), {:>9.0} per phase{rate}",
            group.operator.name(),
            group.slots,
            per_token(phases),
            per_token(cycles),
            100.0 * cycles as f64 / total_cycles as f64,
            cycles as f64 / phases.max(1) as f64
        );
    }
}

pub fn run(options: &GenerateOptions) -> Result<(), String> {
    let load_start = Instant::now();
    let weights = ModelWeights::open(&options.model_path)
        .map_err(|error| format!("{}: {error}", options.model_path.display()))?;
    if !options.on_host {
        let config = ModelConfig::from_gguf(weights.gguf()).map_err(|error| error.to_string())?;
        if config.is_host_architecture() && !config.is_device_architecture() {
            return Err(format!(
                "the device does not evaluate the architecture {}; the host reference does, \
                 with --cpu",
                config.architecture
            ));
        }
    }
    let tokeniser = Tokeniser::from_gguf(weights.gguf()).map_err(|error| error.to_string())?;
    // The host reference rounds the weights as the device holds them when
    // it is compared with the device.
    let rounding = if options.f16_weights {
        WeightRounding::F16
    } else if options.compare {
        WeightRounding::F16ExceptQuantised
    } else {
        WeightRounding::Exact
    };
    let storage = if options.f16_weights {
        MatrixStorage::F16
    } else {
        MatrixStorage::QuantisedWherePossible
    };
    let model = ReferenceModel::load(weights)
        .map_err(|error| error.to_string())?
        .with_weight_rounding(rounding)
        .with_cache_format(options.cache_format)
        .with_rope_frequency_factors(!options.ignore_rope_factors)
        .map_err(|error| error.to_string())?;
    if options.ignore_rope_factors {
        eprintln!("rotary embedding without the frequency factors of rope_freqs.weight");
    }
    eprintln!(
        "loaded {} ({} layers, vocabulary {}) in {:.2} s",
        options.model_path.display(),
        model.config().layer_count,
        model.vocabulary_size(),
        load_start.elapsed().as_secs_f64()
    );

    let prompt_tokens = tokeniser.encode(&options.prompt, true, options.parse_special);
    if prompt_tokens.is_empty() {
        return Err(
            "the prompt encodes to no tokens (the model adds no beginning-of-sequence token); \
             give --prompt"
                .to_owned(),
        );
    }
    if options.show_tokens {
        eprintln!("prompt tokens {prompt_tokens:?}");
    }
    let model_context = model.config().context_length as usize;
    let capacity = options.context_length.unwrap_or_else(|| {
        let requested = prompt_tokens.len() + options.token_count;
        if requested > model_context {
            eprintln!(
                "context limited to {model_context} tokens, of the {requested} of the prompt \
                 and --tokens"
            );
        }
        requested.min(model_context)
    });
    if prompt_tokens.len() > capacity {
        return Err(format!(
            "the prompt of {} tokens exceeds the context of {capacity}",
            prompt_tokens.len()
        ));
    }

    if options.on_host {
        let mut session = model.session(capacity);
        let timings = generate(&mut session, &tokeniser, options, &prompt_tokens)?;
        report_timings(&timings);
        return Ok(());
    }

    let kernel_path = options
        .kernel_path
        .as_ref()
        .expect("parse_arguments requires a kernel path on the device");
    let device = Device::open(options.device_index)
        .map_err(|error| format!("device {}: {error}", options.device_index))?;
    let image = std::fs::read(kernel_path)
        .map_err(|error| format!("{}: {error}", kernel_path.display()))?;
    let kernel = device
        .load_kernel(&image)
        .map_err(|error| format!("{}: {error}", kernel_path.display()))?;
    let n_shires = match options.shire_count {
        Some(count) => count,
        None => {
            let topology = device.topology().map_err(|error| error.to_string())?;
            topology.shire_mask.trailing_ones().min(63)
        }
    };
    let boot_frequency_mhz = device
        .properties()
        .ok()
        .and_then(|properties| properties.minion_boot_freq);

    let upload_start = Instant::now();
    let mut device_model =
        DeviceModel::upload(&model, &device, &kernel, n_shires, capacity, storage)
            .map_err(|error| error.to_string())?;
    if options.launches {
        device_model.set_schedule(DecodeSchedule::Launches);
    }
    device_model.set_matvec_prefetch_lead_bytes(
        options
            .prefetch_lead_bytes
            .unwrap_or(DEFAULT_PREFETCH_LEAD_BYTES),
    );
    device_model.set_attention_prefetch_lead_bytes(
        options
            .attention_prefetch_lead_bytes
            .unwrap_or(DEFAULT_ATTENTION_PREFETCH_LEAD_BYTES),
    );
    eprintln!(
        "uploaded {:.1} MB of weights ({:.1} MB quantised, the rest in f16 and f32) and \
         allocated {:.1} MB of {:?} cache and {:.1} MB of recurrent state on \
         device {} ({n_shires} shires) in {:.2} s; {:?} schedule, prefetch \
         lead {} bytes (matrix-vector), {} bytes (attention)",
        device_model.weight_bytes() as f64 / 1.0e6,
        device_model.quantised_bytes() as f64 / 1.0e6,
        device_model.cache_bytes() as f64 / 1.0e6,
        options.cache_format,
        device_model.recurrent_state_bytes() as f64 / 1.0e6,
        options.device_index,
        upload_start.elapsed().as_secs_f64(),
        device_model.schedule(),
        device_model.matvec_prefetch_lead_bytes(),
        device_model.attention_prefetch_lead_bytes()
    );
    if device_model.indexer_state_bytes() > 0 {
        eprintln!(
            "sparse attention: {:.1} MB of indexer keys",
            device_model.indexer_state_bytes() as f64 / 1.0e6
        );
    }
    for &(rows, cols, policy) in &options.matvec_splits {
        device_model.set_matvec_split_override(rows, cols, Some(policy));
        eprintln!("matrix-vector products of {rows} x {cols}: split {policy:?}");
    }
    device_model.set_phase_profile(options.phase_profile);
    device_model
        .clear_profile()
        .map_err(|error| error.to_string())?;

    if options.compare {
        let mut lockstep = Lockstep {
            device: device_model,
            host: model.session(capacity),
            comparison: Comparison::default(),
        };
        let timings = generate(&mut lockstep, &tokeniser, options, &prompt_tokens)?;
        report_timings(&timings);
        lockstep.comparison.report();
        let margin = lockstep.host.smallest_routing_margin();
        if margin.is_finite() {
            eprintln!(
                "compare: smallest margin between a chosen and an unchosen expert {margin:.2e} \
                 (router logits)"
            );
        }
        let margin = lockstep.host.smallest_selection_margin();
        if margin.is_finite() {
            eprintln!(
                "compare: smallest margin between a chosen and an unchosen block {margin:.2e} \
                 (indexer scores)"
            );
        }
    } else {
        let timings = generate(&mut device_model, &tokeniser, options, &prompt_tokens)?;
        report_timings(&timings);
        report_profile(
            &device_model.profile().map_err(|error| error.to_string())?,
            device_model.position(),
            timings.prompt_seconds + timings.generation_seconds,
            boot_frequency_mhz,
        );
        if options.phase_profile {
            report_phase_profile(
                &device_model
                    .phase_profile()
                    .map_err(|error| error.to_string())?,
                device_model.position(),
            );
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn prompt_progress_is_reported_once_per_interval() {
        let mut progress = PromptProgress::new(400);
        assert_eq!(progress.report(99, Duration::from_millis(9_900)), None);
        assert_eq!(
            progress.report(100, Duration::from_secs(10)).as_deref(),
            Some("prompt: 100 of 400 tokens in 10 s (10.0 tokens/s), about 30 s remaining")
        );
        assert_eq!(progress.report(101, Duration::from_millis(10_100)), None);
        assert_eq!(
            progress.report(200, Duration::from_secs(25)).as_deref(),
            Some("prompt: 200 of 400 tokens in 25 s (8.0 tokens/s), about 25 s remaining")
        );
        assert_eq!(progress.report(210, Duration::from_secs(34)), None);
        assert!(progress.report(220, Duration::from_secs(35)).is_some());
        assert_eq!(progress.report(400, Duration::from_secs(60)), None);
    }

    #[test]
    fn clock_report_bounds_the_mean_frequency() {
        assert_eq!(
            clock_report(4_567_600_000, 5.96, Some(600)),
            "device: 4567.6M cycles of launches in 5.96 s, a mean Minion clock of at least \
             766 MHz (600 MHz at boot)"
        );
        assert!(clock_report(600_000_000, 1.0, None).ends_with("at least 600 MHz"));
    }

    #[test]
    fn matvec_split_values_parse() {
        assert_eq!(
            parse_matvec_split("28672x4096=last:1024"),
            Ok((28672, 4096, MatvecSplitPolicy::LastRound(1024)))
        );
        assert_eq!(
            parse_matvec_split("17920x1536=768"),
            Ok((17920, 1536, MatvecSplitPolicy::Columns(768)))
        );
        assert_eq!(
            parse_matvec_split("4096x14336=unsplit"),
            Ok((4096, 14336, MatvecSplitPolicy::Unsplit))
        );
        assert_eq!(
            parse_matvec_split("4096x4096=auto"),
            Ok((4096, 4096, MatvecSplitPolicy::Auto))
        );
        for malformed in [
            "28672x4096",
            "28672=last:1024",
            "ax4096=auto",
            "1x1=last:0",
            "1x1=x",
        ] {
            assert!(parse_matvec_split(malformed).is_err(), "{malformed}");
        }
    }
}
