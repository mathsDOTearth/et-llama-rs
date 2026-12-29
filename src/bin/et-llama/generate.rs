//! `et-llama generate`: text generation, `et-llama run`: an interactive chat,
//! and `et-llama serve`: an HTTP server.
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
use std::net::TcpListener;
use std::ops::ControlFlow;
use std::path::PathBuf;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use et_llama::chat::{ChatTemplate, ChatTemplateError, Message, Reasoning, Role};
use et_llama::device::{DeviceCapacity, DeviceModel, MatrixStorage, PartPlacement, divide_layers};
use et_llama::generation::{
    Conversation, Generation, GenerationError, Progress, Sequence, generate,
};
use et_llama::model::ModelConfig;
use et_llama::reference::{ReferenceModel, ReferenceSession, WeightRounding, greedy};
use et_llama::sampler::{Sampler, SamplerSettings};
use et_llama::server::{Defaults, ModelDescription, Server};
use et_llama::tokeniser::Tokeniser;
use et_llama::tools::Tools;
use et_llama::weights::ModelWeights;
use et_llm::decode::{
    DecodeOperator, KvCacheFormat, LaunchProfile, MatrixShape, MatvecPool, MatvecSplitPolicy,
    PhaseTotal,
};
use et_llm::decoder::{DecodeSchedule, StepPhaseTotal};
use et_soc1::transport::{IoctlTransport, Transport};
use et_soc1::{Device, LoadedKernel};

pub const USAGE: &str = "\
usage: et-llama generate <model.gguf> [options]
       et-llama run <model.gguf> [options]
       et-llama serve <model.gguf> [--listen <address>] [options]

Continues a prompt, on the device unless --cpu is given, by the most probable
tokens unless --temperature is given.

With et-llama run <model.gguf> [options], holds a conversation instead: each
line of standard input is a message, set out by the chat template of the model
as with --chat. The answers are then limited only by the context, by default
4096 tokens or that of the model. --prompt, --parse-special, --show-tokens,
--compare and --phase-profile do not apply.

With et-llama serve <model.gguf> [options], answers requests over HTTP by the
API of Ollama (/api/chat, /api/generate, /api/tags, /api/show, /api/ps,
/api/pull and /api/version). The options for run apply, as defaults for what a request does
not state; the context is fixed when the server starts. There is no
authentication.

options:
  --prompt <text>     text to continue (default: empty, starting from the
                      beginning-of-sequence token)
  --tokens <count>    largest number of tokens to generate (default: 128);
                      0 evaluates the prompt only
  --context <tokens>  key/value cache capacity (default: prompt and tokens,
                      within the model's context length)
  --parse-special     recognise control tokens, such as <|im_start|>, in the prompt
  --chat              answer --prompt as the message of a user, set out by the
                      chat template of the model; only the answer is printed
  --system <text>     with --chat or run, the system message that precedes the prompt
  --reasoning <off|on|level>
                      with --chat or run, whether the model is to reason before it
                      answers, or a level that its template names, for Qwen 4
                      low, high or xhigh (default: that of the template)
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

sampling options:
  --temperature <t>   draw each token at random, its logits divided by <t>
                      (default: 0, the most probable token)
  --top-k <count>     draw from the <count> most probable tokens (default: 0,
                      every token)
  --top-p <p>         draw from the most probable tokens whose probabilities
                      reach <p> in total (default: 1, every token)
  --seed <number>     seed of the draws, with which a text can be reproduced
                      (default: taken from the clock and printed)
  --repetition-penalty <factor>
                      divide the positive logits of recent tokens by
                      <factor>, and multiply the negative (default: 1, none)
  --presence-penalty <amount>
                      subtract <amount> from the logits of recent tokens
                      (default: 0, none)
  --penalty-window <tokens>
                      number of latest tokens, the prompt included, that the
                      penalties regard as recent (default: 64)

device options:
  --kernel <path>     the decode-rs image of et-llm-k-rs (default: the
                      environment variable ET_LLAMA_DECODE_KERNEL)
  --device <index>[,<index>...]
                      device to use (default: 0); several devices, such as
                      0,1, each hold some of the layers of the model, which
                      need then not fit the memory of one
  --layers <count>[,<count>...]
                      number of layers on each device, in the order of
                      --device (default: a division that fits the memory of
                      each device and has the least weight on the fullest)
  --shires <count>    shires of each device on which each operator runs
                      (default: every shire from 0 upwards)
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
  --advance-prefetch <bytes>
                      have each worker request this many bytes of its weights
                      of a matrix-vector product into L2 during the operators
                      before it (default: 0, none)
  --spread-items      deal the work of each matrix-vector product to one
                      Minion of every shire before a second of any
  --matvec-pool <percent>[x<chunks>]
                      leave this percentage of the mean load of a worker, at
                      most 90, to be claimed during each matrix-vector
                      product, in 1, 3 or 7 chunks per split (default: 0,
                      none; 1 chunk)
  --prompt-batch <tokens>
                      evaluate the prompt in steps of this many tokens, from
                      1 to 128 (default: 128), which share each reading of
                      the weights; --compare compares the logits of the last
                      step only
  --prediction-layer <path>
                      read the multi-token prediction layer of the model from
                      this GGUF file, which holds no other layer, and let it
                      propose tokens (Qwen 4)
  --draft <count>     greatest number of tokens that the prediction layer
                      proposes for each step of the generation (default: 3
                      with --prediction-layer, otherwise 0), below
                      --prompt-batch; the text is that which would be
                      generated without
  --draft-threshold <probability>
                      propose no further token for a step when the
                      probability that it and those before it are all
                      accepted, as the prediction layer computes it, is below
                      this value, from 0 (always propose --draft tokens) to 1
                      (default: 0.5)
  --draft-vocabulary <count>
                      propose only the first <count> tokens of the vocabulary,
                      which reads as many rows of the output projection
                      (default: 131072)
  --phase-profile     record the cycles of each phase of the token programs
                      and report them by operator and matrix shape, with
                      the bytes per cycle of each matrix-vector product
                      (not with --launches); steps of several tokens are not
                      recorded, so that --prompt-batch 1 is needed to include
                      the prompt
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

server options:
  --listen <address>  address and port of serve (default: 127.0.0.1:11434,
                      which only programmes on this computer can reach)
  --conversations <count>
                      number of conversations whose state is retained, so that
                      each is continued rather than evaluated again (default:
                      4); all but the present one are held in the memory of
                      the host

host options:
  --cpu               run the host reference implementation instead
  --f16-weights       round the reference's weights to f16, as the device
                      does with --f16-weights";

/// Number of tokens generated by default.
const DEFAULT_TOKEN_COUNT: usize = 128;

/// Context of an interactive chat unless `--context` is given, in tokens,
/// within that of the model.
const DEFAULT_CHAT_CONTEXT: usize = 4096;

/// Address of the server when `--listen` is absent: the port of Ollama, on
/// the loopback interface.
const DEFAULT_ADDRESS: &str = "127.0.0.1:11434";

/// Number of conversations of which the server retains the state when
/// `--conversations` is absent.
const DEFAULT_CONVERSATION_COUNT: usize = 4;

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

/// Number of prompt tokens evaluated in one step when `--prompt-batch` is
/// absent. On aifoundry3 the prompt takes fewer cycles per token in batches of
/// 128 than of 64 with Qwen3.5 0.8B (1.17M against 1.43M) and Qwen 4 (7.61M
/// against 8.32M), and more with Qwen2.5 0.5B (0.85M against 0.79M).
const DEFAULT_PROMPT_BATCH: usize = 128;

/// Greatest number of tokens proposed for a step when a prediction layer is
/// given.
const DEFAULT_DRAFT_LENGTH: usize = 3;

/// Probability of acceptance below which a proposal is withheld. Estimated from
/// the proposals for eight texts of Qwen 4 and the cycles of its steps, the
/// cycles per token vary by 2 % between 0.4 and 0.6.
const DEFAULT_DRAFT_THRESHOLD: f32 = 0.5;

/// Tokens of the vocabulary, from the first, that the prediction layer may
/// propose. In the vocabulary of Qwen 4, none of the tokens of English, Rust and
/// Python samples lies beyond them, and 2.5 % of those of a Chinese, 9 % of
/// a French and 13 % of a German sample.
const DEFAULT_DRAFT_VOCABULARY: usize = 131_072;

/// Environment variable naming the decode-rs image when `--kernel` is absent.
const KERNEL_VARIABLE: &str = "ET_LLAMA_DECODE_KERNEL";

/// Interval between the progress reports of the prompt evaluation. A prompt
/// evaluated in less time produces none.
const PROGRESS_INTERVAL: Duration = Duration::from_secs(10);

/// Number of disagreements between device and host listed by `--compare`.
const LISTED_DISAGREEMENTS: usize = 8;

/// The command to which the options belong.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Mode {
    /// Continues the prompt given as an option.
    Generate,
    /// Answers the messages read from standard input.
    Run,
    /// Answers requests over HTTP.
    Serve,
}

pub struct GenerateOptions {
    mode: Mode,
    listen_address: Option<String>,
    conversation_count: Option<usize>,
    model_path: PathBuf,
    on_host: bool,
    f16_weights: bool,
    kernel_path: Option<PathBuf>,
    /// The device of each part of the model.
    device_indices: Vec<u32>,
    /// The number of layers of each part; `None` to derive the division from
    /// the memory of the devices.
    layer_counts: Option<Vec<usize>>,
    shire_count: Option<u32>,
    compare: bool,
    launches: bool,
    prefetch_lead_bytes: Option<u32>,
    attention_prefetch_lead_bytes: Option<u32>,
    advance_prefetch_bytes: Option<u32>,
    spread_items: bool,
    matvec_pool: MatvecPool,
    prompt_batch: Option<usize>,
    prediction_path: Option<PathBuf>,
    draft_length: Option<usize>,
    draft_threshold: Option<f32>,
    draft_vocabulary: Option<usize>,
    phase_profile: bool,
    matvec_splits: Vec<(u32, u32, MatvecSplitPolicy)>,
    prompt: String,
    /// `None` for the default of the command.
    token_count: Option<usize>,
    context_length: Option<usize>,
    parse_special: bool,
    chat: bool,
    system: Option<String>,
    reasoning: Reasoning,
    show_tokens: bool,
    ignore_rope_factors: bool,
    cache_format: KvCacheFormat,
    sampler_settings: SamplerSettings,
    seed: Option<u64>,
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

/// Parses the comma-separated numbers `value` of `option`, described by `what`.
fn parse_list<T: std::str::FromStr>(
    option: &str,
    value: Option<&String>,
    what: &str,
) -> Result<Vec<T>, String> {
    let value = value.ok_or_else(|| format!("{option} requires a value"))?;
    value
        .split(',')
        .map(|item| item.trim().parse())
        .collect::<Result<_, _>>()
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

/// Parses the value of `--matvec-pool`, `<percent>` or `<percent>x<chunks>`.
fn parse_matvec_pool(value: &str) -> Result<MatvecPool, String> {
    let (percent, chunks) = value.split_once('x').unwrap_or((value, "1"));
    match (percent.trim().parse(), chunks.trim().parse()) {
        (Ok(percent @ 0..=90), Ok(chunks @ (1 | 3 | 7))) => Ok(MatvecPool { percent, chunks }),
        _ => Err(format!(
            "--matvec-pool {value:?} is not <percent> or <percent>x<chunks>, with a \
             percentage of at most 90 and 1, 3 or 7 chunks"
        )),
    }
}

/// Parses the arguments that follow the command name, that of `mode`.
pub fn parse_arguments(arguments: &[String], mode: Mode) -> Result<GenerateOptions, String> {
    let mut remaining = arguments.iter();
    let mut options = GenerateOptions {
        mode,
        listen_address: None,
        conversation_count: None,
        model_path: PathBuf::new(),
        on_host: false,
        f16_weights: false,
        kernel_path: None,
        device_indices: vec![0],
        layer_counts: None,
        shire_count: None,
        compare: false,
        launches: false,
        prefetch_lead_bytes: None,
        attention_prefetch_lead_bytes: None,
        advance_prefetch_bytes: None,
        spread_items: false,
        matvec_pool: MatvecPool::NONE,
        prompt_batch: None,
        prediction_path: None,
        draft_length: None,
        draft_threshold: None,
        draft_vocabulary: None,
        phase_profile: false,
        matvec_splits: Vec::new(),
        prompt: String::new(),
        token_count: None,
        context_length: None,
        parse_special: false,
        chat: mode != Mode::Generate,
        system: None,
        reasoning: Reasoning::TemplateDefault,
        show_tokens: false,
        ignore_rope_factors: false,
        cache_format: KvCacheFormat::F16,
        sampler_settings: SamplerSettings::default(),
        seed: None,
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
                options.device_indices = parse_list(
                    "--device",
                    remaining.next(),
                    "a device index, or several separated by commas",
                )?;
            }
            "--layers" => {
                options.layer_counts = Some(parse_list(
                    "--layers",
                    remaining.next(),
                    "a number of layers, or several separated by commas",
                )?);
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
            "--advance-prefetch" => {
                options.advance_prefetch_bytes = Some(parse_number(
                    "--advance-prefetch",
                    remaining.next(),
                    "a number of bytes",
                )?);
            }
            "--prompt-batch" => {
                options.prompt_batch = Some(parse_number(
                    "--prompt-batch",
                    remaining.next(),
                    "a number of tokens",
                )?);
            }
            "--prediction-layer" => {
                options.prediction_path = Some(PathBuf::from(
                    remaining
                        .next()
                        .ok_or("--prediction-layer requires a value")?,
                ));
            }
            "--draft" => {
                options.draft_length = Some(parse_number(
                    "--draft",
                    remaining.next(),
                    "a number of tokens",
                )?);
            }
            "--draft-vocabulary" => {
                let count: usize =
                    parse_number("--draft-vocabulary", remaining.next(), "a number of tokens")?;
                if count == 0 {
                    return Err("--draft-vocabulary must be at least 1".into());
                }
                options.draft_vocabulary = Some(count);
            }
            "--draft-threshold" => {
                let threshold =
                    parse_number("--draft-threshold", remaining.next(), "a probability")?;
                if !(0.0..=1.0).contains(&threshold) {
                    return Err("--draft-threshold must be from 0 to 1".into());
                }
                options.draft_threshold = Some(threshold);
            }
            "--phase-profile" => options.phase_profile = true,
            "--spread-items" => options.spread_items = true,
            "--matvec-pool" => {
                options.matvec_pool =
                    parse_matvec_pool(remaining.next().ok_or("--matvec-pool requires a value")?)?;
            }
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
                options.token_count = Some(parse_number(
                    "--tokens",
                    remaining.next(),
                    "a number of tokens",
                )?);
            }
            "--context" => {
                options.context_length = Some(parse_number(
                    "--context",
                    remaining.next(),
                    "a number of tokens",
                )?);
            }
            "--listen" => {
                options.listen_address =
                    Some(remaining.next().ok_or("--listen requires a value")?.clone());
            }
            "--conversations" => {
                let count = parse_number(
                    "--conversations",
                    remaining.next(),
                    "a number of conversations",
                )?;
                if count == 0 {
                    return Err("--conversations must be at least 1".into());
                }
                options.conversation_count = Some(count);
            }
            "--parse-special" => options.parse_special = true,
            "--chat" => options.chat = true,
            "--system" => {
                options.system = Some(remaining.next().ok_or("--system requires a value")?.clone());
            }
            "--reasoning" => {
                options.reasoning = match remaining.next().map(String::as_str) {
                    Some("off") => Reasoning::Off,
                    Some("on") => Reasoning::On,
                    Some(level) => Reasoning::Level(level.to_owned()),
                    None => return Err("--reasoning requires a value".into()),
                };
            }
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
            "--temperature" => {
                options.sampler_settings.temperature =
                    parse_number("--temperature", remaining.next(), "a number")?;
            }
            "--top-k" => {
                options.sampler_settings.top_k =
                    parse_number("--top-k", remaining.next(), "a number of tokens")?;
            }
            "--top-p" => {
                options.sampler_settings.top_p =
                    parse_number("--top-p", remaining.next(), "a number")?;
            }
            "--repetition-penalty" => {
                options.sampler_settings.repetition_penalty =
                    parse_number("--repetition-penalty", remaining.next(), "a number")?;
            }
            "--presence-penalty" => {
                options.sampler_settings.presence_penalty =
                    parse_number("--presence-penalty", remaining.next(), "a number")?;
            }
            "--penalty-window" => {
                options.sampler_settings.penalty_window =
                    parse_number("--penalty-window", remaining.next(), "a number of tokens")?;
            }
            "--seed" => {
                options.seed = Some(parse_number("--seed", remaining.next(), "a whole number")?);
            }
            option if option.starts_with("--") => return Err(format!("unknown option {option}")),
            path if model_path.is_none() => model_path = Some(PathBuf::from(path)),
            extra => return Err(format!("unexpected argument {extra:?}")),
        }
    }
    options.model_path = model_path.ok_or("no model file given")?;
    // Reports settings outside their domain before the model is loaded.
    Sampler::new(options.sampler_settings, 0).map_err(|error| error.to_string())?;
    let settings = &options.sampler_settings;
    // A request to the server may give the temperature.
    if mode != Mode::Serve
        && settings.temperature == 0.0
        && (settings.top_k != 0 || settings.top_p != 1.0 || options.seed.is_some())
    {
        return Err("--top-k, --top-p and --seed require a --temperature above 0".into());
    }
    if options.mode != Mode::Generate {
        if !options.prompt.is_empty()
            || options.parse_special
            || options.show_tokens
            || options.compare
            || options.phase_profile
        {
            return Err(
                "--prompt, --parse-special, --show-tokens, --compare and --phase-profile apply \
                 to generate, not to run or serve"
                    .into(),
            );
        }
    } else if options.chat {
        if options.prompt.is_empty() {
            return Err("--chat requires a --prompt".into());
        }
    } else if options.system.is_some() || options.reasoning != Reasoning::TemplateDefault {
        return Err("--system and --reasoning require --chat".into());
    }
    if options.listen_address.is_some() && mode != Mode::Serve {
        return Err("--listen applies to serve".into());
    }
    if options.conversation_count.is_some() && mode != Mode::Serve {
        return Err("--conversations applies to serve".into());
    }
    if options.on_host {
        if options.compare
            || options.launches
            || options.prefetch_lead_bytes.is_some()
            || options.attention_prefetch_lead_bytes.is_some()
            || options.advance_prefetch_bytes.is_some()
            || options.spread_items
            || options.matvec_pool != MatvecPool::NONE
            || options.prompt_batch.is_some()
            || options.prediction_path.is_some()
            || options.draft_length.is_some()
            || options.draft_threshold.is_some()
            || options.draft_vocabulary.is_some()
            || options.phase_profile
            || !options.matvec_splits.is_empty()
            || options.kernel_path.is_some()
            || options.shire_count.is_some()
            || options.layer_counts.is_some()
        {
            return Err(
                "--compare, --launches, --prefetch-lead, --attention-prefetch-lead, \
                 --advance-prefetch, --spread-items, --matvec-pool, --prompt-batch, --prediction-layer, --draft, --draft-threshold, \
                 --draft-vocabulary, --phase-profile, --matvec-split, --kernel, --shires and --layers apply to the \
                 device, not --cpu"
                    .into(),
            );
        }
    } else {
        if let Some(layer_counts) = &options.layer_counts
            && layer_counts.len() != options.device_indices.len()
        {
            return Err(format!(
                "--layers gives {} numbers of layers for the {} devices of --device",
                layer_counts.len(),
                options.device_indices.len()
            ));
        }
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

/// A seed that differs between runs: the nanoseconds of the system clock.
fn clock_seed() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |elapsed| elapsed.as_nanos() as u64)
}

fn rate(tokens: usize, seconds: f64) -> f64 {
    if seconds > 0.0 {
        tokens as f64 / seconds
    } else {
        0.0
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
    /// The tokens of the present trial, which the host has not evaluated.
    trial: Vec<u32>,
    comparison: Comparison,
}

impl<Tr: Transport> Sequence for Lockstep<'_, Tr> {
    fn evaluate(&mut self, token: u32) -> Result<(), GenerationError> {
        Sequence::evaluate(&mut self.device, token)?;
        Sequence::evaluate(&mut self.host, token)
    }

    fn evaluate_with_logits(&mut self, token: u32) -> Result<&[f32], GenerationError> {
        let position = self.device.position();
        let device = Sequence::evaluate_with_logits(&mut self.device, token)?;
        let host = Sequence::evaluate_with_logits(&mut self.host, token)?;
        self.comparison.record(position, device, host);
        Ok(device)
    }

    fn batch_length(&self) -> usize {
        self.device.batch_length()
    }

    fn evaluate_batch(&mut self, tokens: &[u32]) -> Result<(), GenerationError> {
        self.device.evaluate_batch(tokens)?;
        Sequence::evaluate_batch(&mut self.host, tokens)
    }

    fn evaluate_batch_with_logits(&mut self, tokens: &[u32]) -> Result<&[f32], GenerationError> {
        let position = self.device.position() + tokens.len() - 1;
        let device = self.device.evaluate_batch_with_logits(tokens)?;
        let host = Sequence::evaluate_batch_with_logits(&mut self.host, tokens)?;
        self.comparison.record(position, device, host);
        Ok(device)
    }

    fn draft_length(&self) -> usize {
        self.device.draft_length()
    }

    fn draft(&mut self, next: u32, count: usize) -> Result<Vec<u32>, GenerationError> {
        Ok(self.device.draft(next, count)?)
    }

    fn evaluate_trial(&mut self, tokens: &[u32]) -> Result<(), GenerationError> {
        self.trial = tokens.to_vec();
        self.device.evaluate_trial(tokens)?;
        Ok(())
    }

    fn trial_logits(&self, index: usize) -> &[f32] {
        self.device.trial_logits(index)
    }

    // The host, which cannot withdraw a token, evaluates those that remain.
    fn end_trial(&mut self, withdrawn: usize) -> Result<(), GenerationError> {
        self.trial.truncate(self.trial.len() - withdrawn);
        let position = self.host.position();
        for (index, &token) in self.trial.iter().enumerate() {
            let host = Sequence::evaluate_with_logits(&mut self.host, token)?;
            let device = self.device.trial_logits(index);
            self.comparison.record(position + index, device, host);
        }
        self.device.withdraw(withdrawn);
        Ok(())
    }

    fn position(&self) -> usize {
        self.device.position()
    }

    fn capacity(&self) -> usize {
        self.device.capacity()
    }

    fn reset(&mut self) {
        self.device.reset();
        self.host.reset();
    }

    fn save(&mut self) -> Result<(), GenerationError> {
        self.host.save();
        Ok(self.device.save()?)
    }

    fn saved_position(&self) -> Option<usize> {
        self.device.saved_position()
    }

    fn restore(&mut self) -> Result<(), GenerationError> {
        self.host.restore();
        Ok(self.device.restore()?)
    }

    fn select_sequence(&mut self, index: usize) -> Result<(), GenerationError> {
        self.host.select_sequence(index);
        Ok(self.device.select_sequence(index)?)
    }

    fn copy_sequence_to(&mut self, index: usize) -> Result<(), GenerationError> {
        self.host.copy_sequence_to(index);
        Ok(self.device.copy_sequence_to(index)?)
    }

    fn copy_sequence_from(&mut self, index: usize) -> Result<(), GenerationError> {
        self.host.copy_sequence_from(index);
        Ok(self.device.copy_sequence_from(index)?)
    }

    fn discard_sequence(&mut self, index: usize) {
        self.host.discard_sequence(index);
        self.device.discard_sequence(index);
    }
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

/// Writes generated text to standard output and the progress of the prompt to
/// standard error.
struct Terminal<'a> {
    prompt_progress: Option<PromptProgress>,
    /// Text written once the prompt has been evaluated, so that the progress
    /// reports do not interrupt the text on a terminal.
    prompt: &'a str,
}

impl<'a> Terminal<'a> {
    fn new(prompt: &'a str) -> Self {
        Self {
            prompt_progress: None,
            prompt,
        }
    }

    fn report(&mut self, progress: Progress<'_>) -> ControlFlow<()> {
        match progress {
            Progress::Prompt {
                evaluated,
                total,
                elapsed,
            } => {
                let prompt_progress = self
                    .prompt_progress
                    .get_or_insert_with(|| PromptProgress::new(total));
                if let Some(report) = prompt_progress.report(evaluated, elapsed) {
                    eprintln!("{report}");
                }
            }
            Progress::PromptEvaluated => write_text(self.prompt),
            Progress::Text(text) => write_text(text),
        }
        ControlFlow::Continue(())
    }
}

fn write_text(text: &str) {
    let mut stdout = std::io::stdout().lock();
    let _ = write!(stdout, "{text}");
    let _ = stdout.flush();
}

/// Continues the prompt of `options`, whose tokens are `prompt_tokens`.
fn continue_prompt(
    sequence: &mut dyn Sequence,
    tokeniser: &Tokeniser,
    options: &GenerateOptions,
    prompt_tokens: &[u32],
    sampler: &mut Sampler,
) -> Result<Generation, String> {
    let mut terminal = Terminal::new(if options.chat { "" } else { &options.prompt });
    let generation = generate(
        sequence,
        tokeniser,
        prompt_tokens,
        options.token_count.unwrap_or(DEFAULT_TOKEN_COUNT),
        options.prompt.is_empty(),
        sampler,
        &mut |progress| terminal.report(progress),
    )
    .map_err(|error| error.to_string())?;
    println!();
    report_timings(&generation);
    Ok(generation)
}

/// Answers each line of standard input as a message of the user, until its
/// end or `/bye`.
fn converse(
    sequence: &mut dyn Sequence,
    tokeniser: &Tokeniser,
    template: &ChatTemplate,
    options: &GenerateOptions,
    sampler: &mut Sampler,
) -> Result<(), String> {
    let mut conversation = Conversation::new(options.system.as_deref());
    eprintln!("/clear begins a new conversation, /bye ends the programme");
    let mut line = String::new();
    loop {
        eprint!(">>> ");
        line.clear();
        let length = std::io::stdin()
            .read_line(&mut line)
            .map_err(|error| format!("standard input: {error}"))?;
        if length == 0 {
            eprintln!();
            return Ok(());
        }
        match line.trim() {
            "" => continue,
            "/bye" => return Ok(()),
            "/clear" => conversation.clear(),
            command if command.starts_with('/') => {
                eprintln!("unknown command {command:?}: /clear and /bye are the commands");
            }
            message => {
                let mut terminal = Terminal::new("");
                let answer = conversation.answer(
                    message,
                    sequence,
                    tokeniser,
                    template,
                    &options.reasoning,
                    options.token_count.unwrap_or(usize::MAX),
                    sampler,
                    &mut |progress| terminal.report(progress),
                );
                match answer {
                    Ok(generation) => {
                        println!();
                        report_timings(&generation);
                    }
                    // The conversation is as before the message.
                    Err(error) => eprintln!("et-llama: {error}"),
                }
            }
        }
    }
}

/// Answers the requests that arrive at `listener`, until the programme is
/// ended.
fn serve(
    listener: &TcpListener,
    sequence: &mut dyn Sequence,
    model: &ReferenceModel,
    tokeniser: &Tokeniser,
    template: Option<&ChatTemplate>,
    options: &GenerateOptions,
) -> Result<(), String> {
    let mut description = ModelDescription::new(&options.model_path, model.weights().gguf())
        .map_err(|error| format!("{}: {error}", options.model_path.display()))?;
    description.is_on_device = !options.on_host;
    let address = listener.local_addr().map_err(|error| error.to_string())?;
    eprintln!(
        "serving {} at http://{address}, with a context of {} tokens",
        description.name,
        sequence.capacity()
    );
    if !address.ip().is_loopback() {
        eprintln!("the server has no authentication, and {address} can be reached by others");
    }
    let server = Server {
        description,
        tokeniser,
        template,
        defaults: Defaults {
            sampler_settings: options.sampler_settings,
            seed: options.seed,
            token_limit: options.token_count,
            system: options.system.clone(),
            reasoning: options.reasoning.clone(),
        },
        conversation_count: options
            .conversation_count
            .unwrap_or(DEFAULT_CONVERSATION_COUNT),
    };
    server
        .serve(listener, sequence, &mut |line| eprintln!("{line}"))
        .map_err(|error| error.to_string())
}

fn report_timings(generation: &Generation) {
    let prompt_seconds = generation.prompt_time.as_secs_f64();
    let generation_seconds = generation.generation_time.as_secs_f64();
    eprintln!(
        "prompt: {} tokens in {:.2} s ({:.1} tokens/s)",
        generation.prompt_tokens,
        prompt_seconds,
        rate(generation.prompt_tokens, prompt_seconds)
    );
    // The first generated token comes from the evaluation of the prompt's
    // last token, so the rate counts the evaluations of this phase.
    eprintln!(
        "generation: {} tokens, {} evaluated in {:.2} s ({:.1} tokens/s); stopped at {}",
        generation.tokens.len(),
        generation.evaluated,
        generation_seconds,
        rate(generation.evaluated, generation_seconds),
        generation.stop_reason
    );
    if generation.drafted > 0 {
        eprintln!(
            "proposals: {} of {} tokens accepted ({:.1}%), {} steps of the model for {} tokens",
            generation.accepted,
            generation.drafted,
            100.0 * generation.accepted as f64 / generation.drafted as f64,
            generation.evaluated - generation.accepted,
            generation.evaluated
        );
    }
}

/// An open device on which a part of the model is placed.
struct Card {
    index: u32,
    device: Device<IoctlTransport>,
    kernel: LoadedKernel,
    n_shires: u32,
    /// Number of parts that share the memory of the device.
    part_count: u64,
}

impl Card {
    /// Opens device `index` and loads the kernel `image`, to run on
    /// `shire_count` shires or, if none is given, on every shire from 0
    /// upwards.
    fn open(index: u32, image: &[u8], shire_count: Option<u32>) -> et_soc1::Result<Self> {
        let device = Device::open(index)?;
        let kernel = device.load_kernel(image)?;
        let n_shires = match shire_count {
            Some(count) => count,
            None => device.topology()?.shire_mask.trailing_ones().min(63),
        };
        Ok(Self {
            index,
            device,
            kernel,
            n_shires,
            part_count: 1,
        })
    }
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
fn report_phase_profile(phases: &[StepPhaseTotal]) {
    // Every step of one token runs the first phase of the program.
    let steps = phases.iter().map(|entry| entry.total.phases).max();
    let Some(steps) = steps.filter(|&steps| steps > 0) else {
        return;
    };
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
    let per_token = |value: u64| value as f64 / steps as f64;
    let total_cycles = groups
        .iter()
        .map(|group| group.total.cycles)
        .sum::<u64>()
        .max(1);
    eprintln!(
        "device: {:.0} phase cycles per token by operator and matrix in the {steps} \
         steps of one token ({} phases per program), each phase including the barrier that \
         follows it",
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
    // An address in use is reported before the model is loaded.
    let listener = (options.mode == Mode::Serve)
        .then(|| {
            let address = options.listen_address.as_deref().unwrap_or(DEFAULT_ADDRESS);
            TcpListener::bind(address).map_err(|error| format!("{address}: {error}"))
        })
        .transpose()?;
    let load_start = Instant::now();
    let mut weights = ModelWeights::open(&options.model_path)
        .map_err(|error| format!("{}: {error}", options.model_path.display()))?;
    if let Some(path) = &options.prediction_path {
        weights
            .add_prediction_layers(path)
            .map_err(|error| format!("{}: {error}", path.display()))?;
    }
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
    let chat_template = match ChatTemplate::from_gguf(weights.gguf(), &tokeniser) {
        _ if !options.chat => None,
        // The server then continues prompts only.
        Err(ChatTemplateError::Missing) if options.mode == Mode::Serve => None,
        template => Some(template.map_err(|error| error.to_string())?),
    };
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
    // A row without a token might be chosen, and could not be decoded.
    let token_count = tokeniser.vocabulary().len();
    if model.vocabulary_size() != token_count {
        return Err(format!(
            "the model predicts {} tokens and its tokeniser has {token_count}",
            model.vocabulary_size()
        ));
    }
    eprintln!(
        "loaded {} ({} layers, vocabulary {}) in {:.2} s",
        options.model_path.display(),
        model.config().layer_count,
        model.vocabulary_size(),
        load_start.elapsed().as_secs_f64()
    );

    let prompt_tokens = match &chat_template {
        // Each message is encoded when it is read.
        Some(_) if options.mode != Mode::Generate => Vec::new(),
        Some(template) => {
            let system = options.system.iter();
            let messages: Vec<Message> = system
                .map(|text| Message::new(Role::System, text))
                .chain([Message::new(Role::User, &options.prompt)])
                .collect();
            let rendered = template
                .render(&messages, &Tools::default(), &options.reasoning)
                .map_err(|error| error.to_string())?;
            template.encode(&rendered, &tokeniser)
        }
        None => tokeniser.encode(&options.prompt, true, options.parse_special),
    };
    if prompt_tokens.is_empty() && options.mode == Mode::Generate {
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
        if options.mode != Mode::Generate {
            return model_context.min(DEFAULT_CHAT_CONTEXT);
        }
        let token_count = options.token_count.unwrap_or(DEFAULT_TOKEN_COUNT);
        let requested = prompt_tokens.len().saturating_add(token_count);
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

    let seed = options.seed.unwrap_or_else(clock_seed);
    let mut sampler =
        Sampler::new(options.sampler_settings, seed).map_err(|error| error.to_string())?;
    if options.sampler_settings.temperature > 0.0 && options.mode != Mode::Serve {
        eprintln!("sampling with --seed {seed}");
    }

    if options.on_host {
        let mut session = model.session(capacity);
        if let Some(listener) = &listener {
            return serve(
                listener,
                &mut session,
                &model,
                &tokeniser,
                chat_template.as_ref(),
                options,
            );
        }
        if let (true, Some(template)) = (options.mode != Mode::Generate, &chat_template) {
            return converse(&mut session, &tokeniser, template, options, &mut sampler);
        }
        continue_prompt(
            &mut session,
            &tokeniser,
            options,
            &prompt_tokens,
            &mut sampler,
        )?;
        return Ok(());
    }

    let kernel_path = options
        .kernel_path
        .as_ref()
        .expect("parse_arguments requires a kernel path on the device");
    let image = std::fs::read(kernel_path)
        .map_err(|error| format!("{}: {error}", kernel_path.display()))?;
    // A device named twice is opened once and holds two parts.
    let mut cards: Vec<Card> = Vec::new();
    for &index in &options.device_indices {
        match cards.iter_mut().find(|card| card.index == index) {
            Some(card) => card.part_count += 1,
            None => cards.push(
                Card::open(index, &image, options.shire_count)
                    .map_err(|error| format!("device {index}: {error}"))?,
            ),
        }
    }
    let part_cards: Vec<&Card> = options
        .device_indices
        .iter()
        .filter_map(|&index| cards.iter().find(|card| card.index == index))
        .collect();
    // The clock is derived from cycles and time, to which every card adds.
    let boot_frequency_mhz = cards[0]
        .device
        .properties()
        .ok()
        .and_then(|properties| properties.minion_boot_freq);

    let upload_start = Instant::now();
    let device_capacity = DeviceCapacity {
        positions: capacity,
        batch_length: options.prompt_batch.unwrap_or(DEFAULT_PROMPT_BATCH),
        draft_length: options
            .draft_length
            .unwrap_or(match options.prediction_path {
                Some(_) => DEFAULT_DRAFT_LENGTH,
                None => 0,
            }),
        draft_vocabulary: options.draft_vocabulary.unwrap_or(DEFAULT_DRAFT_VOCABULARY),
    };
    let layer_counts = match &options.layer_counts {
        Some(counts) => counts.clone(),
        // One device is given every layer, and reports itself whether its
        // memory suffices.
        None if part_cards.len() == 1 => vec![model.layers().len()],
        None => {
            let available_bytes: Vec<u64> = part_cards
                .iter()
                .map(|card| card.device.dram_available() / card.part_count)
                .collect();
            divide_layers(&model, device_capacity, storage, &available_bytes)
                .map_err(|error| error.to_string())?
        }
    };
    let placements: Vec<PartPlacement<'_, _>> = part_cards
        .iter()
        .zip(&layer_counts)
        .map(|(card, &layer_count)| PartPlacement {
            device: &card.device,
            kernel: &card.kernel,
            n_shires: card.n_shires,
            layer_count,
        })
        .collect();
    let mut device_model = DeviceModel::upload_parts(&model, &placements, device_capacity, storage)
        .map_err(|error| error.to_string())?;
    if options.launches {
        device_model.set_schedule(DecodeSchedule::Launches);
    }
    device_model.set_draft_threshold(options.draft_threshold.unwrap_or(DEFAULT_DRAFT_THRESHOLD));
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
    device_model.set_advance_prefetch_bytes(options.advance_prefetch_bytes.unwrap_or(0));
    device_model.set_spread_matvec_items(options.spread_items);
    device_model
        .set_matvec_pool(options.matvec_pool)
        .map_err(|error| error.to_string())?;
    eprintln!(
        "uploaded {:.1} MB of weights ({:.1} MB quantised, the rest in f16 and f32) and \
         allocated {:.1} MB of {:?} cache and {:.1} MB of recurrent state on \
         {} in {:.2} s; {:?} schedule, prefetch \
         lead {} bytes (matrix-vector), {} bytes (attention), {} bytes in advance, items {}, \
         {} % of a load claimed in {} chunks; prompt batches of {} tokens, \
         {}",
        device_model.weight_bytes() as f64 / 1.0e6,
        device_model.quantised_bytes() as f64 / 1.0e6,
        device_model.cache_bytes() as f64 / 1.0e6,
        options.cache_format,
        device_model.recurrent_state_bytes() as f64 / 1.0e6,
        part_cards
            .iter()
            .map(|card| format!("device {} ({} shires)", card.index, card.n_shires))
            .collect::<Vec<_>>()
            .join(" and "),
        upload_start.elapsed().as_secs_f64(),
        device_model.schedule(),
        device_model.matvec_prefetch_lead_bytes(),
        device_model.attention_prefetch_lead_bytes(),
        device_model.advance_prefetch_bytes(),
        if device_model.spread_matvec_items() {
            "over all shires"
        } else {
            "on the first shires"
        },
        device_model.matvec_pool().percent,
        device_model.matvec_pool().chunks,
        device_model.batch_length(),
        match device_model.draft_length() {
            0 => "none proposed".to_string(),
            count => format!(
                "up to {count} proposed for a step, with a probability of at least {}",
                device_model.draft_threshold()
            ),
        }
    );
    if device_model.parts().len() > 1 {
        for (card, part) in part_cards.iter().zip(device_model.parts()) {
            let layers = part.layers();
            eprintln!(
                "  device {}: layers {} to {}, {:.1} MB of weights and {:.1} MB of state",
                card.index,
                layers.start,
                layers.end - 1,
                part.weight_bytes() as f64 / 1.0e6,
                part.state_bytes() as f64 / 1.0e6
            );
        }
    }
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

    if let Some(listener) = &listener {
        return serve(
            listener,
            &mut device_model,
            &model,
            &tokeniser,
            chat_template.as_ref(),
            options,
        );
    }
    if let (true, Some(template)) = (options.mode != Mode::Generate, &chat_template) {
        return converse(
            &mut device_model,
            &tokeniser,
            template,
            options,
            &mut sampler,
        );
    }
    if options.compare {
        let mut lockstep = Lockstep {
            device: device_model,
            host: model.session(capacity),
            trial: Vec::new(),
            comparison: Comparison::default(),
        };
        continue_prompt(
            &mut lockstep,
            &tokeniser,
            options,
            &prompt_tokens,
            &mut sampler,
        )?;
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
        let generation = continue_prompt(
            &mut device_model,
            &tokeniser,
            options,
            &prompt_tokens,
            &mut sampler,
        )?;
        report_profile(
            &device_model.profile().map_err(|error| error.to_string())?,
            device_model.position(),
            (generation.prompt_time + generation.generation_time).as_secs_f64(),
            boot_frequency_mhz,
        );
        if options.phase_profile {
            report_phase_profile(
                &device_model
                    .phase_profile()
                    .map_err(|error| error.to_string())?,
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

    fn parse(arguments: &[&str]) -> Result<GenerateOptions, String> {
        let arguments: Vec<String> = ["model.gguf", "--cpu"]
            .iter()
            .chain(arguments)
            .map(|&argument| argument.to_owned())
            .collect();
        parse_arguments(&arguments, Mode::Generate)
    }

    #[test]
    fn interactive_options_parse() {
        let parse = |arguments: &[&str]| {
            let arguments: Vec<String> = ["model.gguf", "--cpu"]
                .iter()
                .chain(arguments)
                .map(|&argument| argument.to_owned())
                .collect();
            parse_arguments(&arguments, Mode::Run)
        };
        let options = parse(&["--system", "Be brief.", "--reasoning", "off"]).unwrap();
        assert!(options.chat && options.mode == Mode::Run);
        assert_eq!(options.reasoning, Reasoning::Off);
        for rejected in [&["--prompt", "Hello"][..], &["--parse-special"]] {
            assert!(parse(rejected).is_err(), "{rejected:?}");
        }
    }

    #[test]
    fn devices_and_layers_parse() {
        let parse = |arguments: &[&str]| {
            let arguments: Vec<String> = ["model.gguf", "--prompt", "x", "--kernel", "decode-rs"]
                .iter()
                .chain(arguments)
                .map(|&argument| argument.to_owned())
                .collect();
            parse_arguments(&arguments, Mode::Generate)
        };
        let options = parse(&[]).unwrap();
        assert_eq!(
            (options.device_indices, options.layer_counts),
            (vec![0], None)
        );
        let options = parse(&["--device", "0,1", "--layers", "28,12"]).unwrap();
        assert_eq!(options.device_indices, [0, 1]);
        assert_eq!(options.layer_counts, Some(vec![28, 12]));
        for rejected in [
            &["--device", "0,"][..],
            &["--device", "0,1", "--layers", "40"],
            &["--layers", "20,20"],
            &["--cpu", "--layers", "40"],
        ] {
            assert!(parse(rejected).is_err(), "{rejected:?}");
        }
    }

    #[test]
    fn server_options_parse() {
        let parse = |arguments: &[&str], mode| {
            let arguments: Vec<String> = ["model.gguf", "--cpu"]
                .iter()
                .chain(arguments)
                .map(|&argument| argument.to_owned())
                .collect();
            parse_arguments(&arguments, mode)
        };
        let arguments = ["--listen", "127.0.0.1:0", "--top-k", "20"];
        let options = parse(&arguments, Mode::Serve).unwrap();
        assert_eq!(options.listen_address.as_deref(), Some("127.0.0.1:0"));
        assert_eq!(options.sampler_settings.top_k, 20);
        assert_eq!(options.conversation_count, None);
        assert!(parse(&["--listen", "127.0.0.1:0"], Mode::Run).is_err());
        let options = parse(&["--conversations", "2"], Mode::Serve).unwrap();
        assert_eq!(options.conversation_count, Some(2));
        assert!(parse(&["--conversations", "0"], Mode::Serve).is_err());
        assert!(parse(&["--conversations", "2"], Mode::Run).is_err());
        assert!(parse(&["--prompt", "Hello"], Mode::Serve).is_err());
    }

    #[test]
    fn chat_options_parse() {
        let options = parse(&["--chat", "--prompt", "Hello"]).unwrap();
        assert!(options.chat);
        assert_eq!(options.reasoning, Reasoning::TemplateDefault);
        for (value, reasoning) in [
            ("off", Reasoning::Off),
            ("on", Reasoning::On),
            ("low", Reasoning::Level("low".to_owned())),
        ] {
            let options = parse(&["--chat", "--prompt", "Hello", "--reasoning", value]).unwrap();
            assert_eq!(options.reasoning, reasoning);
        }
        let options = parse(&["--chat", "--prompt", "Hello", "--system", "Be brief."]).unwrap();
        assert_eq!(options.system.as_deref(), Some("Be brief."));
        for rejected in [
            &["--chat"][..],
            &["--prompt", "Hello", "--system", "Be brief."],
            &["--prompt", "Hello", "--reasoning", "off"],
        ] {
            assert!(parse(rejected).is_err(), "{rejected:?}");
        }
    }

    #[test]
    fn proposal_options_parse() {
        let parse_device = |arguments: &[&str]| {
            let common = ["model.gguf", "--prompt", "text", "--kernel", "decode-rs"];
            let arguments: Vec<String> = common
                .iter()
                .chain(arguments)
                .map(ToString::to_string)
                .collect();
            parse_arguments(&arguments, Mode::Generate)
        };
        let options = parse_device(&[]).unwrap();
        assert_eq!(options.draft_length, None);
        assert_eq!(options.draft_threshold, None);
        let options = parse_device(&["--draft", "2", "--draft-threshold", "0.25"]).unwrap();
        assert_eq!(options.draft_length, Some(2));
        assert_eq!(options.draft_threshold, Some(0.25));
        assert_eq!(options.draft_vocabulary, None);
        let options = parse_device(&["--draft-vocabulary", "65536"]).unwrap();
        assert_eq!(options.draft_vocabulary, Some(65536));
        assert!(parse_device(&["--draft-vocabulary", "0"]).is_err());
        for refused in ["1.5", "-0.1", "nan", "x"] {
            let error = parse_device(&["--draft-threshold", refused]).err();
            assert!(error.unwrap().contains("--draft-threshold"));
        }
        let error = parse_device(&["--cpu", "--draft-threshold", "0.5"]).err();
        assert!(error.unwrap().contains("--cpu"));
    }

    #[test]
    fn sampling_options_parse() {
        assert_eq!(
            parse(&[]).unwrap().sampler_settings,
            SamplerSettings::default()
        );
        let options = parse(&[
            "--temperature",
            "1.0",
            "--top-p",
            "0.95",
            "--top-k",
            "20",
            "--seed",
            "5",
        ])
        .unwrap();
        assert_eq!(options.seed, Some(5));
        assert_eq!(
            options.sampler_settings,
            SamplerSettings {
                temperature: 1.0,
                top_k: 20,
                top_p: 0.95,
                ..SamplerSettings::default()
            }
        );
        assert!(parse(&["--presence-penalty", "1"]).is_ok());
        for rejected in [
            &["--temperature", "-1"][..],
            &["--temperature", "x"],
            &["--temperature", "1", "--top-p", "0"],
            &["--top-k", "20"],
            &["--seed", "5"],
        ] {
            assert!(parse(rejected).is_err(), "{rejected:?}");
        }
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

    #[test]
    fn matvec_pools_are_parsed() {
        let pool = |percent, chunks| Ok(MatvecPool { percent, chunks });
        assert_eq!(parse_matvec_pool("25"), pool(25, 1));
        assert_eq!(parse_matvec_pool("40x3"), pool(40, 3));
        assert_eq!(parse_matvec_pool("0"), Ok(MatvecPool::NONE));
        for malformed in ["", "91", "25x2", "25x", "x3", "-1"] {
            assert!(parse_matvec_pool(malformed).is_err(), "{malformed}");
        }
    }
}
