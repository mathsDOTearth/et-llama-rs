//! An HTTP server of one model, by the API of Ollama.
//!
//! `/api/chat` and `/api/generate` answer a conversation or a prompt, as a
//! stream of JSON objects, one to a line, or as one object; `/api/tags` and
//! `/api/ps` list the model, `/api/show` describes it, and `/api/version` gives
//! the version of this crate. `/api/pull`, by which clients obtain a model that
//! is not present, succeeds for the one served and downloads none.
//!
//! Requests to the model are served one after another, in the order of their
//! arrival; the others are answered meanwhile. The state of each of the
//! conversations used most recently is retained
//! ([`Server::conversation_count`]), so that a prompt that continues one of them
//! is evaluated only from where it departs, as far as [`PromptCaches`] permits.
//! The state after a system prompt and tools is retained as well, from which
//! other conversations of the same ones begin.
//! A client that closes the connection ends its generation.
//!
//! Tools may be offered to a model whose template sets them out; its calls of
//! them are returned apart from the text. An answer may be restricted to JSON or
//! to a schema of it ([`format`](mod@crate::format)). Images and the `context`
//! of `/api/generate` are refused. The capacity of the context is
//! that of the sequence, whatever `num_ctx` requests.
//!
//! There is no authentication: whoever can reach the address can use the
//! model. Requests that a browser makes for a web page of another site are
//! refused.

mod http;

use std::cell::OnceCell;
use std::io;
use std::net::{TcpListener, TcpStream};
use std::ops::ControlFlow;
use std::path::Path;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, mpsc};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use serde_json::{Map, Value, json};

use crate::chat::{
    AnswerPart, AnswerSplitter, ChatTemplate, Message, Reasoning, Role, overlap_length,
    sets_out_tools,
};
use crate::format::{AnswerFormat, Constraint, TokenTexts};
use crate::generation::{ChatPrompt, Generation, Progress, PromptCaches, Sequence, StopReason};
use crate::gguf::{GgufFile, MetadataValue};
use crate::sampler::{Sampler, SamplerSettings};
use crate::tokeniser::{TokenId, Tokeniser};
use crate::tools::{AnswerPiece, CallReader, ToolCall, Tools};
use http::{Refusal, Request};

/// Largest number of connections served or waiting at one time.
const CONNECTION_LIMIT: usize = 64;

/// Interval at which the connection is examined while a prompt is evaluated,
/// during which nothing is written to it.
const CONNECTION_CHECK_INTERVAL: Duration = Duration::from_millis(500);

/// Time until which the model is stated to remain loaded, which it does while
/// the server runs. Clients show a time so remote as none.
const LOADED_TIME: Duration = Duration::from_secs(200 * 365 * 86_400);

/// Fields of a request that are disregarded, and reported if given.
const DISREGARDED_FIELDS: [&str; 2] = ["logprobs", "top_logprobs"];

/// Options of a request that are applied. Others are reported and
/// disregarded.
const OPTIONS: [&str; 9] = [
    "temperature",
    "top_k",
    "top_p",
    "repeat_penalty",
    "presence_penalty",
    "repeat_last_n",
    "seed",
    "num_predict",
    "stop",
];

/// What the API states about the model.
#[derive(Clone, Debug)]
pub struct ModelDescription {
    /// The name by which requests refer to the model.
    pub name: String,
    /// Whether the weights are held by the device.
    pub is_on_device: bool,
    /// The capacity of the context, known once the model is served.
    context_length: usize,
    details: Value,
    metadata: Value,
    size: u64,
    modified: SystemTime,
    template: String,
}

impl ModelDescription {
    /// Describes the model at `path`, whose content is `file`. The name is
    /// that of the file, without its extension and the number of a part.
    ///
    /// # Errors
    ///
    /// A file whose attributes cannot be read.
    pub fn new(path: &Path, file: &GgufFile) -> io::Result<Self> {
        let modified = std::fs::metadata(path)?.modified()?;
        let mut size = 0;
        for part in file.part_paths(path).map_err(io::Error::other)? {
            size += std::fs::metadata(part)?.len();
        }
        let stem = path.file_stem().unwrap_or_default().to_string_lossy();
        let name = without_part_number(&stem).to_owned();
        let architecture = file.architecture().unwrap_or_default();
        let text = |key| {
            file.metadata(key)
                .and_then(MetadataValue::as_str)
                .unwrap_or_default()
        };
        Ok(Self {
            details: json!({
                "parent_model": "",
                "format": "gguf",
                "family": architecture,
                "families": [architecture],
                "parameter_size": text("general.size_label"),
                "quantization_level": quantisation_of(&name),
            }),
            metadata: scalar_metadata(file),
            template: text("tokenizer.chat_template").to_owned(),
            is_on_device: true,
            context_length: 0,
            name,
            size,
            modified,
        })
    }

    /// Whether `requested` is the name of this model, to which the tag
    /// `latest` may be added.
    fn is_named(&self, requested: &str) -> bool {
        let requested = requested.strip_suffix(":latest").unwrap_or(requested);
        requested.eq_ignore_ascii_case(&self.name)
    }

    fn tags(&self) -> Value {
        json!({"models": [{
            "name": self.name,
            "model": self.name,
            "modified_at": timestamp(self.modified),
            "size": self.size,
            // Not computed, since that would read the whole file. Clients
            // expect 64 digits.
            "digest": "0".repeat(64),
            "details": self.details,
        }]})
    }

    /// The models loaded, of which there is one.
    fn processes(&self) -> Value {
        json!({"models": [{
            "name": self.name,
            "model": self.name,
            "size": self.size,
            "digest": "0".repeat(64),
            "details": self.details,
            "expires_at": timestamp(SystemTime::now() + LOADED_TIME),
            "size_vram": if self.is_on_device { self.size } else { 0 },
            "context_length": self.context_length,
        }]})
    }

    fn show(&self) -> Value {
        let mut capabilities = vec!["completion"];
        if self.template.contains("enable_thinking") {
            capabilities.push("thinking");
        }
        if sets_out_tools(&self.template) {
            capabilities.push("tools");
        }
        json!({
            "modelfile": "",
            "parameters": "",
            "template": self.template,
            "details": self.details,
            "model_info": self.metadata,
            "capabilities": capabilities,
            "modified_at": timestamp(self.modified),
        })
    }
}

/// `stem` without an ending such as `-00001-of-00003`.
fn without_part_number(stem: &str) -> &str {
    let is_number = |text: &str| text.len() == 5 && text.bytes().all(|byte| byte.is_ascii_digit());
    let without = || {
        let (rest, count) = stem.rsplit_once("-of-")?;
        let (name, number) = rest.rsplit_once('-')?;
        (is_number(count) && is_number(number)).then_some(name)
    };
    without().unwrap_or(stem)
}

/// The mixture of weight formats, such as Q4_K_M, with which `name` ends by
/// convention; the metadata state it only as a number.
fn quantisation_of(name: &str) -> String {
    let ending = name.rsplit(['-', '.']).next().unwrap_or_default();
    let ending = ending.to_ascii_uppercase();
    let is_format = ["Q", "IQ", "F", "BF"].iter().any(|prefix| {
        ending
            .strip_prefix(prefix)
            .is_some_and(|rest| rest.starts_with(|first: char| first.is_ascii_digit()))
    });
    if is_format { ending } else { String::new() }
}

/// The metadata of `file` but for arrays and the chat template.
fn scalar_metadata(file: &GgufFile) -> Value {
    let mut entries = Map::new();
    for (key, value) in &file.metadata {
        let value = if let Some(text) = value.as_str() {
            if key == "tokenizer.chat_template" {
                continue;
            }
            Value::from(text)
        } else if let Some(flag) = value.as_bool() {
            Value::from(flag)
        } else if let Some(number) = value.as_u64() {
            Value::from(number)
        } else if let Some(number) = value.as_f32() {
            Value::from(number)
        } else {
            continue;
        };
        entries.insert(key.to_owned(), value);
    }
    Value::Object(entries)
}

/// `time` by RFC 3339, in universal time.
fn timestamp(time: SystemTime) -> String {
    let elapsed = time.duration_since(UNIX_EPOCH).unwrap_or_default();
    let seconds = elapsed.as_secs();
    // The civil date from the day number, in years that begin in March, so
    // that a leap day is the last of its year.
    let days = seconds / 86_400 + 719_468;
    let era = days / 146_097;
    let day_of_era = days % 146_097;
    let year_of_era =
        (day_of_era - day_of_era / 1_460 + day_of_era / 36_524 - day_of_era / 146_096) / 365;
    let day_of_year = day_of_era - (365 * year_of_era + year_of_era / 4 - year_of_era / 100);
    let shifted_month = (5 * day_of_year + 2) / 153;
    let day = day_of_year - (153 * shifted_month + 2) / 5 + 1;
    let month = if shifted_month < 10 {
        shifted_month + 3
    } else {
        shifted_month - 9
    };
    let year = era * 400 + year_of_era + u64::from(month <= 2);
    format!(
        "{year:04}-{month:02}-{day:02}T{:02}:{:02}:{:02}.{:06}Z",
        seconds / 3_600 % 24,
        seconds / 60 % 60,
        seconds % 60,
        elapsed.subsec_micros()
    )
}

/// What applies where a request does not state otherwise.
#[derive(Clone, Debug, Default)]
pub struct Defaults {
    /// The choice of tokens.
    pub sampler_settings: SamplerSettings,
    /// The seed of the draws; `None` for one that differs between requests.
    pub seed: Option<u64>,
    /// Largest number of tokens generated; `None` for the context.
    pub token_limit: Option<usize>,
    /// The system message of a conversation that has none.
    pub system: Option<String>,
    /// Whether the model is to reason.
    pub reasoning: Reasoning,
}

/// A server of one model.
#[derive(Debug)]
pub struct Server<'a> {
    /// What the API states about the model.
    pub description: ModelDescription,
    /// The tokeniser of the model.
    pub tokeniser: &'a Tokeniser,
    /// The chat template of the model, without which `/api/chat` is refused
    /// and `/api/generate` continues the prompt itself.
    pub template: Option<&'a ChatTemplate>,
    /// What applies where a request does not state otherwise.
    pub defaults: Defaults,
    /// The number of conversations, at least one, whose state is retained.
    pub conversation_count: usize,
}

/// The path that a request to the model names.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Endpoint {
    Chat,
    Generate,
}

/// A request to the model, whose connection awaits the answer.
struct Job {
    endpoint: Endpoint,
    request: Request,
    connection: TcpStream,
    received: Instant,
}

/// The prompt of a request.
enum Prompt {
    /// A conversation set out by the chat template.
    Chat(ChatPrompt),
    /// A text to continue.
    Raw(Vec<TokenId>),
    /// None: the client asks that the model be loaded, which it is.
    Load,
}

/// A request to the model that has been examined.
struct Task {
    /// The name of the model as requested.
    model: String,
    prompt: Prompt,
    /// The tools whose calls are to be read from the answer.
    tools: Tools,
    sampler: Sampler,
    token_limit: usize,
    stop_sequences: Vec<String>,
    is_streamed: bool,
    /// Options, and keywords of the schema, that were disregarded.
    disregarded: Vec<String>,
}

impl Server<'_> {
    /// Serves the connections that `listener` accepts, by `sequence`, without
    /// end. A line for each request to the model is passed to `log`.
    ///
    /// # Errors
    ///
    /// A listener that cannot be shared with the thread that accepts the
    /// connections.
    ///
    /// # Panics
    ///
    /// If [`conversation_count`](Self::conversation_count) is zero.
    pub fn serve(
        &self,
        listener: &TcpListener,
        sequence: &mut dyn Sequence,
        log: &mut dyn FnMut(&str),
    ) -> io::Result<()> {
        let mut caches = PromptCaches::new(self.conversation_count);
        let connection_count = Arc::new(AtomicUsize::new(0));
        let (sender, receiver) = mpsc::channel();
        // Not a scoped thread, which would keep the programme from ending if
        // the evaluation panicked.
        std::thread::spawn({
            let listener = listener.try_clone()?;
            let description = Arc::new(ModelDescription {
                context_length: sequence.capacity(),
                ..self.description.clone()
            });
            let connection_count = Arc::clone(&connection_count);
            move || accept_connections(&listener, &description, &connection_count, &sender)
        });
        // Computed for the first answer that is restricted to a format.
        let token_texts = OnceCell::new();
        for job in receiver {
            self.serve_job(job, sequence, &mut caches, &token_texts, log);
            connection_count.fetch_sub(1, Ordering::Relaxed);
        }
        Ok(())
    }

    /// Answers one request to the model. A failure of the connection
    /// concerns the client alone.
    fn serve_job(
        &self,
        job: Job,
        sequence: &mut dyn Sequence,
        caches: &mut PromptCaches,
        token_texts: &OnceCell<Arc<TokenTexts>>,
        log: &mut dyn FnMut(&str),
    ) {
        let Job {
            endpoint,
            request,
            mut connection,
            received,
        } = job;
        if http::is_closed(&connection) {
            return;
        }
        let origin = request.origin.as_deref();
        let task = match self.examine(endpoint, &request.body, sequence.capacity(), token_texts) {
            Ok(task) => task,
            Err(refusal) => {
                log(&format!("refused: {}", refusal.reason));
                let _ = respond_with_error(&mut connection, origin, &refusal);
                return;
            }
        };
        if !task.disregarded.is_empty() {
            log(&format!(
                "options disregarded: {}",
                task.disregarded.join(", ")
            ));
        }
        let mut reply = Reply {
            connection: &mut connection,
            origin,
            endpoint,
            model: &task.model,
            is_streamed: task.is_streamed,
            is_begun: false,
            reasoning: String::new(),
            content: String::new(),
            calls: Vec::new(),
            call_count: 0,
        };
        match answer(
            &task,
            sequence,
            caches,
            self.tokeniser,
            &mut reply,
            received,
        ) {
            Ok(Some(generation)) => log(&summary(&generation)),
            Ok(None) => {}
            Err(error) => {
                log(&format!("failed: {error}"));
                let _ = reply.fail(&error.to_string());
            }
        }
    }

    /// Examines the body of a request to the model, whose context is of
    /// `capacity` tokens.
    fn examine(
        &self,
        endpoint: Endpoint,
        body: &[u8],
        capacity: usize,
        token_texts: &OnceCell<Arc<TokenTexts>>,
    ) -> Result<Task, Refusal> {
        let refuse = |reason: String| Refusal::new(400, reason);
        let body: Value = serde_json::from_slice(body)
            .map_err(|error| refuse(format!("the body is not JSON: {error}")))?;
        let fields = Fields(
            body.as_object()
                .ok_or_else(|| refuse("the body is not an object".to_owned()))?,
        );
        let model = requested_model(&fields, &self.description)?;
        for unsupported in ["images", "suffix", "template", "context"] {
            if fields.is_given(unsupported) {
                return Err(refuse(format!("{unsupported} is not supported")));
            }
        }

        let tools = match endpoint {
            Endpoint::Chat => Tools::new(
                fields
                    .read("tools", "a list", Value::as_array)?
                    .map_or(&[][..], Vec::as_slice),
            )
            .map_err(refuse)?,
            Endpoint::Generate if fields.is_given("tools") => {
                return Err(refuse("tools are not supported by this path".to_owned()));
            }
            Endpoint::Generate => Tools::default(),
        };

        let reasoning = match fields.0.get("think") {
            None | Some(Value::Null) => self.defaults.reasoning.clone(),
            Some(Value::Bool(true)) => Reasoning::On,
            Some(Value::Bool(false)) => Reasoning::Off,
            Some(Value::String(level)) => Reasoning::Level(level.clone()),
            Some(_) => return Err(refuse("think is not a boolean or a level".to_owned())),
        };
        let chat = |mut messages: Vec<Message>| {
            let template = self
                .template
                .ok_or_else(|| refuse("the model has no chat template".to_owned()))?;
            if let Some(system) = &self.defaults.system
                && messages
                    .first()
                    .is_none_or(|first| first.role != Role::System)
            {
                messages.insert(0, Message::new(Role::System, system));
            }
            ChatPrompt::new(&messages, &tools, template, self.tokeniser, &reasoning)
                .map(Prompt::Chat)
                .map_err(|error| refuse(error.to_string()))
        };
        let prompt = match endpoint {
            Endpoint::Chat => {
                let messages = read_messages(&fields)?;
                if messages.is_empty() {
                    Prompt::Load
                } else {
                    chat(messages)?
                }
            }
            Endpoint::Generate => {
                let text = fields.text("prompt")?.unwrap_or_default();
                let system = fields.text("system")?.filter(|system| !system.is_empty());
                if text.is_empty() {
                    Prompt::Load
                } else if fields.flag("raw")?.unwrap_or(false)
                    || self.template.is_none() && system.is_none()
                {
                    Prompt::Raw(self.tokeniser.encode(text, true, true))
                } else {
                    let system = system.map(|system| Message::new(Role::System, system));
                    chat(
                        system
                            .into_iter()
                            .chain([Message::new(Role::User, text)])
                            .collect(),
                    )?
                }
            }
        };
        let length = match &prompt {
            Prompt::Chat(prompt) => prompt.tokens().len(),
            Prompt::Raw(tokens) => tokens.len(),
            Prompt::Load => 0,
        };
        if length >= capacity {
            return Err(refuse(format!(
                "the prompt of {length} tokens leaves no room for an answer in the context of \
                 {capacity}"
            )));
        }

        let no_options = Map::new();
        let options = Fields(match fields.0.get("options") {
            None | Some(Value::Null) => &no_options,
            Some(Value::Object(options)) => options,
            Some(_) => return Err(refuse("options is not an object".to_owned())),
        });
        let mut settings = self.defaults.sampler_settings;
        for (name, setting) in [
            ("temperature", &mut settings.temperature),
            ("top_p", &mut settings.top_p),
            ("repeat_penalty", &mut settings.repetition_penalty),
            ("presence_penalty", &mut settings.presence_penalty),
        ] {
            if let Some(value) = options.number(name)? {
                *setting = value as f32;
            }
        }
        if let Some(top_k) = options.integer("top_k")? {
            settings.top_k = usize::try_from(top_k).unwrap_or(0);
        }
        if let Some(window) = options.integer("repeat_last_n")? {
            // A negative number stands for the whole context.
            settings.penalty_window = usize::try_from(window).unwrap_or(capacity);
        }
        let seed = options
            .integer("seed")?
            .and_then(|seed| u64::try_from(seed).ok())
            .or(self.defaults.seed)
            .unwrap_or_else(clock_nanoseconds);
        let mut sampler =
            Sampler::new(settings, seed).map_err(|error| refuse(error.to_string()))?;
        let mut disregarded: Vec<String> = options
            .0
            .keys()
            .filter(|name| !OPTIONS.contains(&name.as_str()))
            .cloned()
            .collect();
        let given = DISREGARDED_FIELDS.iter().filter(|name| {
            fields.is_given(name) && fields.0.get(**name) != Some(&Value::Bool(false))
        });
        disregarded.extend(given.map(|&name| name.to_owned()));
        if let Some(format) = read_format(&fields)? {
            disregarded.extend(
                format
                    .disregarded()
                    .iter()
                    .map(|name| format!("format.{name}")),
            );
            let token_texts = token_texts.get_or_init(|| Arc::new(TokenTexts::new(self.tokeniser)));
            let is_reasoning = match &prompt {
                Prompt::Chat(prompt) => prompt.splitter().begins_with_reasoning(),
                Prompt::Raw(_) | Prompt::Load => false,
            };
            sampler.constrain(Constraint::new(
                format,
                Arc::clone(token_texts),
                is_reasoning,
            ));
        }
        let token_limit = match options.integer("num_predict")? {
            None => self.defaults.token_limit.unwrap_or(usize::MAX),
            Some(limit) if limit > 0 => usize::try_from(limit).unwrap_or(usize::MAX),
            Some(_) => usize::MAX,
        };
        let stop_sequences = match options.0.get("stop") {
            None | Some(Value::Null) => Vec::new(),
            Some(Value::String(text)) => vec![text.clone()],
            Some(Value::Array(texts)) => texts
                .iter()
                .map(|text| text.as_str().map(str::to_owned))
                .collect::<Option<_>>()
                .ok_or_else(|| refuse("stop is not a list of strings".to_owned()))?,
            Some(_) => return Err(refuse("stop is not a list of strings".to_owned())),
        };
        Ok(Task {
            model,
            prompt,
            tools,
            sampler,
            token_limit,
            stop_sequences: stop_sequences
                .into_iter()
                .filter(|text| !text.is_empty())
                .collect(),
            is_streamed: fields.flag("stream")?.unwrap_or(true),
            disregarded,
        })
    }
}

/// The format to which a request restricts the answer.
fn read_format(fields: &Fields<'_>) -> Result<Option<AnswerFormat>, Refusal> {
    match fields.0.get("format") {
        None | Some(Value::Null) => Ok(None),
        Some(Value::String(name)) if name.is_empty() => Ok(None),
        Some(Value::String(name)) if name == "json" => Ok(Some(AnswerFormat::json())),
        Some(schema @ Value::Object(_)) => AnswerFormat::from_schema(schema)
            .map(Some)
            .map_err(|reason| Refusal::new(400, format!("format: {reason}"))),
        Some(_) => Err(Refusal::new(400, "format is not \"json\" or a JSON schema")),
    }
}

/// The nanoseconds of the system clock, which differ between requests.
fn clock_nanoseconds() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |elapsed| elapsed.as_nanos() as u64)
}

/// Accepts connections without end, and reads the request of each in a thread
/// of its own. Those to the model are passed to `sender`, and remain among
/// `connection_count` until they have been served.
fn accept_connections(
    listener: &TcpListener,
    description: &Arc<ModelDescription>,
    connection_count: &Arc<AtomicUsize>,
    sender: &mpsc::Sender<Job>,
) {
    loop {
        let Ok((mut connection, _)) = listener.accept() else {
            // Such as a lack of file descriptors, which passes.
            std::thread::sleep(Duration::from_millis(100));
            continue;
        };
        if http::set_timeouts(&connection).is_err() {
            continue;
        }
        if connection_count.load(Ordering::Relaxed) >= CONNECTION_LIMIT {
            let refusal = Refusal::new(503, "too many connections");
            let _ = respond_with_error(&mut connection, None, &refusal);
            continue;
        }
        connection_count.fetch_add(1, Ordering::Relaxed);
        let description = Arc::clone(description);
        let connection_count = Arc::clone(connection_count);
        let sender = sender.clone();
        std::thread::spawn(move || match receive(connection, &description) {
            Some(job) => {
                let _ = sender.send(job);
            }
            None => {
                connection_count.fetch_sub(1, Ordering::Relaxed);
            }
        });
    }
}

/// Reads the request of a new connection. It is answered here, and `None`
/// returned, unless it is one to the model.
fn receive(mut connection: TcpStream, description: &ModelDescription) -> Option<Job> {
    let received = Instant::now();
    let request = match http::read_request(&mut connection).ok()? {
        Ok(request) => request,
        Err(refusal) => {
            let _ = respond_with_error(&mut connection, None, &refusal);
            return None;
        }
    };
    if let Err(refusal) = http::admit(&request, connection.local_addr().ok()?) {
        let _ = respond_with_error(&mut connection, None, &refusal);
        return None;
    }
    let origin = request.origin.as_deref();
    let result = match (request.method.as_str(), request.path.as_str()) {
        ("OPTIONS", _) => {
            let _ = http::permit(&mut connection, origin);
            return None;
        }
        ("POST", path @ ("/api/chat" | "/api/generate")) => {
            let endpoint = if path == "/api/chat" {
                Endpoint::Chat
            } else {
                Endpoint::Generate
            };
            return Some(Job {
                endpoint,
                request,
                connection,
                received,
            });
        }
        ("GET" | "HEAD", "/") => {
            let text = if request.method == "GET" {
                &b"et-llama is running"[..]
            } else {
                b""
            };
            let _ = http::respond(&mut connection, 200, origin, "text/plain", text);
            return None;
        }
        ("GET", "/api/tags") => Ok(description.tags()),
        ("GET", "/api/ps") => Ok(description.processes()),
        ("GET", "/api/version") => Ok(json!({"version": env!("CARGO_PKG_VERSION")})),
        ("POST", "/api/show") => {
            requested_in(&request.body, description).map(|()| description.show())
        }
        ("POST", "/api/pull") => {
            requested_in(&request.body, description).map(|()| json!({"status": "success"}))
        }
        (
            _,
            "/" | "/api/chat" | "/api/generate" | "/api/tags" | "/api/ps" | "/api/version"
            | "/api/show" | "/api/pull",
        ) => Err(Refusal::new(405, "the path does not admit this method")),
        (_, path) => Err(Refusal::new(404, format!("{path} is not served"))),
    };
    let _ = match result {
        Ok(value) => respond_with_json(&mut connection, 200, origin, &value),
        Err(refusal) => respond_with_error(&mut connection, origin, &refusal),
    };
    None
}

/// Examines a request that names a model and need not state more.
fn requested_in(body: &[u8], description: &ModelDescription) -> Result<(), Refusal> {
    let body: Map<String, Value> = serde_json::from_slice(body)
        .map_err(|error| Refusal::new(400, format!("the body is not a JSON object: {error}")))?;
    requested_model(&Fields(&body), description).map(|_| ())
}

/// The name of the model that a request gives, which must be `description`.
fn requested_model(fields: &Fields<'_>, description: &ModelDescription) -> Result<String, Refusal> {
    // `name` is the earlier form of the field, beside which some clients leave
    // `model` empty.
    let name = match fields.text("model")?.filter(|name| !name.is_empty()) {
        Some(name) => Some(name),
        None => fields.text("name")?,
    }
    .ok_or_else(|| Refusal::new(400, "model is required"))?;
    if !description.is_named(name) {
        return Err(Refusal::new(
            404,
            format!("model '{name}' not found: {} is served", description.name),
        ));
    }
    Ok(name.to_owned())
}

/// The fields of a JSON object, of which those that are null are absent.
struct Fields<'a>(&'a Map<String, Value>);

impl<'a> Fields<'a> {
    fn read<T>(
        &self,
        name: &str,
        kind: &str,
        convert: impl Fn(&'a Value) -> Option<T>,
    ) -> Result<Option<T>, Refusal> {
        match self.0.get(name) {
            None | Some(Value::Null) => Ok(None),
            Some(value) => convert(value)
                .map(Some)
                .ok_or_else(|| Refusal::new(400, format!("{name} is not {kind}"))),
        }
    }

    fn text(&self, name: &str) -> Result<Option<&'a str>, Refusal> {
        self.read(name, "a string", Value::as_str)
    }

    fn flag(&self, name: &str) -> Result<Option<bool>, Refusal> {
        self.read(name, "a boolean", Value::as_bool)
    }

    fn number(&self, name: &str) -> Result<Option<f64>, Refusal> {
        self.read(name, "a number", Value::as_f64)
    }

    /// A whole number, which some clients write with a decimal point.
    fn integer(&self, name: &str) -> Result<Option<i64>, Refusal> {
        self.read(name, "a whole number", |value| {
            value.as_i64().or_else(|| {
                let number = value.as_f64()?;
                (number.fract() == 0.0).then_some(number as i64)
            })
        })
    }

    /// Whether the field is present and not an empty value.
    fn is_given(&self, name: &str) -> bool {
        match self.0.get(name) {
            None | Some(Value::Null) => false,
            Some(Value::String(text)) => !text.is_empty(),
            Some(Value::Array(values)) => !values.is_empty(),
            Some(_) => true,
        }
    }
}

/// The messages of a request to `/api/chat`.
fn read_messages(fields: &Fields<'_>) -> Result<Vec<Message>, Refusal> {
    let refuse = |reason: &str| Refusal::new(400, reason);
    let messages = fields
        .read("messages", "a list", Value::as_array)?
        .map_or(&[][..], Vec::as_slice);
    messages
        .iter()
        .map(|message| {
            let fields = Fields(
                message
                    .as_object()
                    .ok_or_else(|| refuse("a message is not an object"))?,
            );
            if fields.is_given("images") {
                return Err(refuse("images is not supported"));
            }
            let role = match fields.text("role")? {
                Some("system") => Role::System,
                Some("user") => Role::User,
                Some("assistant") => Role::Assistant,
                Some("tool") => Role::Tool,
                _ => {
                    return Err(refuse(
                        "the role of a message is not system, user, assistant or tool",
                    ));
                }
            };
            Ok(Message {
                role,
                content: fields.text("content")?.unwrap_or_default().to_owned(),
                reasoning: fields.text("thinking")?.map(str::to_owned),
                tool_calls: fields
                    .read("tool_calls", "a list", Value::as_array)?
                    .into_iter()
                    .flatten()
                    .map(read_call)
                    .collect::<Result<_, _>>()?,
                tool_name: fields.text("tool_name")?.map(str::to_owned),
                tool_call_id: fields.text("tool_call_id")?.map(str::to_owned),
            })
        })
        .collect()
}

/// A call of a tool in an earlier answer.
fn read_call(call: &Value) -> Result<ToolCall, Refusal> {
    let refuse = |reason: &str| Refusal::new(400, reason);
    let function = &call["function"];
    Ok(ToolCall {
        id: call["id"].as_str().map(str::to_owned),
        name: function["name"]
            .as_str()
            .ok_or_else(|| refuse("a tool call has no function with a name"))?
            .to_owned(),
        arguments: match &function["arguments"] {
            Value::Null => Map::new(),
            Value::Object(arguments) => arguments.clone(),
            _ => return Err(refuse("the arguments of a tool call are not an object")),
        },
    })
}

/// Ends a text before the first of several sequences, piece by piece.
struct StopFilter<'a> {
    sequences: &'a [String],
    /// Text that may be the beginning of one of the sequences.
    pending: String,
}

impl StopFilter<'_> {
    /// Adds `text`; returns what precedes a sequence, and whether one has
    /// occurred.
    fn push(&mut self, text: &str) -> (String, bool) {
        self.pending.push_str(text);
        let first = self
            .sequences
            .iter()
            .filter_map(|sequence| self.pending.find(sequence.as_str()))
            .min();
        if let Some(start) = first {
            self.pending.truncate(start);
            return (std::mem::take(&mut self.pending), true);
        }
        let retained = self
            .sequences
            .iter()
            .map(|sequence| overlap_length(&self.pending, sequence))
            .max()
            .unwrap_or(0);
        let remainder = self.pending.split_off(self.pending.len() - retained);
        (std::mem::replace(&mut self.pending, remainder), false)
    }
}

/// The response to a request to the model. It begins with the first text, so
/// that an earlier failure has its own status.
struct Reply<'a> {
    connection: &'a mut TcpStream,
    origin: Option<&'a str>,
    endpoint: Endpoint,
    model: &'a str,
    is_streamed: bool,
    is_begun: bool,
    /// The whole text so far, if the response is not streamed.
    reasoning: String,
    content: String,
    calls: Vec<Value>,
    /// Number of calls so far, streamed or not.
    call_count: usize,
}

impl Reply<'_> {
    /// The object that carries `reasoning`, `content` and `calls`, of which the
    /// last occur in a chat only.
    fn object(
        &self,
        reasoning: &str,
        content: &str,
        calls: &[Value],
        is_done: bool,
    ) -> Map<String, Value> {
        let mut object = Map::from_iter([
            ("model".to_owned(), Value::from(self.model)),
            (
                "created_at".to_owned(),
                Value::from(timestamp(SystemTime::now())),
            ),
            ("done".to_owned(), Value::from(is_done)),
        ]);
        match self.endpoint {
            Endpoint::Chat => {
                let mut message = json!({"role": Role::Assistant.name(), "content": content});
                if !reasoning.is_empty() {
                    message["thinking"] = Value::from(reasoning);
                }
                if !calls.is_empty() {
                    message["tool_calls"] = Value::from(calls);
                }
                object.insert("message".to_owned(), message);
            }
            Endpoint::Generate => {
                object.insert("response".to_owned(), Value::from(content));
                if !reasoning.is_empty() {
                    object.insert("thinking".to_owned(), Value::from(reasoning));
                }
            }
        }
        object
    }

    fn write_line(&mut self, object: &Map<String, Value>) -> io::Result<()> {
        if !self.is_begun {
            self.is_begun = true;
            http::begin_chunks(self.connection, self.origin, "application/x-ndjson")?;
        }
        let mut line = serde_json::to_vec(object)?;
        line.push(b'\n');
        http::write_chunk(self.connection, &line)
    }

    /// Adds text to one part of the answer.
    fn push(&mut self, part: AnswerPart, text: &str) -> io::Result<()> {
        if self.is_streamed {
            let object = match part {
                AnswerPart::Reasoning => self.object(text, "", &[], false),
                AnswerPart::Content => self.object("", text, &[], false),
            };
            return self.write_line(&object);
        }
        match part {
            AnswerPart::Reasoning => self.reasoning.push_str(text),
            AnswerPart::Content => self.content.push_str(text),
        }
        Ok(())
    }

    /// Adds a call of a tool to the answer.
    fn push_call(&mut self, call: &ToolCall) -> io::Result<()> {
        let index = self.call_count;
        self.call_count += 1;
        // Distinct from the calls of earlier answers in the conversation.
        let id = format!("call_{:x}_{index}", clock_nanoseconds());
        let call = json!({
            "id": id,
            "function": {"index": index, "name": call.name, "arguments": call.arguments},
        });
        if self.is_streamed {
            let object = self.object("", "", &[call], false);
            return self.write_line(&object);
        }
        self.calls.push(call);
        Ok(())
    }

    /// Ends the response with `reason` and `statistics`.
    fn finish(&mut self, reason: &str, statistics: Map<String, Value>) -> io::Result<()> {
        let mut object = self.object(&self.reasoning, &self.content, &self.calls, true);
        object.insert("done_reason".to_owned(), Value::from(reason));
        object.extend(statistics);
        if self.is_streamed {
            self.write_line(&object)?;
            return http::end_chunks(self.connection);
        }
        respond_with_json(self.connection, 200, self.origin, &Value::Object(object))
    }

    /// Ends the response with an error.
    fn fail(&mut self, reason: &str) -> io::Result<()> {
        if self.is_begun {
            let error = Map::from_iter([("error".to_owned(), Value::from(reason))]);
            self.write_line(&error)?;
            return http::end_chunks(self.connection);
        }
        respond_with_error(self.connection, self.origin, &Refusal::new(500, reason))
    }
}

/// Generates the answer to `task` and writes it to `reply`. Returns `None`
/// if nothing was to be generated.
fn answer(
    task: &Task,
    sequence: &mut dyn Sequence,
    caches: &mut PromptCaches,
    tokeniser: &Tokeniser,
    reply: &mut Reply<'_>,
    received: Instant,
) -> Result<Option<Generation>, crate::generation::GenerationError> {
    let (tokens, preamble_length, expected_departure, splitter) = match &task.prompt {
        Prompt::Chat(prompt) => (
            prompt.tokens(),
            prompt.preamble_length(),
            prompt.expected_departure(),
            Some(prompt.splitter()),
        ),
        Prompt::Raw(tokens) => (tokens.as_slice(), None, None, None),
        Prompt::Load => {
            let _ = reply.finish("load", Map::new());
            return Ok(None);
        }
    };
    let mut writer = AnswerWriter {
        splitter,
        calls: (!task.tools.is_empty()).then(|| CallReader::new(&task.tools)),
    };
    let mut stop_filter = StopFilter {
        sequences: &task.stop_sequences,
        pending: String::new(),
    };
    let mut is_stopped = false;
    let mut is_connected = true;
    let mut last_check = Instant::now();
    let mut sampler = task.sampler.clone();
    let generation = caches.generate(
        sequence,
        tokeniser,
        tokens,
        preamble_length,
        expected_departure,
        task.token_limit,
        &mut sampler,
        &mut |progress| {
            if let Progress::Text(text) = progress {
                let (text, stopped) = stop_filter.push(text);
                is_stopped = stopped;
                is_connected = writer.push(reply, &text).is_ok();
            }
            // A streamed response shows by its failure that the client is
            // gone, but only while there is text.
            if is_connected && last_check.elapsed() >= CONNECTION_CHECK_INTERVAL {
                last_check = Instant::now();
                is_connected = !http::is_closed(reply.connection);
            }
            if is_stopped || !is_connected {
                ControlFlow::Break(())
            } else {
                ControlFlow::Continue(())
            }
        },
    )?;
    if is_connected {
        // A failure from here on is one of the connection, which has served
        // its purpose.
        let _ = finish_reply(
            reply,
            writer,
            &stop_filter.pending,
            &generation,
            is_stopped,
            received,
        );
    }
    Ok(Some(generation))
}

/// Separates the parts of a generated text and adds them to a reply.
struct AnswerWriter {
    /// Separates the reasoning, in a conversation.
    splitter: Option<AnswerSplitter>,
    /// Separates the calls of tools, if any are offered.
    calls: Option<CallReader>,
}

impl AnswerWriter {
    /// Adds generated text to `reply`.
    fn push(&mut self, reply: &mut Reply<'_>, text: &str) -> io::Result<()> {
        if text.is_empty() {
            return Ok(());
        }
        let calls = &mut self.calls;
        let Some(splitter) = &mut self.splitter else {
            return push_part(reply, calls.as_mut(), AnswerPart::Content, text);
        };
        let mut result = Ok(());
        splitter.push(text, &mut |part, text| {
            if result.is_ok() {
                result = push_part(reply, calls.as_mut(), part, text);
            }
        });
        result
    }

    /// Adds what was withheld until the end.
    fn finish(mut self, reply: &mut Reply<'_>) -> io::Result<()> {
        if let Some(splitter) = self.splitter {
            let calls = &mut self.calls;
            let mut result = Ok(());
            splitter.finish(&mut |part, text| {
                result = push_part(reply, calls.as_mut(), part, text);
            });
            result?;
        }
        match self.calls.and_then(CallReader::finish) {
            Some(piece) => push_piece(reply, &piece),
            None => Ok(()),
        }
    }
}

/// Adds `text` of one part of the answer to `reply`, the content as `calls`, if
/// any, separates it.
fn push_part(
    reply: &mut Reply<'_>,
    calls: Option<&mut CallReader>,
    part: AnswerPart,
    text: &str,
) -> io::Result<()> {
    match (part, calls) {
        (AnswerPart::Content, Some(calls)) => calls
            .push(text)
            .iter()
            .try_for_each(|piece| push_piece(reply, piece)),
        _ => reply.push(part, text),
    }
}

fn push_piece(reply: &mut Reply<'_>, piece: &AnswerPiece) -> io::Result<()> {
    match piece {
        AnswerPiece::Text(text) => reply.push(AnswerPart::Content, text),
        AnswerPiece::Call(call) => reply.push_call(call),
    }
}

/// Adds the text withheld until the end, `pending` first, and ends `reply`.
fn finish_reply(
    reply: &mut Reply<'_>,
    mut writer: AnswerWriter,
    pending: &str,
    generation: &Generation,
    is_stopped: bool,
    received: Instant,
) -> io::Result<()> {
    writer.push(reply, pending)?;
    writer.finish(reply)?;
    let reason = match generation.stop_reason {
        _ if is_stopped => "stop",
        StopReason::TokenLimit | StopReason::ContextFull => "length",
        StopReason::EndOfGeneration | StopReason::Interrupted => "stop",
    };
    let nanoseconds = |duration: Duration| Value::from(duration.as_nanos() as u64);
    let statistics = [
        ("total_duration", nanoseconds(received.elapsed())),
        ("load_duration", Value::from(0)),
        (
            "prompt_eval_count",
            Value::from(generation.cached_tokens + generation.prompt_tokens),
        ),
        (
            "prompt_eval_cached_count",
            Value::from(generation.cached_tokens),
        ),
        ("prompt_eval_duration", nanoseconds(generation.prompt_time)),
        ("eval_count", Value::from(generation.tokens.len())),
        ("eval_duration", nanoseconds(generation.generation_time)),
    ];
    let statistics = statistics
        .into_iter()
        .map(|(name, value)| (name.to_owned(), value));
    reply.finish(reason, statistics.collect())
}

/// One line on a generation.
fn summary(generation: &Generation) -> String {
    let rate = |tokens: usize, duration: Duration| {
        tokens as f64 / duration.as_secs_f64().max(f64::MIN_POSITIVE)
    };
    format!(
        "prompt: {} tokens, {} from the cache, selected in {:.0} ms ({:.1} tokens/s); \
         generation: {} tokens \
         ({:.1} tokens/s); stopped at {}",
        generation.cached_tokens + generation.prompt_tokens,
        generation.cached_tokens,
        generation.selection_time.as_secs_f64() * 1.0e3,
        rate(generation.prompt_tokens, generation.prompt_time),
        generation.tokens.len(),
        rate(generation.evaluated, generation.generation_time),
        generation.stop_reason
    )
}

fn respond_with_json(
    connection: &mut TcpStream,
    status: u16,
    origin: Option<&str>,
    value: &Value,
) -> io::Result<()> {
    http::respond(
        connection,
        status,
        origin,
        "application/json; charset=utf-8",
        value.to_string().as_bytes(),
    )
}

fn respond_with_error(
    connection: &mut TcpStream,
    origin: Option<&str>,
    refusal: &Refusal,
) -> io::Result<()> {
    respond_with_json(
        connection,
        refusal.status,
        origin,
        &json!({"error": refusal.reason}),
    )
}

#[cfg(test)]
mod tests;
