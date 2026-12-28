//! Rendering of a conversation as the text that a model continues.
//!
//! An instruction-tuned model expects the roles and the boundaries of the
//! messages in the form it was trained on, which the Jinja template stored in
//! the metadata of its GGUF file describes. Templates are written for the
//! Python renderer of the Transformers library, so the environment here
//! follows it: blocks are trimmed, the string and mapping methods of Python
//! are available, and `raise_exception` reports a conversation that the
//! template does not admit.
//!
//! Tools and content other than text are not supported.
//!
//! The rendered text is encoded with control tokens recognised, since those
//! delimit the messages. One written within a message is encoded as ordinary
//! text, so that a message cannot end itself and begin another: rendering
//! interrupts it by a character that encoding removes. Tokens that the
//! vocabulary declares as user-defined, such as the tags of reasoning, are
//! recognised in messages also.

use std::collections::BTreeMap;
use std::fmt;

use minijinja::syntax::SyntaxConfig;
use minijinja::{Environment, ErrorKind, Value, context};

use crate::gguf::{GgufFile, MetadataTypeError};
use crate::tokeniser::{TokenId, Tokeniser};

/// Metadata key of the template.
const TEMPLATE_KEY: &str = "tokenizer.chat_template";

/// Name of the template within its environment.
const TEMPLATE_NAME: &str = "chat";

/// Placed after the first character of a control token written within a
/// message, so that it is not recognised as one. The character is reserved by
/// Unicode for internal use, and is removed from the messages themselves.
const MARKER: char = '\u{FDD0}';

/// Tag that begins the reasoning of a model, unless the prompt contains it.
const REASONING_START: &str = "<think>";

/// Tag that ends the reasoning of a model.
const REASONING_END: &str = "</think>";

/// Whether `text` is a tag by which an answer is separated from the reasoning
/// that precedes it. Some models, such as Qwen 4, hold these as control
/// tokens, which are not otherwise part of the text generated.
pub(crate) fn is_reasoning_tag(text: &str) -> bool {
    [REASONING_START, REASONING_END].contains(&text)
}

/// The author of a message.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Role {
    /// Instructions that precede the conversation.
    System,
    /// The person or programme that the model answers.
    User,
    /// The model.
    Assistant,
}

impl Role {
    /// The name of the role in templates.
    pub fn name(self) -> &'static str {
        match self {
            Self::System => "system",
            Self::User => "user",
            Self::Assistant => "assistant",
        }
    }
}

/// One message of a conversation.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Message {
    /// Its author.
    pub role: Role,
    /// Its text, without reasoning.
    pub content: String,
    /// The reasoning that preceded the answer of the model, if any.
    pub reasoning: Option<String>,
}

impl Message {
    /// A message without reasoning.
    pub fn new(role: Role, content: impl Into<String>) -> Self {
        Self {
            role,
            content: content.into(),
            reasoning: None,
        }
    }

    /// The message as templates read it, with `control_tokens` interrupted.
    fn to_value(&self, control_tokens: &[String]) -> Value {
        let mut fields = BTreeMap::from([
            ("role", Value::from(self.role.name())),
            (
                "content",
                Value::from(interrupted(&self.content, control_tokens)),
            ),
        ]);
        if let Some(reasoning) = &self.reasoning {
            let reasoning = interrupted(reasoning, control_tokens);
            fields.insert("reasoning_content", Value::from(reasoning));
        }
        Value::from(fields)
    }
}

/// `text` with [`MARKER`] within every occurrence of each of `tokens`.
fn interrupted(text: &str, tokens: &[String]) -> String {
    let mut text = text.replace(MARKER, "");
    for token in tokens {
        let Some(first) = token.chars().next() else {
            continue;
        };
        // Repeated, since occurrences may overlap.
        while text.contains(token.as_str()) {
            let marked = format!("{first}{MARKER}{}", &token[first.len_utf8()..]);
            text = text.replace(token.as_str(), &marked);
        }
    }
    text
}

/// The part of a generated text to which a piece of it belongs.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AnswerPart {
    /// The reasoning that precedes the answer.
    Reasoning,
    /// The answer.
    Content,
}

/// Where an [`AnswerSplitter`] is within the text.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum SplitterState {
    /// Before the first visible character, where reasoning may be opened.
    Start,
    /// Before the first character of the reasoning other than a line feed.
    ReasoningStart,
    Reasoning,
    /// Before the first character of the answer other than a line feed.
    ContentStart,
    Content,
}

/// Separates the reasoning from the answer in the text that a model
/// generates, piece by piece. The tags, and the line feeds beside them, are
/// omitted. Reasoning may have been opened by the prompt, and is unfinished
/// if the generation was cut short.
#[derive(Clone, Debug)]
pub struct AnswerSplitter {
    state: SplitterState,
    /// Whether the text contains reasoning, possibly empty.
    reasoned: bool,
    /// Text that cannot be assigned before more is known.
    pending: String,
}

impl AnswerSplitter {
    /// A splitter for the text that follows the prompt `rendered`.
    pub fn new(rendered: &str) -> Self {
        let reasoned = rendered.trim_end().ends_with(REASONING_START);
        Self {
            state: if reasoned {
                SplitterState::ReasoningStart
            } else {
                SplitterState::Start
            },
            reasoned,
            pending: String::new(),
        }
    }

    /// Adds `text` and passes to `emit` the pieces, never empty, that are
    /// thereby determined.
    pub fn push(&mut self, text: &str, emit: &mut dyn FnMut(AnswerPart, &str)) {
        self.pending.push_str(text);
        loop {
            match self.state {
                SplitterState::Start => {
                    let visible = self.pending.trim_start();
                    if let Some(reasoning) = visible.strip_prefix(REASONING_START) {
                        self.pending = reasoning.to_owned();
                        self.state = SplitterState::ReasoningStart;
                        self.reasoned = true;
                    } else if REASONING_START.starts_with(visible) {
                        return;
                    } else {
                        self.state = SplitterState::Content;
                    }
                }
                SplitterState::ReasoningStart | SplitterState::ContentStart => {
                    self.pending = self.pending.trim_start_matches('\n').to_owned();
                    if self.pending.is_empty() {
                        return;
                    }
                    self.state = if self.state == SplitterState::ReasoningStart {
                        SplitterState::Reasoning
                    } else {
                        SplitterState::Content
                    };
                }
                SplitterState::Reasoning => {
                    let end = self.pending.find(REASONING_END);
                    let length = end.unwrap_or_else(|| {
                        self.pending.len() - overlap_length(&self.pending, REASONING_END)
                    });
                    let determined = self.pending[..length].trim_end_matches('\n').len();
                    if determined > 0 {
                        emit(AnswerPart::Reasoning, &self.pending[..determined]);
                    }
                    match end {
                        Some(end) => {
                            self.pending.drain(..end + REASONING_END.len());
                            self.state = SplitterState::ContentStart;
                        }
                        None => {
                            self.pending.drain(..determined);
                            return;
                        }
                    }
                }
                SplitterState::Content => {
                    if !self.pending.is_empty() {
                        emit(AnswerPart::Content, &self.pending);
                        self.pending.clear();
                    }
                    return;
                }
            }
        }
    }

    /// Passes to `emit` what remains at the end of the text.
    pub fn finish(self, emit: &mut dyn FnMut(AnswerPart, &str)) {
        let (part, text) = match self.state {
            SplitterState::Start | SplitterState::Content => {
                (AnswerPart::Content, self.pending.as_str())
            }
            SplitterState::ReasoningStart
            | SplitterState::Reasoning
            | SplitterState::ContentStart => {
                (AnswerPart::Reasoning, self.pending.trim_end_matches('\n'))
            }
        };
        if !text.is_empty() {
            emit(part, text);
        }
    }

    /// The message of the model whose whole text is `text`.
    pub fn message(mut self, text: &str) -> Message {
        let mut message = Message::new(Role::Assistant, "");
        let mut emit = |part, text: &str| match part {
            AnswerPart::Reasoning => message
                .reasoning
                .get_or_insert_with(String::new)
                .push_str(text),
            AnswerPart::Content => message.content.push_str(text),
        };
        self.push(text, &mut emit);
        let reasoned = self.reasoned;
        self.finish(&mut emit);
        if reasoned {
            message.reasoning.get_or_insert_with(String::new);
        }
        message
    }
}

/// Length of the longest end of `text` with which `pattern` begins, less than
/// the whole pattern.
pub(crate) fn overlap_length(text: &str, pattern: &str) -> usize {
    (1..pattern.len())
        .rev()
        .find(|&length| pattern.is_char_boundary(length) && text.ends_with(&pattern[..length]))
        .unwrap_or(0)
}

/// Whether, and to what extent, the model is to reason before it answers.
/// A template that does not provide for reasoning disregards it.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub enum Reasoning {
    /// As the template provides when nothing is requested.
    #[default]
    TemplateDefault,
    /// No reasoning.
    Off,
    /// Reasoning, of the default extent.
    On,
    /// Reasoning of a level that the template names, for Qwen 4 `low`, `high`
    /// or `xhigh`.
    Level(String),
}

/// A failure to obtain or apply a chat template.
#[derive(Debug)]
pub enum ChatTemplateError {
    /// The model file contains no template.
    Missing,
    /// The metadata entry of the template is not a string.
    Metadata(MetadataTypeError),
    /// The template is malformed, or rejected the conversation.
    Template(minijinja::Error),
}

impl fmt::Display for ChatTemplateError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Missing => write!(formatter, "the model has no {TEMPLATE_KEY}"),
            Self::Metadata(error) => error.fmt(formatter),
            Self::Template(error) => write!(formatter, "chat template: {error}"),
        }
    }
}

impl std::error::Error for ChatTemplateError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Missing => None,
            Self::Metadata(error) => Some(error),
            Self::Template(error) => Some(error),
        }
    }
}

impl From<minijinja::Error> for ChatTemplateError {
    fn from(error: minijinja::Error) -> Self {
        Self::Template(error)
    }
}

/// The chat template of a model.
#[derive(Debug)]
pub struct ChatTemplate {
    environment: Environment<'static>,
    begin_of_sequence: String,
    end_of_sequence: String,
    /// Texts of the tokens that are not to be recognised within a message.
    control_tokens: Vec<String>,
}

impl ChatTemplate {
    /// The template in the metadata of `file`, whose vocabulary is that of
    /// `tokeniser`.
    pub fn from_gguf(file: &GgufFile, tokeniser: &Tokeniser) -> Result<Self, ChatTemplateError> {
        let source = file
            .optional_str(TEMPLATE_KEY)
            .map_err(ChatTemplateError::Metadata)?
            .ok_or(ChatTemplateError::Missing)?;
        let vocabulary = tokeniser.vocabulary();
        let text = |token: Option<TokenId>| token.map_or("", |token| vocabulary.text(token));
        let template = Self::new(
            source,
            text(vocabulary.begin_of_sequence),
            text(vocabulary.end_of_sequence),
        )?;
        Ok(Self {
            control_tokens: tokeniser.control_token_texts().map(str::to_owned).collect(),
            ..template
        })
    }

    /// The template `source`, to which the texts of the beginning- and
    /// end-of-sequence tokens are supplied. The control tokens of the model
    /// are unknown, so that those written within a message are recognised.
    pub fn new(
        source: &str,
        begin_of_sequence: &str,
        end_of_sequence: &str,
    ) -> Result<Self, ChatTemplateError> {
        let mut environment = Environment::new();
        environment.set_syntax(
            SyntaxConfig::builder()
                .trim_blocks(true)
                .lstrip_blocks(true)
                .build()?,
        );
        environment
            .set_unknown_method_callback(minijinja_contrib::pycompat::unknown_method_callback);
        environment.add_function("raise_exception", |message: String| -> Result<Value, _> {
            Err(minijinja::Error::new(ErrorKind::InvalidOperation, message))
        });
        environment.add_template_owned(TEMPLATE_NAME, without_generation_tags(source))?;
        Ok(Self {
            environment,
            begin_of_sequence: begin_of_sequence.to_owned(),
            end_of_sequence: end_of_sequence.to_owned(),
            control_tokens: Vec::new(),
        })
    }

    /// Renders `messages`, followed by the opening of the answer that the
    /// model is to complete. The text is to be encoded by
    /// [`encode`](Self::encode), which removes the marks placed within the
    /// control tokens of the messages.
    pub fn render(
        &self,
        messages: &[Message],
        reasoning: &Reasoning,
    ) -> Result<String, ChatTemplateError> {
        // An undefined variable and one of value none differ in templates,
        // so what is not requested is left undefined.
        let (enable_thinking, reasoning_effort) = match reasoning {
            Reasoning::TemplateDefault => (Value::UNDEFINED, Value::UNDEFINED),
            Reasoning::Off => (Value::from(false), Value::UNDEFINED),
            Reasoning::On => (Value::from(true), Value::UNDEFINED),
            Reasoning::Level(level) => (Value::from(true), Value::from(level.as_str())),
        };
        let messages: Vec<Value> = messages
            .iter()
            .map(|message| message.to_value(&self.control_tokens))
            .collect();
        let rendered = self
            .environment
            .get_template(TEMPLATE_NAME)?
            .render(context! {
                messages,
                add_generation_prompt => true,
                bos_token => self.begin_of_sequence.as_str(),
                eos_token => self.end_of_sequence.as_str(),
                enable_thinking,
                reasoning_effort,
            })?;
        Ok(rendered)
    }

    /// Encodes text that [`render`](Self::render) returned. The beginning of
    /// the sequence is marked once, whether or not the template does so.
    pub fn encode(&self, rendered: &str, tokeniser: &Tokeniser) -> Vec<TokenId> {
        let marked =
            !self.begin_of_sequence.is_empty() && rendered.starts_with(&self.begin_of_sequence);
        tokeniser.encode_marked(MARKER, rendered, !marked)
    }
}

/// Replaces the tags `generation` and `endgeneration`, with which the
/// Transformers library marks the text of the assistant for training, by
/// comments. These retain the control of the surrounding white space.
fn without_generation_tags(source: &str) -> String {
    let mut output = String::with_capacity(source.len());
    let mut remaining = source;
    while let Some(start) = remaining.find("{%") {
        let (before, tag) = remaining.split_at(start);
        output.push_str(before);
        let Some(length) = tag.find("%}").map(|end| end + 2) else {
            remaining = tag;
            break;
        };
        let (tag, after) = tag.split_at(length);
        let body = &tag[2..length - 2];
        let name = body
            .trim_start_matches(['-', '+'])
            .trim_end_matches(['-', '+'])
            .trim();
        if matches!(name, "generation" | "endgeneration") {
            let opening = if body.starts_with('-') { "{#-" } else { "{#" };
            let closing = if body.ends_with('-') { "-#}" } else { "#}" };
            output.push_str(opening);
            output.push(' ');
            output.push_str(closing);
        } else {
            output.push_str(tag);
        }
        remaining = after;
    }
    output.push_str(remaining);
    output
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gguf::tests::{GgufBuilder, parse};

    /// A template with the constructs of those of the models supported:
    /// indented blocks, generation tags, methods of Python strings, a
    /// rejected conversation and the variables of reasoning.
    const TEMPLATE: &str = "\
{{- bos_token }}
{%- for message in messages %}
    {%- if message.role not in ['system', 'user', 'assistant'] or loop.first and message.role == 'assistant' %}
        {{- raise_exception('the first message is an answer') }}
    {%- endif %}
    {{- '<|' + message.role + '|>' }}
    {%- if message.role == 'assistant' %}
        {%- generation %}
            {%- if message.reasoning_content is string %}
                {{- '(' + message.reasoning_content.strip('\n') + ')' }}
            {%- endif %}
            {{- message.content.split('</think>')[-1].lstrip('\n') }}
        {%- endgeneration %}
    {%- else %}
        {{- message.content }}
    {%- endif %}
{%- endfor %}
{%- if add_generation_prompt %}
    {{- '<|assistant|>' }}
    {%- if enable_thinking is defined %}
        {{- '[' ~ (reasoning_effort if reasoning_effort is defined else 'plain') ~ ' ' }}
        {{- 'yes]' if enable_thinking else 'no]' }}
    {%- endif %}
{%- endif %}
";

    fn template() -> ChatTemplate {
        ChatTemplate::new(TEMPLATE, "<s>", "</s>").unwrap()
    }

    #[test]
    fn conversation_is_rendered_with_the_opening_of_the_answer() {
        let mut answer = Message::new(Role::Assistant, "<think>x</think>\n\nYes.");
        answer.reasoning = Some("\nbecause\n".to_owned());
        let messages = [
            Message::new(Role::System, "Be brief."),
            Message::new(Role::User, "Is it?"),
            answer,
            Message::new(Role::User, "Why?"),
        ];
        assert_eq!(
            template()
                .render(&messages, &Reasoning::TemplateDefault)
                .unwrap(),
            "<s><|system|>Be brief.<|user|>Is it?<|assistant|>(because)Yes.<|user|>Why?\
             <|assistant|>"
        );
    }

    #[test]
    fn reasoning_is_passed_only_when_requested() {
        let messages = [Message::new(Role::User, "a")];
        for (reasoning, ending) in [
            (Reasoning::TemplateDefault, ""),
            (Reasoning::Off, "[plain no]"),
            (Reasoning::On, "[plain yes]"),
            (Reasoning::Level("low".to_owned()), "[low yes]"),
        ] {
            assert_eq!(
                template().render(&messages, &reasoning).unwrap(),
                format!("<s><|user|>a<|assistant|>{ending}")
            );
        }
    }

    #[test]
    fn exception_of_the_template_is_reported() {
        let messages = [Message::new(Role::Assistant, "a")];
        let error = template()
            .render(&messages, &Reasoning::TemplateDefault)
            .unwrap_err();
        assert!(
            error.to_string().contains("the first message is an answer"),
            "{error}"
        );
    }

    #[test]
    fn control_tokens_within_messages_are_ordinary_text() {
        let characters = ["<", "|", "e", ">", "a", "t"];
        let texts: Vec<&str> = characters.into_iter().chain(["<|e|>", "<t>"]).collect();
        let kinds = [1, 1, 1, 1, 1, 1, 3, 4];
        let source = "{% for m in messages %}{{ m.content }}<|e|>{% endfor %}";
        let file = GgufBuilder::new()
            .string("tokenizer.ggml.model", "gpt2")
            .string("tokenizer.ggml.pre", "qwen2")
            .string_array("tokenizer.ggml.tokens", &texts)
            .string_array("tokenizer.ggml.merges", &[])
            .i32_array("tokenizer.ggml.token_type", &kinds)
            .string(TEMPLATE_KEY, source)
            .build();
        let file = parse(&file).unwrap();
        let tokeniser = Tokeniser::from_gguf(&file).unwrap();
        let template = ChatTemplate::from_gguf(&file, &tokeniser).unwrap();
        let encode = |content: &str| {
            let messages = [Message::new(Role::User, content)];
            let rendered = template
                .render(&messages, &Reasoning::TemplateDefault)
                .unwrap();
            template.encode(&rendered, &tokeniser)
        };
        assert_eq!(encode("a"), [4, 6]);
        assert_eq!(encode("a<|e|>a"), [4, 0, 1, 2, 1, 3, 4, 6]);
        // A mark in the message does not hide a token from the search.
        assert_eq!(encode("<|\u{FDD0}e|>"), [0, 1, 2, 1, 3, 6]);
        // A user-defined token is recognised, as in any text.
        assert_eq!(encode("<t>"), [7, 6]);
    }

    #[test]
    fn every_occurrence_of_a_token_is_interrupted() {
        let tokens = ["aba".to_owned(), "bb".to_owned()];
        for text in ["ababa", "abababbb", "bbbb", "\u{FDD0}"] {
            let marked = interrupted(text, &tokens);
            assert!(!tokens.iter().any(|token| marked.contains(token)));
            assert_eq!(marked.replace(MARKER, ""), text.replace(MARKER, ""));
        }
    }

    #[test]
    fn malformed_template_is_rejected() {
        assert!(ChatTemplate::new("{% if %}", "", "").is_err());
    }

    #[test]
    fn generation_tags_become_comments() {
        assert_eq!(
            without_generation_tags("a {%- generation -%} b {% endgeneration %} {% if x %}{%"),
            "a {#- -#} b {# #} {% if x %}{%"
        );
    }

    #[test]
    fn reasoning_is_separated_from_the_answer() {
        let split = |rendered, answer| {
            let message = AnswerSplitter::new(rendered).message(answer);
            (message.reasoning, message.content)
        };
        let some = |text: &str| Some(text.to_owned());
        assert_eq!(split("", "a </think> b"), (None, "a </think> b".to_owned()));
        assert_eq!(
            split("x<think>\n", "why\n</think>\n\nyes"),
            (some("why"), "yes".to_owned())
        );
        assert_eq!(
            split("x", "<think>\nwhy\n</think>\n\nyes"),
            (some("why"), "yes".to_owned())
        );
        assert_eq!(split("x<think>\n", "why"), (some("why"), String::new()));
        assert_eq!(
            split("x<think>\n\n</think>\n\n", "yes"),
            (None, "yes".to_owned())
        );
    }

    #[test]
    fn pieces_are_assigned_as_the_whole_text() {
        for (rendered, text) in [
            ("x<think>\n", "\nwhy\n\nso </thin\n</think>\n\nyes\n\nno"),
            ("x", " <think>\nwhy\n</think>\n\nyes </think>"),
            ("x", " <thin"),
            ("x<think>", "why\n</thi"),
            ("x<think>", "\n</think>yes"),
        ] {
            let whole = AnswerSplitter::new(rendered).message(text);
            for length in 1..text.len() {
                let mut splitter = AnswerSplitter::new(rendered);
                let mut reasoning = String::new();
                let mut content = String::new();
                let mut emit = |part, text: &str| {
                    assert!(!text.is_empty());
                    match part {
                        AnswerPart::Reasoning => reasoning.push_str(text),
                        AnswerPart::Content => content.push_str(text),
                    }
                };
                for piece in text.as_bytes().chunks(length) {
                    splitter.push(std::str::from_utf8(piece).unwrap(), &mut emit);
                }
                splitter.finish(&mut emit);
                assert_eq!(content, whole.content, "{text:?} by {length}");
                assert_eq!(reasoning, whole.reasoning.clone().unwrap_or_default());
            }
        }
    }
}
