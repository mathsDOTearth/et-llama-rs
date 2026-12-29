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
//! Content other than text is not supported.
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
use minijinja::value::{Kwargs, Serde, ValueKind};
use minijinja::{Environment, ErrorKind, State, Value, context};
use serde_json::Value as JsonValue;

use crate::gguf::{GgufFile, MetadataTypeError};
use crate::tokeniser::{TokenId, Tokeniser};
use crate::tools::{CALL_END, CALL_START, ToolCall, Tools};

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
pub(crate) const REASONING_END: &str = "</think>";

/// Whether `text` is a tag by which an answer is separated from the reasoning
/// that precedes it or from the calls of tools within it. Some models, such as
/// Qwen 4, hold these as control tokens, which are not otherwise part of the
/// text generated.
pub(crate) fn is_answer_tag(text: &str) -> bool {
    [REASONING_START, REASONING_END, CALL_START, CALL_END].contains(&text)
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
    /// A tool that the model called.
    Tool,
}

impl Role {
    /// The name of the role in templates.
    pub fn name(self) -> &'static str {
        match self {
            Self::System => "system",
            Self::User => "user",
            Self::Assistant => "assistant",
            Self::Tool => "tool",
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
    /// The calls of tools with which the answer of the model ends.
    pub tool_calls: Vec<ToolCall>,
    /// For the result of a tool, the name of the tool, if known.
    pub tool_name: Option<String>,
    /// For the result of a tool, the call that it answers, if known.
    pub tool_call_id: Option<String>,
}

impl Message {
    /// A message of text alone.
    pub fn new(role: Role, content: impl Into<String>) -> Self {
        Self {
            role,
            content: content.into(),
            reasoning: None,
            tool_calls: Vec::new(),
            tool_name: None,
            tool_call_id: None,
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
        if !self.tool_calls.is_empty() {
            let calls = self.tool_calls.iter().map(ToolCall::to_json).collect();
            let calls = interrupted_json(&JsonValue::Array(calls), control_tokens);
            fields.insert("tool_calls", Value::from(Serde(calls)));
        }
        for (name, text) in [
            ("name", &self.tool_name),
            ("tool_call_id", &self.tool_call_id),
        ] {
            if let Some(text) = text {
                fields.insert(name, Value::from(interrupted(text, control_tokens)));
            }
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

/// `value` with every text in it, the names of fields included, as
/// [`interrupted`] returns it.
fn interrupted_json(value: &JsonValue, tokens: &[String]) -> JsonValue {
    match value {
        JsonValue::String(text) => JsonValue::from(interrupted(text, tokens)),
        JsonValue::Array(values) => values
            .iter()
            .map(|value| interrupted_json(value, tokens))
            .collect(),
        JsonValue::Object(fields) => fields
            .iter()
            .map(|(name, value)| (interrupted(name, tokens), interrupted_json(value, tokens)))
            .collect(),
        other => other.clone(),
    }
}

/// `number` as Python writes it: the shortest digits that identify it, with an
/// exponent of at least two digits below 1e-4 and from 1e16.
fn python_float(number: f64) -> String {
    let scientific = format!("{number:e}");
    match scientific.split_once('e') {
        Some((digits, exponent)) => match exponent.parse::<i32>() {
            Ok(exponent) if number != 0.0 && !(-4..16).contains(&exponent) => {
                let sign = if exponent < 0 { '-' } else { '+' };
                format!("{digits}e{sign}{:02}", exponent.unsigned_abs())
            }
            _ => format!("{number:?}"),
        },
        None => scientific,
    }
}

/// Adds `value` to `output` as the function `json.dumps` of Python writes it
/// without escaping characters outside ASCII: on one line, with a space after
/// each comma and colon, or with every element on a line of its own, indented by
/// `indent` spaces for each level, of which `level` contain `value`.
fn write_python_json(value: &JsonValue, indent: Option<usize>, level: usize, output: &mut String) {
    let begin_line = |level: usize, output: &mut String| {
        if let Some(indent) = indent {
            output.push('\n');
            output.extend(std::iter::repeat_n(' ', indent * level));
        }
    };
    let begin_element = |index: usize, output: &mut String| {
        if index > 0 {
            output.push_str(if indent.is_some() { "," } else { ", " });
        }
        begin_line(level + 1, output);
    };
    match value {
        JsonValue::Array(values) if !values.is_empty() => {
            output.push('[');
            for (index, value) in values.iter().enumerate() {
                begin_element(index, output);
                write_python_json(value, indent, level + 1, output);
            }
            begin_line(level, output);
            output.push(']');
        }
        JsonValue::Object(fields) if !fields.is_empty() => {
            output.push('{');
            for (index, (name, value)) in fields.iter().enumerate() {
                begin_element(index, output);
                output.push_str(&JsonValue::from(name.as_str()).to_string());
                output.push_str(": ");
                write_python_json(value, indent, level + 1, output);
            }
            begin_line(level, output);
            output.push('}');
        }
        JsonValue::Number(number) if number.is_f64() => {
            output.push_str(&python_float(number.as_f64().unwrap_or_default()));
        }
        other => output.push_str(&other.to_string()),
    }
}

/// The filter `tojson` as the Transformers library defines it: characters are
/// not escaped for HTML, unlike by the filter of the same name in Jinja, and
/// `indent` sets out the value on several lines.
fn to_json(value: &Value, options: Kwargs) -> Result<String, minijinja::Error> {
    let value = serde_json::to_value(value)
        .map_err(|error| minijinja::Error::new(ErrorKind::BadSerialization, error.to_string()))?;
    let mut output = String::new();
    write_python_json(&value, options.get("indent")?, 0, &mut output);
    Ok(output)
}

/// The filter `string`, by which some templates set out the arguments of calls.
/// Constants and numbers take the form of Python.
fn to_text(state: &State<'_, '_>, value: &Value) -> Result<Value, minijinja::Error> {
    match value.kind() {
        ValueKind::Bool => Ok(Value::from(if value.is_true() { "True" } else { "False" })),
        ValueKind::None => Ok(Value::from("None")),
        ValueKind::Number if !value.is_integer() => {
            f64::try_from(value.clone()).map(|number| Value::from(python_float(number)))
        }
        _ => minijinja::filters::string(state, value),
    }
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

    /// Whether the text, of which nothing has been added, begins within
    /// reasoning that the prompt has opened.
    pub fn begins_with_reasoning(&self) -> bool {
        self.reasoned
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
    /// Tools were offered to a model whose template does not set them out, or
    /// whose calls are of a form that [`tools`](crate::tools) does not read.
    Tools,
    /// The template is malformed, or rejected the conversation.
    Template(minijinja::Error),
}

impl fmt::Display for ChatTemplateError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Missing => write!(formatter, "the model has no {TEMPLATE_KEY}"),
            Self::Metadata(error) => error.fmt(formatter),
            Self::Tools => write!(formatter, "the model does not support tools"),
            Self::Template(error) => write!(formatter, "chat template: {error}"),
        }
    }
}

impl std::error::Error for ChatTemplateError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Missing | Self::Tools => None,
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
    /// Whether the template sets out tools, with calls between the tags that
    /// [`CallReader`](crate::tools::CallReader) recognises.
    supports_tools: bool,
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
        environment.add_filter("tojson", to_json);
        environment.add_filter("string", to_text);
        environment.add_template_owned(TEMPLATE_NAME, without_generation_tags(source))?;
        Ok(Self {
            environment,
            begin_of_sequence: begin_of_sequence.to_owned(),
            end_of_sequence: end_of_sequence.to_owned(),
            control_tokens: Vec::new(),
            supports_tools: sets_out_tools(source),
        })
    }

    /// Whether tools can be offered to the model.
    pub fn supports_tools(&self) -> bool {
        self.supports_tools
    }

    /// Renders `messages`, in which `tools` are offered to the model, followed
    /// by the opening of the answer that it is to complete. The text is to be
    /// encoded by [`encode`](Self::encode), which removes the marks placed
    /// within the control tokens of the messages.
    pub fn render(
        &self,
        messages: &[Message],
        tools: &Tools,
        reasoning: &Reasoning,
    ) -> Result<String, ChatTemplateError> {
        if !tools.is_empty() && !self.supports_tools {
            return Err(ChatTemplateError::Tools);
        }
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
        let tools = if tools.is_empty() {
            Value::UNDEFINED
        } else {
            tools
                .descriptions()
                .iter()
                .map(|tool| Value::from(Serde(interrupted_json(tool, &self.control_tokens))))
                .collect()
        };
        let rendered = self
            .environment
            .get_template(TEMPLATE_NAME)?
            .render(context! {
                messages,
                tools,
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

/// Whether the template `source` sets out tools, with calls between the tags
/// that [`CallReader`](crate::tools::CallReader) recognises.
pub(crate) fn sets_out_tools(source: &str) -> bool {
    source.contains(CALL_START)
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
                .render(&messages, &Tools::default(), &Reasoning::TemplateDefault)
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
                template()
                    .render(&messages, &Tools::default(), &reasoning)
                    .unwrap(),
                format!("<s><|user|>a<|assistant|>{ending}")
            );
        }
    }

    #[test]
    fn tools_and_calls_are_set_out_as_by_python() {
        let source = "{% for t in tools %}<tool_call>{{ t | tojson }}{% endfor %}\
            {% for m in messages %}{% for c in m.tool_calls %}{{ c.id }} {{ c.function.name }}\
            {% for k, v in c.function.arguments | items %} {{ k }}={{ v | tojson }}{% endfor %}\
            {% endfor %}[{{ m.name }} {{ m.tool_call_id }}]{% endfor %}\
            {{ {'a': [1, {}]} | tojson(indent=1) }}";
        let mut template = ChatTemplate::new(source, "", "").unwrap();
        template.control_tokens = vec!["<|e|>".to_owned()];
        let tool =
            serde_json::json!({"function": {"name": "f", "about": "<\"\u{e9}'&<|e|>", "a": 1.0}});
        let mut call = Message::new(Role::Assistant, "");
        call.tool_calls.push(ToolCall {
            id: Some("i".to_owned()),
            name: "f".to_owned(),
            arguments: serde_json::from_str(r#"{"y": [true, null], "x": "<|e|>"}"#).unwrap(),
        });
        let mut result = Message::new(Role::Tool, "");
        result.tool_name = Some("f".to_owned());
        result.tool_call_id = Some("i".to_owned());
        let rendered = template
            .render(
                &[call, result],
                &Tools::new(&[tool]).unwrap(),
                &Reasoning::TemplateDefault,
            )
            .unwrap();
        assert_eq!(
            rendered,
            "<tool_call>{\"function\": {\"name\": \"f\", \"about\": \
             \"<\\\"\u{e9}'&<\u{FDD0}|e|>\", \"a\": 1.0}}i f y=[true, null] x=\"<\u{FDD0}|e|>\"[ ][f i]\
             {\n \"a\": [\n  1,\n  {}\n ]\n}"
        );
    }

    #[test]
    fn constants_and_numbers_are_written_as_by_python() {
        let source = "{% for m in messages %}{% for c in m.tool_calls %}\
            {% for k, v in c.function.arguments | items %}{{ v | string }} {{ v | tojson }};\
            {% endfor %}{% endfor %}{% endfor %}";
        let mut call = Message::new(Role::Assistant, "");
        call.tool_calls.push(ToolCall {
            id: None,
            name: "f".to_owned(),
            arguments: serde_json::from_str(
                r#"{"a": true, "b": false, "c": null, "d": 3, "e": 1.0, "f": 0.0001,
                    "g": 0.000015, "h": 1e15, "i": 1e16, "j": -2.5e100, "k": "x", "l": 0.0}"#,
            )
            .unwrap(),
        });
        let rendered = ChatTemplate::new(source, "", "")
            .unwrap()
            .render(&[call], &Tools::default(), &Reasoning::TemplateDefault)
            .unwrap();
        assert_eq!(
            rendered,
            "True true;False false;None null;3 3;1.0 1.0;0.0001 0.0001;1.5e-05 1.5e-05;\
             1000000000000000.0 1000000000000000.0;1e+16 1e+16;-2.5e+100 -2.5e+100;x \"x\";0.0 0.0;"
        );
    }

    #[test]
    fn tools_require_a_template_that_sets_them_out() {
        let tools = Tools::new(&[serde_json::json!({"function": {"name": "f"}})]).unwrap();
        let error = self::template()
            .render(&[], &tools, &Reasoning::TemplateDefault)
            .unwrap_err();
        assert!(matches!(error, ChatTemplateError::Tools));
    }

    #[test]
    fn exception_of_the_template_is_reported() {
        let messages = [Message::new(Role::Assistant, "a")];
        let error = template()
            .render(&messages, &Tools::default(), &Reasoning::TemplateDefault)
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
                .render(&messages, &Tools::default(), &Reasoning::TemplateDefault)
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
