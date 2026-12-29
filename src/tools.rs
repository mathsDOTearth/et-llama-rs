//! Tools that a client offers to a model, and the calls in its answers.
//!
//! A tool is described by the JSON object that the clients of Ollama and of
//! OpenAI send, which the chat template sets out in the prompt. The model calls
//! it by text between the tags `<tool_call>` and `</tool_call>`, in one of two
//! forms: that of Qwen3.5, Qwen3.6 and Qwen 4,
//!
//! ```text
//! <function=name>
//! <parameter=key>
//! value
//! </parameter>
//! </function>
//! ```
//!
//! or the JSON object of Qwen2.5, `{"name": "name", "arguments": {"key":
//! "value"}}`. [`CallReader`] separates the calls from the text of the answer.
//! The values of the first form are text without a type, and take the type that
//! the description of the tool declares.

use serde_json::{Map, Value, json};

use crate::chat::overlap_length;

/// Tag that begins a call.
pub(crate) const CALL_START: &str = "<tool_call>";

/// Tag that ends a call.
pub(crate) const CALL_END: &str = "</tool_call>";

/// The tools offered to a model.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Tools(Vec<Value>);

impl Tools {
    /// The tools that `descriptions` describe, each an object whose field
    /// `function` has the fields `name` and, optionally, `description` and
    /// `parameters`, a JSON schema.
    ///
    /// # Errors
    ///
    /// The reason for which a description is not of this form.
    pub fn new(descriptions: &[Value]) -> Result<Self, String> {
        for description in descriptions {
            let name = description["function"]["name"].as_str();
            if name.is_none_or(str::is_empty) {
                return Err("a tool is not a function with a name".to_owned());
            }
        }
        Ok(Self(descriptions.to_vec()))
    }

    /// Whether there are none.
    pub fn is_empty(&self) -> bool {
        self.0.is_empty()
    }

    /// The descriptions, in the order given.
    pub fn descriptions(&self) -> &[Value] {
        &self.0
    }

    /// The JSON value that `text` represents for `parameter` of the tool
    /// `name`: of the first of its declared types, other than a string, to
    /// which the text conforms, and otherwise the text itself.
    fn typed_value(&self, name: &str, parameter: &str, text: &str) -> Value {
        let schema = self
            .0
            .iter()
            .map(|tool| &tool["function"])
            .find(|function| function["name"] == name)
            .map(|function| &function["parameters"]["properties"][parameter]);
        let mut types = Vec::new();
        if let Some(schema) = schema {
            collect_types(schema, &mut types);
        }
        let trimmed = text.trim();
        // Templates written for Python set out these constants in its form.
        let literal = match trimmed {
            "True" => "true",
            "False" => "false",
            "None" => "null",
            other => other,
        };
        serde_json::from_str::<Value>(literal)
            .ok()
            .filter(|value| types.iter().any(|name| is_of_type(value, name)))
            .unwrap_or_else(|| Value::from(text))
    }
}

/// Adds to `types` the names of the types that a JSON schema admits, those of
/// its alternatives included.
fn collect_types<'a>(schema: &'a Value, types: &mut Vec<&'a str>) {
    match &schema["type"] {
        Value::String(name) => types.push(name),
        Value::Array(names) => types.extend(names.iter().filter_map(Value::as_str)),
        _ => {}
    }
    for alternatives in ["anyOf", "oneOf"] {
        for alternative in schema[alternatives].as_array().into_iter().flatten() {
            collect_types(alternative, types);
        }
    }
}

/// Whether `value` is of the type `name` of a JSON schema. A string is not
/// recognised, since its text is not written as JSON.
fn is_of_type(value: &Value, name: &str) -> bool {
    match name {
        "integer" => value.as_f64().is_some_and(|number| number.fract() == 0.0),
        "number" => value.is_number(),
        "boolean" => value.is_boolean(),
        "array" => value.is_array(),
        "object" => value.is_object(),
        "null" => value.is_null(),
        _ => false,
    }
}

/// A call of a tool by a model.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ToolCall {
    /// Identifies the call, so that its result can refer to it.
    pub id: Option<String>,
    /// The name of the tool.
    pub name: String,
    /// The arguments by the names of the parameters.
    pub arguments: Map<String, Value>,
}

impl ToolCall {
    /// The call as chat templates read it.
    pub(crate) fn to_json(&self) -> Value {
        let mut call = json!({
            "type": "function",
            "function": {"name": self.name, "arguments": self.arguments},
        });
        if let Some(id) = &self.id {
            call["id"] = Value::from(id.as_str());
        }
        call
    }

    /// The call that `body`, the text between the tags, expresses.
    fn parse(body: &str, tools: &Tools) -> Option<Self> {
        let body = body.trim();
        if body.starts_with('{') {
            let call: Value = serde_json::from_str(body).ok()?;
            let arguments = match &call["arguments"] {
                Value::Null => Map::new(),
                Value::Object(arguments) => arguments.clone(),
                _ => return None,
            };
            return Some(Self {
                id: None,
                name: call["name"].as_str()?.to_owned(),
                arguments,
            });
        }
        let (name, body) = body.strip_prefix("<function=")?.split_once('>')?;
        let name = name.trim();
        let mut remaining = body.strip_suffix("</function>")?.trim();
        let mut arguments = Map::new();
        while !remaining.is_empty() {
            let (parameter, text) = remaining.strip_prefix("<parameter=")?.split_once('>')?;
            let (value, after) = split_parameter(text)?;
            let parameter = parameter.trim();
            let value = tools.typed_value(name, parameter, value);
            arguments.insert(parameter.to_owned(), value);
            remaining = after;
        }
        (!name.is_empty()).then(|| Self {
            id: None,
            name: name.to_owned(),
            arguments,
        })
    }
}

/// Separates the value at the beginning of `text`, without the line feeds
/// beside its tags, from what follows its end tag. An end tag within the value
/// is distinguished by what follows it: neither a parameter nor the end.
fn split_parameter(text: &str) -> Option<(&str, &str)> {
    const PARAMETER_END: &str = "</parameter>";
    text.match_indices(PARAMETER_END).find_map(|(end, tag)| {
        let after = text[end + tag.len()..].trim_start();
        (after.is_empty() || after.starts_with("<parameter=")).then(|| {
            let value = &text[..end];
            let value = value.strip_prefix('\n').unwrap_or(value);
            (value.strip_suffix('\n').unwrap_or(value), after)
        })
    })
}

/// A piece of an answer.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum AnswerPiece {
    /// Text, never empty.
    Text(String),
    /// A whole call.
    Call(ToolCall),
}

/// Separates the calls of tools from the text of an answer, piece by piece. The
/// white space before a call is omitted. A call that is not of either form is
/// returned as text.
#[derive(Clone, Debug)]
pub struct CallReader {
    tools: Tools,
    /// Text that cannot be assigned before more is known. Within a call it
    /// begins with [`CALL_START`].
    pending: String,
    /// White space that precedes `pending` and is omitted before a call.
    space: String,
    is_within_call: bool,
}

impl CallReader {
    /// A reader for the calls of `tools`.
    pub fn new(tools: &Tools) -> Self {
        Self {
            tools: tools.clone(),
            pending: String::new(),
            space: String::new(),
            is_within_call: false,
        }
    }

    /// Adds `text`; returns the pieces that are thereby determined.
    pub fn push(&mut self, text: &str) -> Vec<AnswerPiece> {
        self.pending.push_str(text);
        let mut pieces = Vec::new();
        loop {
            if self.is_within_call {
                let Some((length, call)) = self.complete_call() else {
                    return pieces;
                };
                match call {
                    Some(call) => {
                        self.pending.drain(..length);
                        self.space.clear();
                        pieces.push(AnswerPiece::Call(call));
                    }
                    None => self.emit_text(length, &mut pieces),
                }
                self.is_within_call = false;
            } else {
                let start = self.pending.find(CALL_START);
                let length = start.unwrap_or_else(|| {
                    self.pending.len() - overlap_length(&self.pending, CALL_START)
                });
                let visible = self.pending[..length].trim_end().len();
                if visible > 0 {
                    self.emit_text(visible, &mut pieces);
                }
                let space: String = self.pending.drain(..length - visible).collect();
                self.space.push_str(&space);
                if start.is_none() {
                    return pieces;
                }
                self.is_within_call = true;
            }
        }
    }

    /// The length of the pending call with its tags, and the call unless it is
    /// malformed; `None` while its end is not known. An end tag may occur
    /// within an argument, and is then not that of the call.
    fn complete_call(&self) -> Option<(usize, Option<ToolCall>)> {
        self.pending.match_indices(CALL_END).find_map(|(end, tag)| {
            let body = &self.pending[CALL_START.len()..end];
            let call = ToolCall::parse(body, &self.tools);
            let is_whole = call.is_some()
                || body.trim_end().ends_with("</function>")
                || !body.trim_start().starts_with("<function=");
            is_whole.then_some((end + tag.len(), call))
        })
    }

    /// Moves the space withheld and `length` bytes of the pending text to
    /// `pieces`.
    fn emit_text(&mut self, length: usize, pieces: &mut Vec<AnswerPiece>) {
        let mut text = std::mem::take(&mut self.space);
        text.extend(self.pending.drain(..length));
        pieces.push(AnswerPiece::Text(text));
    }

    /// What remains at the end of the answer. A call whose end tag is missing
    /// is accepted if it is complete otherwise.
    pub fn finish(mut self) -> Option<AnswerPiece> {
        if self.is_within_call
            && let Some(call) = ToolCall::parse(&self.pending[CALL_START.len()..], &self.tools)
        {
            return Some(AnswerPiece::Call(call));
        }
        self.space.push_str(&self.pending);
        (!self.space.is_empty()).then_some(AnswerPiece::Text(self.space))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tools() -> Tools {
        let parameters = json!({"type": "object", "properties": {
            "city": {"type": "string"},
            "days": {"type": "integer"},
            "metric": {"type": ["boolean", "null"]},
            "at": {"anyOf": [{"type": "array"}, {"type": "string"}]},
        }});
        Tools::new(&[json!({
            "type": "function",
            "function": {"name": "weather", "parameters": parameters},
        })])
        .unwrap()
    }

    /// The pieces of `text` added `length` characters at a time, with
    /// consecutive texts joined.
    fn read(text: &str, length: usize) -> Vec<AnswerPiece> {
        let mut reader = CallReader::new(&tools());
        let characters: Vec<char> = text.chars().collect();
        let mut pieces = Vec::new();
        for chunk in characters.chunks(length) {
            pieces.extend(reader.push(&chunk.iter().collect::<String>()));
        }
        pieces.extend(reader.finish());
        let mut joined: Vec<AnswerPiece> = Vec::new();
        for piece in pieces {
            match (joined.last_mut(), piece) {
                (Some(AnswerPiece::Text(text)), AnswerPiece::Text(next)) => text.push_str(&next),
                (_, piece) => joined.push(piece),
            }
        }
        joined
    }

    fn call(name: &str, arguments: Value) -> AnswerPiece {
        AnswerPiece::Call(ToolCall {
            id: None,
            name: name.to_owned(),
            arguments: arguments.as_object().unwrap().clone(),
        })
    }

    fn text(text: &str) -> AnswerPiece {
        AnswerPiece::Text(text.to_owned())
    }

    #[test]
    fn calls_are_separated_however_the_text_is_divided() {
        let function = "<function=weather>\n<parameter=city>\nBath\n</parameter>\n</function>";
        let bath = || call("weather", json!({"city": "Bath"}));
        let cases = [
            ("No call.\n", vec![text("No call.\n")]),
            ("a <tool_cal", vec![text("a <tool_cal")]),
            (
                &format!("I look.\n\n<tool_call>\n{function}\n</tool_call>") as &str,
                vec![text("I look."), bath()],
            ),
            (
                &format!(
                    "<tool_call>{function}</tool_call>\n<tool_call>\n{function}\n</tool_call>\nx"
                ),
                vec![bath(), bath(), text("\nx")],
            ),
            // The end tag of the call is missing.
            (&format!("<tool_call>\n{function}\n"), vec![bath()]),
            (
                "<tool_call>\n{\"name\": \"weather\", \"arguments\": {\"days\": 2}}\n</tool_call>",
                vec![call("weather", json!({"days": 2}))],
            ),
            (
                "<tool_call>\n<function=f>\n</function>\n</tool_call>",
                vec![call("f", json!({}))],
            ),
            // Malformed calls remain text, and do not affect the next.
            (
                &format!(" <tool_call>x</tool_call> <tool_call>{function}</tool_call>"),
                vec![text(" <tool_call>x</tool_call>"), bath()],
            ),
            (
                "<tool_call>\n<function=f",
                vec![text("<tool_call>\n<function=f")],
            ),
            // Tags within a value belong to it.
            (
                "<tool_call>\n<function=weather>\n<parameter=city>\n</parameter></tool_call>\n\n\
                 </parameter>\n</function>\n</tool_call>",
                vec![call(
                    "weather",
                    json!({"city": "</parameter></tool_call>\n"}),
                )],
            ),
        ];
        for (answer, expected) in cases {
            for length in 1..=answer.chars().count() {
                assert_eq!(read(answer, length), expected, "{answer:?} by {length}");
            }
        }
    }

    #[test]
    fn values_have_the_declared_types() {
        let tools = tools();
        for (parameter, text, expected) in [
            ("city", "12", json!("12")),
            ("days", "12", json!(12)),
            ("days", "1.5", json!("1.5")),
            ("days", "soon", json!("soon")),
            ("metric", "True", json!(true)),
            ("metric", "null", json!(null)),
            ("at", "[1, 2]", json!([1, 2])),
            ("at", "12", json!("12")),
            ("other", "12", json!("12")),
        ] {
            assert_eq!(
                tools.typed_value("weather", parameter, text),
                expected,
                "{parameter} {text}"
            );
        }
        assert_eq!(tools.typed_value("other", "days", "12"), json!("12"));
    }

    #[test]
    fn descriptions_without_a_name_are_rejected() {
        for description in [json!(1), json!({}), json!({"function": {"name": ""}})] {
            assert!(Tools::new(&[description]).is_err());
        }
    }
}
