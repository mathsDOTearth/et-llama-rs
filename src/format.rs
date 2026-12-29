//! Restriction of an answer to JSON, or to the JSON that a schema describes.
//!
//! [`AnswerFormat`] is a context-free grammar over bytes, compiled from a JSON
//! schema. A [`Constraint`] follows the text generated through the grammar and
//! states which tokens can continue it. The [`Sampler`](crate::sampler::Sampler)
//! chooses among these alone, so that a text that ends with an
//! end-of-generation token conforms to the format. One cut short by a limit is
//! a beginning of such a text.
//!
//! Of JSON Schema the keywords `type`, `properties`, `required`,
//! `additionalProperties`, `items`, `prefixItems`, `minItems`, `maxItems`,
//! `minLength`, `maxLength`, `enum`, `const`, `anyOf`, `oneOf`, `allOf` with one
//! member, and `$ref` within the schema apply. The others do not restrict the
//! text and are listed by [`AnswerFormat::disregarded`]. The properties of an
//! object occur in the order of the schema, and those that it does not name only
//! if `additionalProperties` admits them or no property is named.

use std::collections::hash_map::DefaultHasher;
use std::collections::{BTreeSet, HashMap, HashSet};
use std::hash::{Hash, Hasher};
use std::sync::Arc;

use rayon::prelude::*;
use serde_json::{Map, Value};

use crate::chat::{REASONING_END, is_answer_tag};
use crate::tokeniser::{TokenId, Tokeniser};

/// Largest number of nodes of a grammar.
const NODE_LIMIT: usize = 200_000;

/// Largest nesting of the schemas within one another, references included.
const SCHEMA_DEPTH_LIMIT: usize = 200;

/// Largest number of symbols that await completion, about three for each
/// object or array that is open.
const STACK_DEPTH_LIMIT: usize = 512;

/// Largest number of alternative derivations of a text that are followed.
/// Beyond it some texts that conform are no longer admitted.
const DERIVATION_LIMIT: usize = 1024;

/// Largest number of digits of each part of a number, which would otherwise be
/// unlimited.
const DIGIT_LIMIT: usize = 16;

/// Keywords that annotate a schema and are not expected to restrict anything.
const ANNOTATIONS: [&str; 14] = [
    "$schema",
    "$id",
    "$defs",
    "$comment",
    "definitions",
    "title",
    "description",
    "default",
    "examples",
    "example",
    "deprecated",
    "readOnly",
    "writeOnly",
    "discriminator",
];

/// Keywords that are applied.
const KEYWORDS: [&str; 15] = [
    "type",
    "properties",
    "required",
    "additionalProperties",
    "items",
    "prefixItems",
    "minItems",
    "maxItems",
    "minLength",
    "maxLength",
    "enum",
    "const",
    "anyOf",
    "oneOf",
    "allOf",
];

type NodeId = u32;

/// A set of bytes.
#[derive(Clone, Debug, Default)]
struct ByteSet([u64; 4]);

impl ByteSet {
    fn of_ranges(ranges: &[(u8, u8)]) -> Self {
        let mut set = Self::default();
        for &(first, last) in ranges {
            for byte in first..=last {
                set.0[usize::from(byte >> 6)] |= 1 << (byte & 63);
            }
        }
        set
    }

    fn contains(&self, byte: u8) -> bool {
        self.0[usize::from(byte >> 6)] >> (byte & 63) & 1 == 1
    }
}

/// A symbol of the grammar.
#[derive(Clone, Debug)]
enum Node {
    /// One byte of a set.
    Byte(ByteSet),
    /// A sequence of bytes, never empty.
    Literal(Vec<u8>),
    Sequence(Vec<NodeId>),
    /// One of several symbols.
    Choice(Vec<NodeId>),
    /// `minimum` occurrences or more of a symbol that is never empty, up to
    /// `maximum`.
    Repeat {
        node: NodeId,
        minimum: usize,
        maximum: Option<usize>,
    },
    /// Reserved for a definition that is being compiled.
    Pending,
}

/// The format of an answer.
#[derive(Clone, Debug)]
pub struct AnswerFormat {
    nodes: Vec<Node>,
    root: NodeId,
    disregarded: Vec<String>,
}

impl AnswerFormat {
    /// Any JSON object.
    ///
    /// # Panics
    ///
    /// Never, since the schema is valid.
    pub fn json() -> Self {
        let schema = Map::from_iter([("type".to_owned(), Value::from("object"))]);
        Self::from_schema(&Value::Object(schema)).expect("the schema is valid")
    }

    /// The JSON values that `schema` describes.
    ///
    /// # Errors
    ///
    /// The reason why the schema is malformed or not supported.
    pub fn from_schema(schema: &Value) -> Result<Self, String> {
        let mut compiler = Compiler::new(schema);
        let value = compiler.schema(schema, &mut Vec::new(), 0)?;
        let space = compiler.space;
        let root = compiler.add(Node::Sequence(vec![space, value]))?;
        Ok(Self {
            nodes: compiler.nodes,
            root,
            disregarded: compiler.disregarded.into_iter().collect(),
        })
    }

    /// The keywords of the schema that do not restrict the text although they
    /// may be meant to.
    pub fn disregarded(&self) -> &[String] {
        &self.disregarded
    }
}

/// Translates a schema to a grammar.
struct Compiler<'a> {
    root: &'a Value,
    nodes: Vec<Node>,
    /// The symbols of the definitions referred to.
    definitions: HashMap<String, NodeId>,
    disregarded: BTreeSet<String>,
    /// Optional white space, of limited length, since a model could otherwise
    /// generate it without end.
    space: NodeId,
    /// One character of a string, possibly escaped.
    character: NodeId,
    /// Any value, compiled when first required.
    any: Option<NodeId>,
}

impl<'a> Compiler<'a> {
    fn new(root: &'a Value) -> Self {
        let mut compiler = Self {
            root,
            nodes: Vec::new(),
            definitions: HashMap::new(),
            disregarded: BTreeSet::new(),
            space: 0,
            character: 0,
            any: None,
        };
        compiler.space = compiler.white_space();
        compiler.character = compiler.string_character();
        compiler
    }

    fn push(&mut self, node: Node) -> NodeId {
        self.nodes.push(node);
        (self.nodes.len() - 1) as NodeId
    }

    fn add(&mut self, node: Node) -> Result<NodeId, String> {
        if self.nodes.len() >= NODE_LIMIT {
            return Err("the schema is too large".to_owned());
        }
        Ok(self.push(node))
    }

    fn bytes(&mut self, ranges: &[(u8, u8)]) -> NodeId {
        self.push(Node::Byte(ByteSet::of_ranges(ranges)))
    }

    fn literal(&mut self, text: &str) -> Result<NodeId, String> {
        self.add(Node::Literal(text.as_bytes().to_vec()))
    }

    fn repeat(&mut self, node: NodeId, minimum: usize, maximum: Option<usize>) -> NodeId {
        self.push(Node::Repeat {
            node,
            minimum,
            maximum,
        })
    }

    /// Nothing, one space, or up to two line feeds and an indentation.
    fn white_space(&mut self) -> NodeId {
        let space = self.bytes(&[(b' ', b' ')]);
        let line_feed = self.bytes(&[(b'\n', b'\n')]);
        let blank = self.bytes(&[(b' ', b' '), (b'\t', b'\t')]);
        let line_feeds = self.repeat(line_feed, 1, Some(2));
        let indentation = self.repeat(blank, 0, Some(20));
        let line = self.push(Node::Sequence(vec![line_feeds, indentation]));
        let nothing = self.push(Node::Sequence(Vec::new()));
        self.push(Node::Choice(vec![nothing, space, line]))
    }

    fn string_character(&mut self) -> NodeId {
        let plain = self.bytes(&[(b' ', b'!'), (b'#', b'['), (b']', 0x7f)]);
        let mut alternatives = vec![plain];
        // The characters of two, three and four bytes in UTF-8.
        let following = self.bytes(&[(0x80, 0xbf)]);
        for (ranges, last, count) in [
            (&[(0xc2_u8, 0xdf_u8)][..], (0x80, 0xbf), 0),
            (&[(0xe0, 0xe0)], (0xa0, 0xbf), 1),
            (&[(0xe1, 0xec), (0xee, 0xef)], (0x80, 0xbf), 1),
            (&[(0xed, 0xed)], (0x80, 0x9f), 1),
            (&[(0xf0, 0xf0)], (0x90, 0xbf), 2),
            (&[(0xf1, 0xf3)], (0x80, 0xbf), 2),
            (&[(0xf4, 0xf4)], (0x80, 0x8f), 2),
        ] {
            let first = self.bytes(ranges);
            let second = self.bytes(&[last]);
            let mut sequence = vec![first, second];
            sequence.extend(std::iter::repeat_n(following, count));
            alternatives.push(self.push(Node::Sequence(sequence)));
        }
        let backslash = self.bytes(&[(b'\\', b'\\')]);
        let symbols = br#""\/bfnrt"#.map(|byte| (byte, byte));
        let symbol = self.bytes(&symbols);
        let digit = self.bytes(&[(b'0', b'9'), (b'a', b'f'), (b'A', b'F')]);
        let digits = self.repeat(digit, 4, Some(4));
        let unicode = self.bytes(&[(b'u', b'u')]);
        let code = self.push(Node::Sequence(vec![unicode, digits]));
        let escape = self.push(Node::Choice(vec![symbol, code]));
        alternatives.push(self.push(Node::Sequence(vec![backslash, escape])));
        self.push(Node::Choice(alternatives))
    }

    /// A string of `minimum` to `maximum` characters.
    fn string(&mut self, minimum: usize, maximum: Option<usize>) -> Result<NodeId, String> {
        let quote = self.literal("\"")?;
        let characters = self.repeat(self.character, minimum, maximum);
        self.add(Node::Sequence(vec![quote, characters, quote]))
    }

    fn number(&mut self, is_integer: bool) -> Result<NodeId, String> {
        let digit = self.bytes(&[(b'0', b'9')]);
        let first = self.bytes(&[(b'1', b'9')]);
        let zero = self.literal("0")?;
        let minus = self.literal("-")?;
        let sign = self.repeat(minus, 0, Some(1));
        let following = self.repeat(digit, 0, Some(DIGIT_LIMIT - 1));
        let positive = self.add(Node::Sequence(vec![first, following]))?;
        let whole = self.add(Node::Choice(vec![zero, positive]))?;
        if is_integer {
            return self.add(Node::Sequence(vec![sign, whole]));
        }
        let point = self.literal(".")?;
        let digits = self.repeat(digit, 1, Some(DIGIT_LIMIT));
        let fraction = self.add(Node::Sequence(vec![point, digits]))?;
        let fraction = self.repeat(fraction, 0, Some(1));
        let mark = self.bytes(&[(b'e', b'e'), (b'E', b'E')]);
        let plus_or_minus = self.bytes(&[(b'+', b'+'), (b'-', b'-')]);
        let exponent_sign = self.repeat(plus_or_minus, 0, Some(1));
        let exponent_digits = self.repeat(digit, 1, Some(3));
        let exponent = self.add(Node::Sequence(vec![mark, exponent_sign, exponent_digits]))?;
        let exponent = self.repeat(exponent, 0, Some(1));
        self.add(Node::Sequence(vec![sign, whole, fraction, exponent]))
    }

    /// Any value.
    fn any(&mut self) -> Result<NodeId, String> {
        if let Some(node) = self.any {
            return Ok(node);
        }
        // The objects and arrays refer to it in turn.
        let node = self.add(Node::Pending)?;
        self.any = Some(node);
        let mut alternatives = Vec::new();
        for kind in ["object", "array", "string", "number", "boolean", "null"] {
            alternatives.push(self.kind(kind, None, 0)?);
        }
        self.nodes[node as usize] = Node::Choice(alternatives);
        Ok(node)
    }

    /// The values that `schema` describes. `references` holds the references
    /// followed since the last byte of the text, among which none may occur
    /// again.
    fn schema(
        &mut self,
        schema: &'a Value,
        references: &mut Vec<&'a str>,
        depth: usize,
    ) -> Result<NodeId, String> {
        if depth > SCHEMA_DEPTH_LIMIT {
            return Err("the schemas are nested too deeply".to_owned());
        }
        let fields = match schema {
            Value::Bool(true) => return self.any(),
            Value::Object(fields) => fields,
            _ => return Err("a schema is not an object or true".to_owned()),
        };
        if let Some(reference) = fields.get("$ref") {
            let reference = reference.as_str().ok_or("$ref is not a string")?;
            return self.reference(reference, references, depth);
        }
        for keyword in fields.keys() {
            if !KEYWORDS.contains(&keyword.as_str()) && !ANNOTATIONS.contains(&keyword.as_str()) {
                self.disregarded.insert(keyword.clone());
            }
        }
        if let Some(value) = fields.get("const") {
            return self.literal(&value.to_string());
        }
        if let Some(values) = fields.get("enum") {
            let values = non_empty_list(values, "enum")?;
            let alternatives = values
                .iter()
                .map(|value| self.literal(&value.to_string()))
                .collect::<Result<_, _>>()?;
            return self.add(Node::Choice(alternatives));
        }
        for keyword in ["anyOf", "oneOf", "allOf"] {
            let Some(schemas) = fields.get(keyword) else {
                continue;
            };
            let schemas = non_empty_list(schemas, keyword)?;
            if keyword == "allOf" && schemas.len() > 1 {
                return Err("allOf with several members is not supported".to_owned());
            }
            let alternatives = schemas
                .iter()
                .map(|schema| self.schema(schema, references, depth + 1))
                .collect::<Result<_, _>>()?;
            return self.add(Node::Choice(alternatives));
        }
        match fields.get("type") {
            None if fields.contains_key("properties") => self.kind("object", Some(fields), depth),
            None if fields.contains_key("items") || fields.contains_key("prefixItems") => {
                self.kind("array", Some(fields), depth)
            }
            None => self.any(),
            Some(Value::String(kind)) => self.kind(kind, Some(fields), depth),
            Some(kinds) => {
                let alternatives = non_empty_list(kinds, "type")?
                    .iter()
                    .map(|kind| {
                        let kind = kind.as_str().ok_or("type is not a list of strings")?;
                        self.kind(kind, Some(fields), depth)
                    })
                    .collect::<Result<_, _>>()?;
                self.add(Node::Choice(alternatives))
            }
        }
    }

    /// The values of the definition at `reference`, a JSON pointer within the
    /// schema.
    fn reference(
        &mut self,
        reference: &'a str,
        references: &mut Vec<&'a str>,
        depth: usize,
    ) -> Result<NodeId, String> {
        if references.contains(&reference) {
            return Err(format!("{reference} refers to itself"));
        }
        if let Some(&node) = self.definitions.get(reference) {
            return Ok(node);
        }
        let schema = reference
            .strip_prefix('#')
            .and_then(|pointer| self.root.pointer(pointer))
            .ok_or_else(|| format!("{reference} is not within the schema"))?;
        let node = self.add(Node::Pending)?;
        self.definitions.insert(reference.to_owned(), node);
        references.push(reference);
        let definition = self.schema(schema, references, depth + 1)?;
        references.pop();
        self.nodes[node as usize] = Node::Sequence(vec![definition]);
        Ok(node)
    }

    /// The values of the type `kind` that `fields` describes.
    fn kind(
        &mut self,
        kind: &str,
        fields: Option<&'a Map<String, Value>>,
        depth: usize,
    ) -> Result<NodeId, String> {
        match kind {
            "object" => self.object(fields, depth),
            "array" => self.array(fields, depth),
            "string" => {
                let (minimum, maximum) = bounds_of(fields, "minLength", "maxLength")?;
                self.string(minimum, maximum)
            }
            "integer" => self.number(true),
            "number" => self.number(false),
            "boolean" => {
                let alternatives = vec![self.literal("true")?, self.literal("false")?];
                self.add(Node::Choice(alternatives))
            }
            "null" => self.literal("null"),
            _ => Err(format!("the type {kind} is not one of JSON")),
        }
    }

    fn object(
        &mut self,
        fields: Option<&'a Map<String, Value>>,
        depth: usize,
    ) -> Result<NodeId, String> {
        let get = |keyword| fields.and_then(|fields| fields.get(keyword));
        let properties = match get("properties") {
            None => None,
            Some(Value::Object(properties)) => Some(properties),
            Some(_) => return Err("properties is not an object".to_owned()),
        };
        let required: Vec<&str> = match get("required") {
            None => Vec::new(),
            Some(names) => names
                .as_array()
                .and_then(|names| names.iter().map(Value::as_str).collect())
                .ok_or("required is not a list of strings")?,
        };
        let mut members = Vec::new();
        for (name, schema) in properties.into_iter().flatten() {
            let value = self.schema(schema, &mut Vec::new(), depth + 1)?;
            let name_literal = self.literal(&Value::from(name.as_str()).to_string())?;
            let member = self.member(name_literal, value)?;
            members.push((member, required.contains(&name.as_str())));
        }
        for name in &required {
            if properties.is_none_or(|properties| !properties.contains_key(*name)) {
                let value = self.any()?;
                let name_literal = self.literal(&Value::from(*name).to_string())?;
                members.push((self.member(name_literal, value)?, true));
            }
        }
        let additional = match get("additionalProperties") {
            None if members.is_empty() => Some(self.any()?),
            None | Some(Value::Bool(false)) => None,
            Some(schema) => Some(self.schema(schema, &mut Vec::new(), depth + 1)?),
        };

        let comma = self.literal(",")?;
        let nothing = self.add(Node::Sequence(Vec::new()))?;
        // What may follow the members considered so far, from the last: if one
        // of them has occurred, and if none has.
        let (mut following, mut first) = (nothing, nothing);
        if let Some(value) = additional {
            let name = self.string(0, None)?;
            let member = self.member(name, value)?;
            let next = self.add(Node::Sequence(vec![comma, self.space, member]))?;
            following = self.repeat(next, 0, None);
            let some = self.add(Node::Sequence(vec![member, following]))?;
            first = self.add(Node::Choice(vec![nothing, some]))?;
        }
        for &(member, is_required) in members.iter().rev() {
            let with_first = self.add(Node::Sequence(vec![member, following]))?;
            let with_next = self.add(Node::Sequence(vec![comma, self.space, member, following]))?;
            if is_required {
                (following, first) = (with_next, with_first);
            } else {
                following = self.add(Node::Choice(vec![with_next, following]))?;
                first = self.add(Node::Choice(vec![with_first, first]))?;
            }
        }
        let start = self.literal("{")?;
        let end = self.literal("}")?;
        self.add(Node::Sequence(vec![
            start, self.space, first, self.space, end,
        ]))
    }

    /// A member of an object.
    fn member(&mut self, name: NodeId, value: NodeId) -> Result<NodeId, String> {
        let colon = self.literal(":")?;
        self.add(Node::Sequence(vec![name, colon, self.space, value]))
    }

    fn array(
        &mut self,
        fields: Option<&'a Map<String, Value>>,
        depth: usize,
    ) -> Result<NodeId, String> {
        let get = |keyword| fields.and_then(|fields| fields.get(keyword));
        let (minimum, maximum) = bounds_of(fields, "minItems", "maxItems")?;
        let mut leading = Vec::new();
        if let Some(schemas) = get("prefixItems") {
            let schemas = schemas.as_array().ok_or("prefixItems is not a list")?;
            for schema in schemas.iter().take(maximum.unwrap_or(usize::MAX)) {
                leading.push(self.schema(schema, &mut Vec::new(), depth + 1)?);
            }
        }
        let item = match get("items") {
            None if leading.is_empty() => Some(self.any()?),
            None | Some(Value::Bool(false)) => None,
            Some(schema) => Some(self.schema(schema, &mut Vec::new(), depth + 1)?),
        };
        // An array is shorter than its leading items only by `maxItems`.
        let is_optional = leading.is_empty() && minimum == 0;
        if leading.is_empty() && maximum != Some(0) {
            leading.extend(item);
        }
        if item.is_none() && minimum > leading.len() {
            return Err("minItems exceeds the items described".to_owned());
        }
        let nothing = self.add(Node::Sequence(Vec::new()))?;
        let comma = self.literal(",")?;
        let count = leading.len();
        let mut sequence = Vec::new();
        for (index, item) in leading.into_iter().enumerate() {
            if index > 0 {
                sequence.extend([comma, self.space]);
            }
            sequence.push(item);
        }
        if let Some(item) = item
            && count > 0
        {
            let next = self.add(Node::Sequence(vec![comma, self.space, item]))?;
            sequence.push(self.repeat(
                next,
                minimum.saturating_sub(count),
                maximum.map(|maximum| maximum - count),
            ));
        }
        let mut items = self.add(Node::Sequence(sequence))?;
        if is_optional {
            items = self.add(Node::Choice(vec![nothing, items]))?;
        }
        let start = self.literal("[")?;
        let end = self.literal("]")?;
        self.add(Node::Sequence(vec![
            start, self.space, items, self.space, end,
        ]))
    }
}

fn non_empty_list<'a>(value: &'a Value, keyword: &str) -> Result<&'a [Value], String> {
    value
        .as_array()
        .filter(|values| !values.is_empty())
        .map(Vec::as_slice)
        .ok_or_else(|| format!("{keyword} is not a list of at least one member"))
}

/// The numbers that `lower` and `upper` give, zero and no limit by default.
fn bounds_of(
    fields: Option<&Map<String, Value>>,
    lower: &str,
    upper: &str,
) -> Result<(usize, Option<usize>), String> {
    let read = |keyword: &str| match fields.and_then(|fields| fields.get(keyword)) {
        None => Ok(None),
        Some(value) => value
            .as_u64()
            .and_then(|value| u32::try_from(value).ok())
            .map(|value| Some(value as usize))
            .ok_or_else(|| format!("{keyword} is not a whole number below 2^32")),
    };
    let minimum = read(lower)?.unwrap_or(0);
    let maximum = read(upper)?;
    if maximum.is_some_and(|maximum| maximum < minimum) {
        return Err(format!("{lower} exceeds {upper}"));
    }
    Ok((minimum, maximum))
}

/// A symbol to be completed, and those that follow it.
#[derive(Debug)]
struct Frame {
    node: NodeId,
    /// Number of bytes, members or occurrences of the symbol that are
    /// complete.
    index: u32,
    depth: usize,
    /// Of this symbol and those that follow, by which equal derivations are
    /// recognised.
    hash: u64,
    next: Stack,
}

/// The symbols to be completed, none if the text is.
type Stack = Option<Arc<Frame>>;

fn stacked(node: NodeId, index: u32, next: Stack) -> Stack {
    let mut hasher = DefaultHasher::new();
    (node, index, next.as_ref().map(|next| next.hash)).hash(&mut hasher);
    Some(Arc::new(Frame {
        node,
        index,
        depth: next.as_ref().map_or(1, |next| next.depth + 1),
        hash: hasher.finish(),
        next,
    }))
}

/// The derivations of the text so far.
#[derive(Clone, Debug, Default)]
struct Derivations {
    /// Those that a byte may continue, each beginning with a set of bytes or a
    /// literal.
    unfinished: Vec<Arc<Frame>>,
    /// Whether the text conforms to the format.
    is_complete: bool,
}

impl AnswerFormat {
    fn start(&self) -> Derivations {
        self.expand(vec![stacked(self.root, 0, None)])
    }

    /// Replaces the first symbol of each of `stacks` until it is a set of bytes
    /// or a literal.
    fn expand(&self, mut stacks: Vec<Stack>) -> Derivations {
        let mut derivations = Derivations::default();
        let mut seen = HashSet::new();
        while let Some(stack) = stacks.pop() {
            let Some(frame) = stack else {
                derivations.is_complete = true;
                continue;
            };
            if frame.depth > STACK_DEPTH_LIMIT
                || seen.len() >= DERIVATION_LIMIT * 8
                || !seen.insert(frame.hash)
            {
                continue;
            }
            match &self.nodes[frame.node as usize] {
                Node::Byte(_) | Node::Literal(_) => {
                    if derivations.unfinished.len() < DERIVATION_LIMIT {
                        derivations.unfinished.push(frame);
                    }
                }
                Node::Sequence(members) => {
                    let index = frame.index as usize;
                    let Some(&member) = members.get(index) else {
                        stacks.push(frame.next.clone());
                        continue;
                    };
                    let next = if index + 1 < members.len() {
                        stacked(frame.node, frame.index + 1, frame.next.clone())
                    } else {
                        frame.next.clone()
                    };
                    stacks.push(stacked(member, 0, next));
                }
                Node::Choice(members) => stacks.extend(
                    members
                        .iter()
                        .map(|&member| stacked(member, 0, frame.next.clone())),
                ),
                Node::Repeat {
                    node,
                    minimum,
                    maximum,
                } => {
                    let count = frame.index as usize;
                    if count >= *minimum {
                        stacks.push(frame.next.clone());
                    }
                    if maximum.is_none_or(|maximum| count < maximum) {
                        // Without a maximum, occurrences beyond the minimum
                        // need not be distinguished.
                        let count = match maximum {
                            None => (count + 1).min(*minimum),
                            Some(_) => count + 1,
                        };
                        let next = stacked(frame.node, count as u32, frame.next.clone());
                        stacks.push(stacked(*node, 0, next));
                    }
                }
                Node::Pending => unreachable!("every definition has been compiled"),
            }
        }
        derivations
    }

    /// The derivations of the text extended by `byte`.
    fn advance(&self, derivations: &Derivations, byte: u8) -> Derivations {
        let mut stacks = Vec::new();
        for frame in &derivations.unfinished {
            match &self.nodes[frame.node as usize] {
                Node::Byte(set) if set.contains(byte) => stacks.push(frame.next.clone()),
                Node::Literal(bytes) if bytes[frame.index as usize] == byte => {
                    stacks.push(if frame.index as usize + 1 == bytes.len() {
                        frame.next.clone()
                    } else {
                        stacked(frame.node, frame.index + 1, frame.next.clone())
                    });
                }
                _ => {}
            }
        }
        self.expand(stacks)
    }

    /// The derivations of the text extended by `bytes`, `None` if there is
    /// none.
    fn advance_all(&self, derivations: &Derivations, bytes: &[u8]) -> Option<Derivations> {
        let mut derivations = derivations.clone();
        for &byte in bytes {
            derivations = self.advance(&derivations, byte);
            if derivations.unfinished.is_empty() && !derivations.is_complete {
                return None;
            }
        }
        Some(derivations)
    }
}

/// The text that each token of a vocabulary contributes to an answer.
#[derive(Debug)]
pub struct TokenTexts {
    bytes: Vec<Vec<u8>>,
    /// The tokens that end the generation.
    ends: Vec<bool>,
}

impl TokenTexts {
    /// The texts of the tokens of `tokeniser`.
    pub fn new(tokeniser: &Tokeniser) -> Self {
        let vocabulary = tokeniser.vocabulary();
        let tokens = 0..vocabulary.len() as TokenId;
        Self {
            bytes: tokens
                .clone()
                .map(|token| tokeniser.token_bytes(token, is_answer_tag(vocabulary.text(token))))
                .collect(),
            ends: tokens
                .map(|token| vocabulary.is_end_of_generation(token))
                .collect(),
        }
    }
}

/// Follows an answer and states which tokens may continue it.
#[derive(Clone, Debug)]
pub struct Constraint {
    format: Arc<AnswerFormat>,
    tokens: Arc<TokenTexts>,
    derivations: Derivations,
    /// The reasoning so far, or as much of its end as may begin the tag that
    /// closes it; `None` once the answer has begun.
    reasoning: Option<Vec<u8>>,
}

impl Constraint {
    /// Restricts an answer to `format`. The reasoning that the prompt has
    /// opened, if `is_reasoning`, precedes the answer and is not restricted.
    pub fn new(format: AnswerFormat, tokens: Arc<TokenTexts>, is_reasoning: bool) -> Self {
        let derivations = format.start();
        Self {
            format: Arc::new(format),
            tokens,
            derivations,
            reasoning: is_reasoning.then(Vec::new),
        }
    }

    /// Whether every token is admitted at present.
    pub(crate) fn is_waiting(&self) -> bool {
        self.reasoning.is_some()
    }

    /// Whether `token` can continue the answer, or end it.
    pub(crate) fn admits(&self, token: TokenId) -> bool {
        let index = token as usize;
        if self.is_waiting() {
            return true;
        }
        if self.tokens.ends.get(index).copied().unwrap_or(false) {
            return self.derivations.is_complete;
        }
        self.tokens.bytes.get(index).is_some_and(|bytes| {
            !bytes.is_empty() && self.format.advance_all(&self.derivations, bytes).is_some()
        })
    }

    /// Whether each of the `count` tokens of the vocabulary is admitted.
    pub(crate) fn admitted(&self, count: usize) -> Vec<bool> {
        // Few first bytes are admitted outside a string, by which most tokens
        // are dismissed.
        let first: Vec<bool> = (0..=u8::MAX)
            .map(|byte| {
                self.format
                    .advance_all(&self.derivations, &[byte])
                    .is_some()
            })
            .collect();
        (0..count)
            .into_par_iter()
            .map(|token| {
                let begins =
                    |bytes: &Vec<u8>| bytes.first().is_none_or(|&byte| first[byte as usize]);
                self.is_waiting()
                    || self.tokens.bytes.get(token).is_some_and(begins)
                        && self.admits(token as TokenId)
            })
            .collect()
    }

    /// A token that ends the generation.
    pub(crate) fn end_of_generation(&self) -> Option<TokenId> {
        let index = self.tokens.ends.iter().position(|&ends| ends)?;
        Some(index as TokenId)
    }

    /// Extends the answer by `token`, which is admitted.
    pub(crate) fn follow(&mut self, token: TokenId) {
        let Some(bytes) = self.tokens.bytes.get(token as usize) else {
            return;
        };
        let answer = match &mut self.reasoning {
            None => bytes.clone(),
            Some(reasoning) => {
                reasoning.extend(bytes);
                let tag = REASONING_END.as_bytes();
                let Some(start) = reasoning.windows(tag.len()).position(|part| part == tag) else {
                    reasoning.drain(..reasoning.len().saturating_sub(tag.len() - 1));
                    return;
                };
                let answer = reasoning.split_off(start + tag.len());
                self.reasoning = None;
                answer
            }
        };
        if let Some(derivations) = self.format.advance_all(&self.derivations, &answer) {
            self.derivations = derivations;
        }
    }
}

#[cfg(test)]
mod tests;
