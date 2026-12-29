use serde_json::json;

use super::*;
use crate::generation::tests::{END, tokeniser};
use crate::sampler::{Sampler, SamplerSettings};

/// Whether `text` conforms to `format`, and whether it begins one that does.
fn examine(format: &AnswerFormat, text: &str) -> (bool, bool) {
    match format.advance_all(&format.start(), text.as_bytes()) {
        Some(derivations) => (derivations.is_complete, true),
        None => (false, false),
    }
}

fn check(schema: &Value, conforming: &[&str], others: &[&str]) {
    let format = AnswerFormat::from_schema(schema).unwrap();
    for text in conforming {
        assert_eq!(examine(&format, text), (true, true), "{schema}: {text}");
        assert!(serde_json::from_str::<Value>(text).is_ok(), "{text}");
    }
    for text in others {
        assert!(!examine(&format, text).0, "{schema}: {text}");
    }
}

#[test]
fn any_object_is_json() {
    let format = AnswerFormat::json();
    for text in [
        "{}",
        "{ }",
        "\n\n{\n  \"a\": [1, -0.5e+3, true, null, {\"b\": \"\"}],\n  \"c\": \"\\u00e9\\n\u{e9}\u{20ac}\u{1f600}\"\n}",
        "{\"a\":[],\"a b\":[[\n]]}",
    ] {
        assert_eq!(examine(&format, text), (true, true), "{text}");
        assert!(serde_json::from_str::<Value>(text).is_ok(), "{text}");
    }
    for text in [
        "[",
        "Here",
        "{,",
        "{\"a\" 1",
        "{\"a\":01",
        "{\"a\":1,}",
        "{\"a\":+",
        "{\"\\x",
        "{\"\n",
        "{}}",
        "{} ",
        "{\"a\":1.}",
        "{\"a\":tru}",
        "{a",
        "{   ",
        "{\"a\":-,",
    ] {
        assert_eq!(examine(&format, text), (false, false), "{text}");
    }
    // The beginning of a text is admitted and does not conform.
    assert_eq!(examine(&format, "{\"a\":tr"), (false, true));
    // Characters that are not UTF-8: a surrogate, and one encoded at length.
    for bytes in [&b"{\"\xed\xa0"[..], b"{\"\xc0", b"{\"\xe0\x80", b"{\"\x80"] {
        assert!(format.advance_all(&format.start(), bytes).is_none());
    }
}

#[test]
fn schemas_restrict_values() {
    check(
        &json!({"type": "object", "required": ["a", "c"], "properties": {
            "a": {"type": "integer"}, "b": {"type": "string"}, "c": {"type": "number"},
        }}),
        &[
            "{\"a\": 1, \"b\": \"x\", \"c\": 2.5}",
            "{\"a\":-10,\"c\":0}",
        ],
        &[
            "{\"a\": 1}",
            "{\"c\": 1, \"a\": 1}",
            "{\"a\": 1.5, \"c\": 1}",
            "{\"a\": 1, \"c\": 1, \"d\": 1}",
            "{}",
            "{\"a\": 1, \"b\": \"x\", \"b\": \"x\", \"c\": 1}",
        ],
    );
    check(
        &json!({"properties": {"a": {"type": "null"}, "b": {"type": "boolean"}}}),
        &[
            "{}",
            "{\"b\": true}",
            "{\"a\": null}",
            "{\"a\": null, \"b\": false}",
        ],
        &["{, \"b\": true}", "{\"a\": null, }", "null"],
    );
    check(
        &json!({"properties": {"a": true}, "additionalProperties": {"type": "integer"}}),
        &["{}", "{\"z\": 1}", "{\"a\": [\"x\"], \"y\": 1, \"z\": 2}"],
        &["{\"z\": \"x\"}"],
    );
    // A required property that is not described.
    check(
        &json!({"type": "object", "required": ["a\"b"]}),
        &["{\"a\\\"b\": 1}"],
        &["{}"],
    );
    check(
        &json!({"type": "array", "items": {"enum": ["x", 1, null]}, "minItems": 1, "maxItems": 3}),
        &["[\"x\"]", "[1, null, \"x\"]"],
        &["[]", "[2]", "[1, 1, 1, 1]", "[1,]"],
    );
    check(&json!({"type": "array", "maxItems": 0}), &["[]"], &["[1]"]);
    check(
        &json!({"type": "array", "minItems": 2}),
        &["[1, 2]", "[1, 2, 3]"],
        &["[]", "[1]"],
    );
    check(
        &json!({"type": "array", "prefixItems": [{"type": "integer"}, {"type": "string"}],
            "minItems": 2, "maxItems": 2}),
        &["[1, \"x\"]"],
        &["[1]", "[1, 2]", "[1, \"x\", 1]"],
    );
    check(
        &json!({"type": "string", "minLength": 1, "maxLength": 2}),
        &["\"a\"", "\"\u{e9}\\n\""],
        &["\"\"", "\"abc\""],
    );
    check(
        &json!({"type": ["string", "null"]}),
        &["null", "\"\""],
        &["1"],
    );
    check(&json!({"const": {"a": [1]}}), &["{\"a\":[1]}"], &["{}"]);
    check(&json!({}), &["1", "\"x\"", "[{}]"], &["", "x"]);
}

#[test]
fn references_are_followed() {
    let tree = json!({
        "$defs": {"tree": {"type": "object", "required": ["value"], "properties": {
            "value": {"type": "integer"},
            "next": {"anyOf": [{"$ref": "#/$defs/tree"}, {"type": "null"}]},
        }}},
        "$ref": "#/$defs/tree",
    });
    check(
        &tree,
        &["{\"value\": 1, \"next\": {\"value\": 2, \"next\": null}}"],
        &["{\"value\": 1, \"next\": 2}"],
    );
    for schema in [
        json!({"$ref": "#"}),
        json!({"anyOf": [{"type": "null"}, {"$ref": "#"}]}),
        json!({"$ref": "#/$defs/a", "$defs": {
            "a": {"allOf": [{"$ref": "#/$defs/b"}]}, "b": {"$ref": "#/$defs/a"},
        }}),
        json!({"$ref": "http://example.org/schema"}),
        json!({"$ref": "#/$defs/a"}),
        json!({"type": "date"}),
        json!({"enum": []}),
        json!({"type": "string", "minLength": 2, "maxLength": 1}),
        json!({"type": "array", "prefixItems": [true], "minItems": 2}),
        json!({"allOf": [{}, {}]}),
        json!(false),
        json!("object"),
    ] {
        assert!(AnswerFormat::from_schema(&schema).is_err(), "{schema}");
    }
    let mut nested = json!({"type": "null"});
    for _ in 0..=SCHEMA_DEPTH_LIMIT {
        nested = json!({"type": "array", "items": nested});
    }
    assert!(AnswerFormat::from_schema(&nested).is_err());
}

#[test]
fn keywords_without_effect_are_listed() {
    let schema = json!({"title": "T", "properties": {
        "a": {"type": "integer", "minimum": 1, "description": "d"},
        "b": {"type": "string", "pattern": "^x"},
    }});
    let format = AnswerFormat::from_schema(&schema).unwrap();
    assert_eq!(format.disregarded(), ["minimum", "pattern"]);
}

#[test]
fn ambiguity_and_nesting_are_bounded() {
    // Each level may be derived in two ways, so that the derivations of a
    // nested text would double with each.
    let schema = json!({"anyOf": [
        {"type": "array", "items": {"$ref": "#"}},
        {"type": "array", "items": {"$ref": "#"}, "maxItems": 5},
    ]});
    let format = AnswerFormat::from_schema(&schema).unwrap();
    let mut derivations = format.start();
    for _ in 0..60 {
        derivations = format.advance(&derivations, b'[');
        assert!(derivations.unfinished.len() <= DERIVATION_LIMIT);
    }
    assert!(!derivations.unfinished.is_empty());

    let format = AnswerFormat::json();
    let text = format!("{{\"a\":{}", "[".repeat(STACK_DEPTH_LIMIT));
    assert_eq!(examine(&format, &text), (false, false));
    let text = format!("{{\"a\":{}{}}}", "[".repeat(100), "]".repeat(100));
    assert_eq!(examine(&format, &text), (true, true));
}

/// The tokens "a" to "e", of which strings consist, cannot form JSON, so that
/// the texts are given here.
fn texts(texts: &[&str]) -> Arc<TokenTexts> {
    Arc::new(TokenTexts {
        bytes: texts.iter().map(|text| text.as_bytes().to_vec()).collect(),
        ends: texts.iter().map(|text| text.is_empty()).collect(),
    })
}

/// The text of the answer that `sampler` chooses given `logits` at every
/// position.
fn generate(sampler: &mut Sampler, tokens: &TokenTexts, logits: &[f32]) -> String {
    let mut text = Vec::new();
    for _ in 0..100 {
        let token = sampler.sample(logits);
        if tokens.ends[token as usize] {
            break;
        }
        text.extend(&tokens.bytes[token as usize]);
        sampler.accept_generated(token);
    }
    String::from_utf8(text).unwrap()
}

#[test]
fn choices_conform_to_the_format() {
    // In descending order of their logits, so that the choice without a format
    // would be the first.
    let tokens = texts(&[
        "Paris",
        "is",
        "the",
        "of",
        " a",
        "b",
        "c",
        "d",
        "e",
        "f",
        "\"}",
        "\"name\": \"",
        "{",
        "}",
        "",
    ]);
    let schema = json!({"properties": {"name": {"type": "string", "maxLength": 12}},
        "required": ["name"]});
    let logits: Vec<f32> = (0..tokens.bytes.len())
        .map(|index| -(index as f32))
        .collect();
    let constraint = |is_reasoning| {
        let format = AnswerFormat::from_schema(&schema).unwrap();
        Constraint::new(format, Arc::clone(&tokens), is_reasoning)
    };
    let mut sampler = Sampler::new(SamplerSettings::default(), 1).unwrap();
    // The tokens of the prompt are not of the answer.
    sampler.constrain(constraint(false));
    sampler.accept(0);
    // Twelve characters, after which only the end of the string conforms.
    let text = generate(&mut sampler, &tokens, &logits);
    assert_eq!(text, "{\"name\": \"ParisParisis\"}");

    for seed in 0..50 {
        let settings = SamplerSettings {
            temperature: 5.0,
            top_p: 0.9,
            ..SamplerSettings::default()
        };
        let mut sampler = Sampler::new(settings, seed).unwrap();
        sampler.constrain(constraint(false));
        let text = generate(&mut sampler, &tokens, &logits);
        let value: Value = serde_json::from_str(&text).unwrap();
        assert!(
            value["name"].as_str().unwrap().chars().count() <= 12,
            "{text}"
        );
    }
}

#[test]
fn reasoning_is_not_restricted() {
    let tokens = texts(&["why", "</thi", "nk>", "\n\n", "{}", ""]);
    let mut constraint = Constraint::new(AnswerFormat::json(), Arc::clone(&tokens), true);
    for token in [0, 5, 1] {
        assert!(constraint.is_waiting() && constraint.admits(token));
        constraint.follow(token);
    }
    constraint.follow(2);
    assert!(!constraint.is_waiting());
    let admitted = [false, false, false, true, true, false];
    assert_eq!(constraint.admitted(6), admitted);
    constraint.follow(3);
    constraint.follow(4);
    assert_eq!(
        constraint.admitted(6),
        [false, false, false, false, false, true]
    );
    assert_eq!(constraint.end_of_generation(), Some(5));
}

#[test]
fn texts_are_those_of_the_vocabulary() {
    let texts = TokenTexts::new(&tokeniser());
    assert_eq!(texts.bytes[0], b"a");
    assert!(texts.ends[END as usize] && !texts.ends[0]);
}
