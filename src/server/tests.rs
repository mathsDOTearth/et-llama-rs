use std::io::{Read, Write};
use std::net::SocketAddr;

use super::*;
use crate::generation::tests::{END, Scripted, tokeniser};

/// Reasoning opened by the prompt is not among the tokens of the vocabulary,
/// so that the template leaves it to the text.
const TEMPLATE: &str = "{% for m in messages %}{% if m.role == 'user' %}a{{ m.content }}b\
    {% elif m.role == 'system' %}{{ m.content }}{% else %}{{ m.content }}{% endif %}{% endfor %}\
    {% if enable_thinking %}e{% endif %}";

fn description() -> ModelDescription {
    ModelDescription {
        name: "Model-Q8_0".to_owned(),
        is_on_device: true,
        context_length: 0,
        details: json!({}),
        metadata: json!({}),
        size: 5,
        modified: UNIX_EPOCH,
        template: String::new(),
    }
}

/// Serves a model that generates `script`, in a thread that ends with the
/// tests.
fn start(script: &[TokenId], capacity: usize) -> SocketAddr {
    serve(Scripted::new(script, capacity))
}

/// Serves a model evaluated by `sequence`, as [`start`] does.
fn serve(sequence: Scripted) -> SocketAddr {
    serve_conversations(sequence, 1)
}

/// [`serve`], with the state of `conversation_count` conversations retained.
fn serve_conversations(mut sequence: Scripted, conversation_count: usize) -> SocketAddr {
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let address = listener.local_addr().unwrap();
    std::thread::spawn(move || {
        let tokeniser = tokeniser();
        let template = ChatTemplate::new(TEMPLATE, "", "").unwrap();
        let server = Server {
            description: description(),
            tokeniser: &tokeniser,
            template: Some(&template),
            defaults: Defaults::default(),
            conversation_count,
        };
        server.serve(&listener, &mut sequence, &mut |_| {})
    });
    address
}

/// Sends a request; returns the status, the header and the body, with the
/// chunks joined.
fn send(address: SocketAddr, request: &str) -> (u16, String, String) {
    let mut connection = TcpStream::connect(address).unwrap();
    connection.write_all(request.as_bytes()).unwrap();
    let mut response = String::new();
    connection.read_to_string(&mut response).unwrap();
    let (head, body) = response.split_once("\r\n\r\n").unwrap();
    let status = head.split(' ').nth(1).unwrap().parse().unwrap();
    let mut body = body.to_owned();
    if head.contains("Transfer-Encoding: chunked") {
        let mut chunks = body.as_str();
        let mut joined = String::new();
        loop {
            let (length, rest) = chunks.split_once("\r\n").unwrap();
            let length = usize::from_str_radix(length, 16).unwrap();
            if length == 0 {
                assert_eq!(rest, "\r\n");
                break;
            }
            joined.push_str(&rest[..length]);
            chunks = rest[length..].strip_prefix("\r\n").unwrap();
        }
        body = joined;
    }
    (status, head.to_owned(), body)
}

fn post(address: SocketAddr, path: &str, body: &Value) -> (u16, Vec<Value>) {
    let body = body.to_string();
    let (status, _, body) = send(
        address,
        &format!(
            "POST {path} HTTP/1.1\r\nHost: localhost\r\nContent-Length: {}\r\n\r\n{body}",
            body.len()
        ),
    );
    let lines = body.lines().map(|line| serde_json::from_str(line).unwrap());
    (status, lines.collect())
}

#[test]
fn chat_is_streamed_and_continued() {
    let address = start(&[2, 3, END, 4, END], 20);
    let question = json!({"role": "user", "content": "e"});
    let (status, lines) = post(
        address,
        "/api/chat",
        &json!({"model": "model-q8_0:latest", "messages": [question]}),
    );
    assert_eq!(status, 200);
    assert_eq!(lines.len(), 3);
    assert_eq!(
        lines[0]["message"],
        json!({"role": "assistant", "content": "c"})
    );
    assert_eq!(lines[0]["done"], false);
    assert_eq!(lines[1]["message"]["content"], "d");
    assert_eq!(lines[2]["message"]["content"], "");
    assert_eq!(lines[2]["done"], true);
    assert_eq!(lines[2]["done_reason"], "stop");
    assert_eq!(lines[2]["prompt_eval_count"], 3);
    assert_eq!(lines[2]["prompt_eval_cached_count"], 0);
    assert_eq!(lines[2]["eval_count"], 2);
    assert_eq!(lines[2]["model"], "model-q8_0:latest");

    // "aeb", "cd" and then "adb", of which the first five are evaluated.
    let (_, lines) = post(
        address,
        "/api/chat",
        &json!({"model": "Model-Q8_0", "stream": false, "messages": [
            question, {"role": "assistant", "content": "cd"}, {"role": "user", "content": "d"},
        ]}),
    );
    assert_eq!(lines.len(), 1);
    assert_eq!(lines[0]["message"]["content"], "e");
    assert_eq!(lines[0]["prompt_eval_count"], 8);
    assert_eq!(lines[0]["prompt_eval_cached_count"], 5);
}

#[test]
fn conversations_alternate() {
    // The numbers of prompt tokens taken from the cache by two conversations of
    // two questions each, in alternation.
    let cached = |conversation_count| {
        let sequence = Scripted::new(&[2, 3, END].repeat(4), 20);
        let address = serve_conversations(sequence, conversation_count);
        let mut conversations =
            ["e", "d"].map(|text| vec![json!({"role": "user", "content": text})]);
        let mut counts = Vec::new();
        for _ in 0..2 {
            for messages in &mut conversations {
                let body = json!({"model": "Model-Q8_0", "stream": false, "messages": messages});
                let (status, lines) = post(address, "/api/chat", &body);
                assert_eq!(status, 200);
                assert_eq!(lines[0]["message"]["content"], "cd");
                counts.push(lines[0]["prompt_eval_cached_count"].as_u64().unwrap());
                messages.push(lines[0]["message"].clone());
                messages.push(json!({"role": "user", "content": "c"}));
            }
        }
        counts
    };
    assert_eq!(cached(1), [0, 0, 0, 0]);
    assert_eq!(cached(2), [0, 0, 5, 5]);
}

#[test]
fn generation_applies_the_options() {
    let address = start(&[0, 1, 2, 3, 0, 1, 2, END, 3, END], 20);
    let generate = |fields: Value| {
        let mut body = json!({"model": "Model-Q8_0", "prompt": "e", "stream": false});
        body.as_object_mut()
            .unwrap()
            .extend(fields.as_object().unwrap().clone());
        let (status, mut lines) = post(address, "/api/generate", &body);
        assert_eq!((status, lines.len()), (200, 1));
        lines.remove(0)
    };
    // Four tokens are drawn from the script, of which the last completes the
    // stop sequence.
    let stopped = generate(json!({"options": {"stop": ["cd", "ce"]}}));
    assert_eq!(stopped["response"], "ab");
    assert_eq!(stopped["done_reason"], "stop");
    assert_eq!(stopped["prompt_eval_count"], 3);
    let limited = generate(json!({"options": {"num_predict": 2}}));
    assert_eq!(limited["response"], "ab");
    assert_eq!(limited["done_reason"], "length");
    // An unfinished stop sequence belongs to the text.
    let unfinished = generate(json!({"options": {"stop": "cd", "num_predict": -1}}));
    assert_eq!(unfinished["response"], "c");
    let raw = generate(json!({"raw": true}));
    assert_eq!(raw["response"], "d");
    assert_eq!(raw["prompt_eval_count"], 1);
    let load = generate(json!({"prompt": ""}));
    assert_eq!(load["done_reason"], "load");
}

/// Passes `pieces` of an answer in which tools are offered to a reply on a
/// connection; returns the objects that the client receives.
fn reply_with_calls(pieces: &[&str], is_streamed: bool) -> Vec<Value> {
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let mut client = TcpStream::connect(listener.local_addr().unwrap()).unwrap();
    let (mut connection, _) = listener.accept().unwrap();
    let tools = Tools::new(&[json!({"function": {
        "name": "f",
        "parameters": {"properties": {"n": {"type": "integer"}}},
    }})])
    .unwrap();
    let mut reply = Reply {
        connection: &mut connection,
        origin: None,
        endpoint: Endpoint::Chat,
        model: "m",
        is_streamed,
        is_begun: false,
        reasoning: String::new(),
        content: String::new(),
        calls: Vec::new(),
        call_count: 0,
    };
    let mut writer = AnswerWriter {
        splitter: Some(AnswerSplitter::new("<think>")),
        calls: Some(CallReader::new(&tools)),
    };
    for piece in pieces {
        writer.push(&mut reply, piece).unwrap();
    }
    writer.finish(&mut reply).unwrap();
    reply.finish("stop", Map::new()).unwrap();
    drop(connection);
    let mut response = String::new();
    client.read_to_string(&mut response).unwrap();
    response
        .lines()
        .filter(|line| line.starts_with('{'))
        .map(|line| serde_json::from_str(line).unwrap())
        .collect()
}

#[test]
fn calls_of_tools_are_returned_apart_from_the_text() {
    let call = "<tool_call>\n<function=f>\n<parameter=n>\n2\n</parameter>\n</function>\n";
    let pieces = [
        "why <tool_call>",
        "\n</think>\n\nI look.\n\n",
        call,
        "</tool_call>",
        "\n",
        call,
        "</tool_call>",
    ];
    let check_calls = |calls: &[&Value]| {
        assert_eq!(calls.len(), 2);
        for (index, call) in calls.iter().enumerate() {
            assert_eq!(
                call["function"],
                json!({"index": index, "name": "f", "arguments": {"n": 2}})
            );
        }
        assert_ne!(calls[0]["id"], calls[1]["id"]);
    };

    let whole = reply_with_calls(&pieces, false);
    assert_eq!(whole.len(), 1);
    let message = &whole[0]["message"];
    assert_eq!(message["thinking"], "why <tool_call>");
    assert_eq!(message["content"], "I look.");
    let calls = message["tool_calls"].as_array().unwrap();
    check_calls(&calls.iter().collect::<Vec<_>>());

    let lines = reply_with_calls(&pieces, true);
    let calls: Vec<&Value> = lines
        .iter()
        .filter_map(|line| line["message"]["tool_calls"].as_array())
        .flatten()
        .collect();
    check_calls(&calls);
    let content: String = lines
        .iter()
        .filter_map(|line| line["message"]["content"].as_str())
        .collect();
    assert_eq!(content, "I look.");
    assert_eq!(lines.last().unwrap()["done"], true);
}

#[test]
fn requests_not_supported_are_refused() {
    let address = start(&[], 8);
    let message = json!([{"role": "user", "content": "a"}]);
    for (fields, status) in [
        (json!({}), 400),
        (json!({"model": "other"}), 404),
        (json!({"model": "Model-Q8_0", "messages": 1}), 400),
        (
            json!({"model": "Model-Q8_0", "messages": [{"role": "other"}]}),
            400,
        ),
        (
            json!({"model": "Model-Q8_0", "messages": message, "tools": [1]}),
            400,
        ),
        (
            // The template does not set out tools.
            json!({"model": "Model-Q8_0", "messages": message, "tools": [
                {"type": "function", "function": {"name": "f"}},
            ]}),
            400,
        ),
        (
            json!({"model": "Model-Q8_0", "messages": [
                {"role": "assistant", "tool_calls": [{"function": {"arguments": {}}}]},
            ]}),
            400,
        ),
        (
            json!({"model": "Model-Q8_0", "messages": message, "format": "xml"}),
            400,
        ),
        (
            json!({"model": "Model-Q8_0", "messages": message, "format": {"type": "date"}}),
            400,
        ),
        (
            json!({"model": "Model-Q8_0", "messages": message, "options": {"temperature": -1}}),
            400,
        ),
        (
            json!({"model": "Model-Q8_0", "messages": [{"role": "user", "content": "aaaaaa"}]}),
            400,
        ),
    ] {
        let (received, lines) = post(address, "/api/chat", &fields);
        assert_eq!(received, status, "{fields}");
        assert!(lines[0]["error"].is_string());
    }
    // An empty list of tools and a null format request nothing.
    let load = json!({"model": "Model-Q8_0", "messages": [], "tools": [], "format": null});
    assert_eq!(post(address, "/api/chat", &load).0, 200);
}

#[test]
fn model_is_described() {
    let address = start(&[], 8);
    let get =
        |path: &str, field: &str| send(address, &format!("GET {path} HTTP/1.1\r\n{field}\r\n"));
    let (status, _, body) = get("/api/tags", "");
    let tags: Value = serde_json::from_str(&body).unwrap();
    assert_eq!(status, 200);
    assert_eq!(tags["models"][0]["name"], "Model-Q8_0");
    assert_eq!(
        tags["models"][0]["modified_at"],
        "1970-01-01T00:00:00.000000Z"
    );
    assert_eq!(get("/api/chat", "").0, 405);
    assert_eq!(get("/api/push", "").0, 404);
    assert_eq!(get("/", "Origin: http://example.org\r\n").0, 403);
    let (status, head, _) = get("/", "Origin: http://localhost:3000\r\n");
    assert_eq!(status, 200);
    assert!(head.contains("Access-Control-Allow-Origin: http://localhost:3000"));
    let processes: Value = serde_json::from_str(&get("/api/ps", "").2).unwrap();
    assert_eq!(processes["models"][0]["context_length"], 8);
    assert_eq!(processes["models"][0]["size_vram"], 5);
    let pull = json!({"model": "Model-Q8_0"});
    let (status, lines) = post(address, "/api/pull", &pull);
    assert_eq!((status, &lines[0]["status"]), (200, &json!("success")));
    assert_eq!(
        post(address, "/api/pull", &json!({"model": "other"})).0,
        404
    );
    // As the command line of Ollama writes it.
    let show = json!({"model": "", "name": "Model-Q8_0"});
    let (status, lines) = post(address, "/api/show", &show);
    assert_eq!(
        (status, &lines[0]["capabilities"]),
        (200, &json!(["completion"]))
    );
}

#[test]
fn departed_client_ends_its_generation() {
    // The whole script would take 10 s.
    let mut sequence = Scripted::new(&[2; 5_000], 6_000);
    sequence.delay = Duration::from_millis(2);
    let address = serve(sequence);
    let body = r#"{"model":"Model-Q8_0","prompt":"e"}"#;
    let request = format!(
        "POST /api/generate HTTP/1.1\r\nContent-Length: {}\r\n\r\n{body}",
        body.len()
    );
    let mut departing = TcpStream::connect(address).unwrap();
    departing.write_all(request.as_bytes()).unwrap();
    departing.read_exact(&mut [0; 200]).unwrap();
    drop(departing);
    let start = Instant::now();
    let limited = json!({"model": "Model-Q8_0", "prompt": "e", "options": {"num_predict": 1}});
    let (status, lines) = post(address, "/api/generate", &limited);
    assert_eq!((status, &lines[0]["response"]), (200, &json!("c")));
    assert!(start.elapsed() < Duration::from_secs(5));
}

#[test]
fn text_ends_before_the_first_stop_sequence() {
    let sequences = ["\n\n".to_owned(), "User:".to_owned()];
    let run = |pieces: &[&str]| {
        let mut filter = StopFilter {
            sequences: &sequences,
            pending: String::new(),
        };
        let mut text = String::new();
        for piece in pieces {
            let (determined, is_stopped) = filter.push(piece);
            text.push_str(&determined);
            if is_stopped {
                return (text, true);
            }
        }
        (text + &filter.pending, false)
    };
    assert_eq!(
        run(&["a\n", "b U", "ser", ": c"]),
        ("a\nb ".to_owned(), true)
    );
    assert_eq!(run(&["a User:\n\n"]), ("a ".to_owned(), true));
    assert_eq!(
        run(&["a\n", "\u{e9}Use"]),
        ("a\n\u{e9}Use".to_owned(), false)
    );
}

#[test]
fn names_and_times_are_written() {
    assert_eq!(without_part_number("Q-00001-of-00003"), "Q");
    assert_eq!(without_part_number("Q-1-of-3"), "Q-1-of-3");
    assert_eq!(quantisation_of("Qwen4-35B-A3B-Q4_K_M"), "Q4_K_M");
    assert_eq!(quantisation_of("qwen2.5-0.5b-instruct-q8_0"), "Q8_0");
    assert_eq!(quantisation_of("Qwen3"), "");
    for (seconds, text) in [
        (951_827_696, "2000-02-29T12:34:56.000000Z"),
        (1_798_761_599, "2026-12-31T23:59:59.000000Z"),
        (1_798_761_600, "2027-01-01T00:00:00.000000Z"),
    ] {
        assert_eq!(timestamp(UNIX_EPOCH + Duration::from_secs(seconds)), text);
    }
}

#[test]
fn answer_is_restricted_to_the_format() {
    // The vocabulary holds the letters a to e alone, by which no JSON can be
    // written: the answer to a restricted request ends at once.
    let address = start(&[0, 1, 0, 1, END], 20);
    let request = |format: Value| {
        let body = json!({"model": "Model-Q8_0", "prompt": "e", "stream": false, "format": format});
        let (status, mut lines) = post(address, "/api/generate", &body);
        assert_eq!(status, 200);
        lines.remove(0)["response"].take()
    };
    assert_eq!(request(json!("json")), "");
    assert_eq!(request(json!({"type": "integer"})), "");
    assert_eq!(request(json!("")), "ab");
}
