//! The part of HTTP/1.1 that the server requires: one request per connection,
//! with a body of declared length, and a response that is either whole or
//! sent in chunks as it is generated.

use std::io::{self, BufRead, BufReader, Read, Write};
use std::net::{IpAddr, SocketAddr, TcpStream};
use std::time::Duration;

/// Largest size of the request line and the header fields together.
const HEAD_LIMIT: u64 = 16 << 10;

/// Largest size of a request body, which exceeds the text of any context.
const BODY_LIMIT: u64 = 16 << 20;

/// Longest wait for the client to send, or to accept, more data.
const CLIENT_TIMEOUT: Duration = Duration::from_secs(30);

/// A request that has been read.
#[derive(Debug, Default)]
pub(super) struct Request {
    pub method: String,
    /// The path of the target, without its query.
    pub path: String,
    pub host: Option<String>,
    /// The origin of the web page that made the request, sent by browsers.
    pub origin: Option<String>,
    pub body: Vec<u8>,
}

/// A request that is not served, with the status and the reason reported.
#[derive(Debug, PartialEq, Eq)]
pub(super) struct Refusal {
    pub status: u16,
    pub reason: String,
}

impl Refusal {
    pub fn new(status: u16, reason: impl Into<String>) -> Self {
        Self {
            status,
            reason: reason.into(),
        }
    }
}

/// Bounds the waits for the client of `stream`.
pub(super) fn set_timeouts(stream: &TcpStream) -> io::Result<()> {
    stream.set_read_timeout(Some(CLIENT_TIMEOUT))?;
    stream.set_write_timeout(Some(CLIENT_TIMEOUT))
}

/// Reads one request from `connection`. The outer error is a failure of the
/// connection, on which nothing can be reported.
pub(super) fn read_request(
    connection: &mut (impl Read + Write),
) -> io::Result<Result<Request, Refusal>> {
    let mut reader = BufReader::new(connection);
    let mut request = Request::default();
    let mut content_length: Option<u64> = None;
    let mut awaits_continue = false;
    let mut remaining = HEAD_LIMIT;
    let mut first = true;
    loop {
        let mut line = Vec::new();
        let length = reader
            .by_ref()
            .take(remaining)
            .read_until(b'\n', &mut line)?;
        remaining -= length as u64;
        if line.last() != Some(&b'\n') {
            if remaining == 0 {
                return Ok(Err(Refusal::new(
                    431,
                    "the header of the request is too long",
                )));
            }
            return Err(io::ErrorKind::UnexpectedEof.into());
        }
        let Ok(line) = std::str::from_utf8(&line) else {
            return Ok(Err(Refusal::new(400, "the header is not UTF-8")));
        };
        let line = line.trim_end_matches(['\r', '\n']);
        if first {
            first = false;
            let mut parts = line.split(' ');
            let (Some(method), Some(target), Some(version), None) =
                (parts.next(), parts.next(), parts.next(), parts.next())
            else {
                return Ok(Err(Refusal::new(400, "malformed request line")));
            };
            if !version.starts_with("HTTP/1.") {
                return Ok(Err(Refusal::new(505, "HTTP/1.1 is served")));
            }
            request.method = method.to_owned();
            request.path = target.split('?').next().unwrap_or_default().to_owned();
            continue;
        }
        if line.is_empty() {
            break;
        }
        let Some((name, value)) = line.split_once(':') else {
            return Ok(Err(Refusal::new(400, "malformed header field")));
        };
        let value = value.trim();
        match name.to_ascii_lowercase().as_str() {
            "host" => request.host = Some(value.to_owned()),
            "origin" => request.origin = Some(value.to_owned()),
            "expect" => awaits_continue = value.eq_ignore_ascii_case("100-continue"),
            "transfer-encoding" => {
                return Ok(Err(Refusal::new(411, "a Content-Length is required")));
            }
            "content-length" => {
                let Ok(length) = value.parse() else {
                    return Ok(Err(Refusal::new(400, "malformed Content-Length")));
                };
                if content_length.is_some_and(|earlier| earlier != length) {
                    return Ok(Err(Refusal::new(400, "contradictory Content-Length")));
                }
                content_length = Some(length);
            }
            _ => {}
        }
    }
    let content_length = content_length.unwrap_or(0);
    if content_length > BODY_LIMIT {
        return Ok(Err(Refusal::new(
            413,
            "the body of the request is too long",
        )));
    }
    if awaits_continue && content_length > 0 {
        reader
            .get_mut()
            .write_all(b"HTTP/1.1 100 Continue\r\n\r\n")?;
    }
    reader.take(content_length).read_to_end(&mut request.body)?;
    if (request.body.len() as u64) < content_length {
        return Err(io::ErrorKind::UnexpectedEof.into());
    }
    Ok(Ok(request))
}

/// The host in an authority, such as `localhost:11434` or `[::1]`.
fn host_of(authority: &str) -> &str {
    if let Some(bracketed) = authority.strip_prefix('[') {
        return bracketed.split(']').next().unwrap_or_default();
    }
    authority.split(':').next().unwrap_or_default()
}

/// Whether `authority` names this computer by its loopback interface.
fn is_loopback(authority: &str) -> bool {
    let host = host_of(authority);
    host.eq_ignore_ascii_case("localhost")
        || host
            .parse::<IpAddr>()
            .is_ok_and(|address| address.to_canonical().is_loopback())
}

/// Refuses the requests of web pages of other sites, which a browser on this
/// computer could otherwise be led to make. A page is recognised by its
/// origin, or, where its own name has been made to resolve to this computer,
/// by the host it asks for. The latter is examined only if `local`, the
/// address that accepted the connection, is a loopback address, since others
/// may be reached by any name. A listener on every IPv6 address accepts those
/// of IPv4 in mapped form, which is converted first.
pub(super) fn admit(request: &Request, local: SocketAddr) -> Result<(), Refusal> {
    let foreign_origin = request.origin.as_deref().is_some_and(|origin| {
        !origin
            .split_once("://")
            .is_some_and(|(_, authority)| is_loopback(authority))
    });
    let foreign_host = local.ip().to_canonical().is_loopback()
        && request
            .host
            .as_deref()
            .is_some_and(|host| !is_loopback(host));
    if foreign_origin || foreign_host {
        return Err(Refusal::new(403, "requests of other sites are refused"));
    }
    Ok(())
}

/// Whether the client of `stream` has closed the connection.
pub(super) fn is_closed(stream: &TcpStream) -> bool {
    if stream.set_nonblocking(true).is_err() {
        return true;
    }
    let closed = match stream.peek(&mut [0]) {
        Ok(length) => length == 0,
        Err(error) => error.kind() != io::ErrorKind::WouldBlock,
    };
    stream.set_nonblocking(false).is_err() || closed
}

fn reason_phrase(status: u16) -> &'static str {
    match status {
        200 => "OK",
        204 => "No Content",
        400 => "Bad Request",
        403 => "Forbidden",
        404 => "Not Found",
        405 => "Method Not Allowed",
        411 => "Length Required",
        413 => "Content Too Large",
        431 => "Request Header Fields Too Large",
        500 => "Internal Server Error",
        503 => "Service Unavailable",
        505 => "HTTP Version Not Supported",
        _ => "",
    }
}

/// Writes the status line and the header fields. `origin`, that of an
/// admitted web page, is permitted to read the response.
fn write_head(
    output: &mut impl Write,
    status: u16,
    origin: Option<&str>,
    fields: &str,
) -> io::Result<()> {
    write!(
        output,
        "HTTP/1.1 {status} {}\r\nConnection: close\r\n{fields}",
        reason_phrase(status)
    )?;
    if let Some(origin) = origin {
        write!(
            output,
            "Access-Control-Allow-Origin: {origin}\r\nVary: Origin\r\n"
        )?;
    }
    output.write_all(b"\r\n")
}

/// Writes a whole response.
pub(super) fn respond(
    output: &mut impl Write,
    status: u16,
    origin: Option<&str>,
    content_type: &str,
    body: &[u8],
) -> io::Result<()> {
    let mut response = Vec::new();
    write_head(
        &mut response,
        status,
        origin,
        &format!(
            "Content-Type: {content_type}\r\nContent-Length: {}\r\n",
            body.len()
        ),
    )?;
    response.extend_from_slice(body);
    output.write_all(&response)?;
    output.flush()
}

/// Answers the question of a browser whether an admitted page may make a
/// request.
pub(super) fn permit(output: &mut impl Write, origin: Option<&str>) -> io::Result<()> {
    let mut response = Vec::new();
    write_head(
        &mut response,
        204,
        origin,
        "Access-Control-Allow-Methods: GET, HEAD, POST\r\n\
         Access-Control-Allow-Headers: Authorization, Content-Type\r\n",
    )?;
    output.write_all(&response)
}

/// Begins a response sent in chunks.
pub(super) fn begin_chunks(
    output: &mut impl Write,
    origin: Option<&str>,
    content_type: &str,
) -> io::Result<()> {
    let mut head = Vec::new();
    write_head(
        &mut head,
        200,
        origin,
        &format!("Content-Type: {content_type}\r\nTransfer-Encoding: chunked\r\n"),
    )?;
    output.write_all(&head)
}

/// Writes one chunk, which must not be empty.
pub(super) fn write_chunk(output: &mut impl Write, data: &[u8]) -> io::Result<()> {
    let mut chunk = format!("{:x}\r\n", data.len()).into_bytes();
    chunk.extend_from_slice(data);
    chunk.extend_from_slice(b"\r\n");
    output.write_all(&chunk)?;
    output.flush()
}

/// Ends a response sent in chunks.
pub(super) fn end_chunks(output: &mut impl Write) -> io::Result<()> {
    output.write_all(b"0\r\n\r\n")?;
    output.flush()
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A connection on which `input` arrives.
    struct Connection {
        input: io::Cursor<Vec<u8>>,
        output: Vec<u8>,
    }

    impl Read for Connection {
        fn read(&mut self, buffer: &mut [u8]) -> io::Result<usize> {
            self.input.read(buffer)
        }
    }

    impl Write for Connection {
        fn write(&mut self, data: &[u8]) -> io::Result<usize> {
            self.output.write(data)
        }

        fn flush(&mut self) -> io::Result<()> {
            Ok(())
        }
    }

    fn read(input: &str) -> (io::Result<Result<Request, Refusal>>, Vec<u8>) {
        let mut connection = Connection {
            input: io::Cursor::new(input.as_bytes().to_vec()),
            output: Vec::new(),
        };
        let result = read_request(&mut connection);
        (result, connection.output)
    }

    #[test]
    fn requests_are_read() {
        let (request, output) = read(
            "POST /api/chat?x=1 HTTP/1.1\r\nHOST: localhost:11434\r\ncontent-length: 2\r\n\
             Expect: 100-continue\r\nOrigin:http://localhost\r\n\r\n{}rest",
        );
        let request = request.unwrap().unwrap();
        assert_eq!((&*request.method, &*request.path), ("POST", "/api/chat"));
        assert_eq!(request.host.as_deref(), Some("localhost:11434"));
        assert_eq!(request.origin.as_deref(), Some("http://localhost"));
        assert_eq!(request.body, b"{}");
        assert_eq!(output, b"HTTP/1.1 100 Continue\r\n\r\n");
    }

    #[test]
    fn malformed_requests_are_refused() {
        let long = format!("GET / HTTP/1.1\r\nx: {}\r\n\r\n", "a".repeat(20_000));
        for (input, status) in [
            ("GET /\r\n\r\n", 400),
            ("GET / HTTP/2\r\n\r\n", 505),
            ("GET / HTTP/1.1\r\nx\r\n\r\n", 400),
            ("GET / HTTP/1.1\r\nContent-Length: -1\r\n\r\n", 400),
            (
                "GET / HTTP/1.1\r\nContent-Length: 1\r\nContent-Length: 2\r\n\r\n",
                400,
            ),
            ("GET / HTTP/1.1\r\nContent-Length: 99999999\r\n\r\n", 413),
            ("GET / HTTP/1.1\r\nTransfer-Encoding: chunked\r\n\r\n", 411),
            (&long, 431),
        ] {
            let refusal = read(input).0.unwrap().unwrap_err();
            assert_eq!(refusal.status, status, "{input:.60}");
        }
        for truncated in [
            "",
            "GET / HT",
            "GET / HTTP/1.1\r\nContent-Length: 2\r\n\r\n{",
        ] {
            assert!(read(truncated).0.is_err());
        }
    }

    #[test]
    fn requests_of_other_sites_are_refused() {
        let loopback = "127.0.0.1:11434".parse().unwrap();
        let network = "192.0.2.1:11434".parse().unwrap();
        let admitted = |host: Option<&str>, origin: Option<&str>, local| {
            let request = Request {
                host: host.map(str::to_owned),
                origin: origin.map(str::to_owned),
                ..Request::default()
            };
            admit(&request, local).is_ok()
        };
        assert!(admitted(None, None, loopback));
        assert!(admitted(Some("LOCALHOST:11434"), None, loopback));
        assert!(admitted(
            Some("[::1]:1"),
            Some("http://127.0.0.1:3000"),
            loopback
        ));
        assert!(!admitted(Some("example.org"), None, loopback));
        assert!(admitted(Some("example.org"), None, network));
        let mapped = "[::ffff:127.0.0.1]:11434".parse().unwrap();
        assert!(!admitted(Some("example.org"), None, mapped));
        assert!(admitted(Some("127.0.0.1"), None, mapped));
        for origin in ["http://example.org", "http://localhost.example.org", "null"] {
            assert!(!admitted(None, Some(origin), loopback), "{origin}");
            assert!(!admitted(None, Some(origin), network), "{origin}");
        }
    }
}
