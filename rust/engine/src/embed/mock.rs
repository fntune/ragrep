//! In-process mock provider endpoint for embed provider tests.
//!
//! A std-`TcpListener` HTTP/1.1 responder, no async runtime: each connection is
//! handled on its own thread (provider drivers may overlap requests), every
//! request is captured (path, headers, JSON body) for assertions, and the
//! test-supplied responder maps `(request index, request)` to a reply — fixed
//! payloads, injected latency, or fault schedules like 429 storms. Every reply
//! is `Connection: close`, so one connection carries exactly one request.

use std::collections::HashMap;
use std::io::{BufRead, BufReader, Read, Write};
use std::net::{SocketAddr, TcpListener, TcpStream};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::thread::JoinHandle;

#[derive(Debug, Clone)]
pub struct Captured {
    /// Full request target, including any query string.
    pub path: String,
    /// Header names lowercased.
    pub headers: HashMap<String, String>,
    pub body: serde_json::Value,
}

pub struct Reply {
    pub status: u16,
    pub body: String,
    /// The `Location` header of a redirect.
    pub location: Option<String>,
}

impl Reply {
    pub fn ok(body: serde_json::Value) -> Self {
        Self {
            status: 200,
            body: body.to_string(),
            location: None,
        }
    }

    pub fn redirect(status: u16, location: String) -> Self {
        Self {
            status,
            body: String::new(),
            location: Some(location),
        }
    }
}

type Responder = dyn Fn(usize, &Captured) -> Reply + Send + Sync;

pub struct Server {
    addr: SocketAddr,
    base: String,
    requests: Arc<Mutex<Vec<Captured>>>,
    shutdown: Arc<AtomicBool>,
    accept_loop: Option<JoinHandle<()>>,
}

impl Server {
    pub fn start(responder: impl Fn(usize, &Captured) -> Reply + Send + Sync + 'static) -> Self {
        Self::start_with_body_gate(responder, || {})
    }

    pub fn start_with_body_gate(
        responder: impl Fn(usize, &Captured) -> Reply + Send + Sync + 'static,
        before_body: impl Fn() + Send + Sync + 'static,
    ) -> Self {
        let before_body = Arc::new(before_body);
        let listener = TcpListener::bind("127.0.0.1:0").expect("bind mock embed server");
        let addr = listener.local_addr().expect("mock server addr");
        let requests: Arc<Mutex<Vec<Captured>>> = Arc::default();
        let shutdown = Arc::new(AtomicBool::new(false));
        let responder: Arc<Responder> = Arc::new(responder);

        let accept_loop = {
            let requests = Arc::clone(&requests);
            let shutdown = Arc::clone(&shutdown);
            std::thread::spawn(move || {
                for stream in listener.incoming() {
                    if shutdown.load(Ordering::SeqCst) {
                        break;
                    }
                    let Ok(stream) = stream else { continue };
                    let requests = Arc::clone(&requests);
                    let responder = Arc::clone(&responder);
                    // Detached per-connection thread: it ends when the reply is
                    // written, well before the test joins the accept loop.
                    let before_body = Arc::clone(&before_body);
                    std::thread::spawn(move || {
                        handle(stream, &requests, &*responder, &*before_body)
                    });
                }
            })
        };

        Self {
            addr,
            base: format!("http://{addr}"),
            requests,
            shutdown,
            accept_loop: Some(accept_loop),
        }
    }

    /// `http://127.0.0.1:<port>` — pass as the provider's `base_url`.
    pub fn base(&self) -> &str {
        &self.base
    }

    /// Snapshot of every request seen so far, in arrival order.
    pub fn requests(&self) -> Vec<Captured> {
        self.requests.lock().expect("mock requests lock").clone()
    }
}

impl Drop for Server {
    fn drop(&mut self) {
        self.shutdown.store(true, Ordering::SeqCst);
        // Unblock the accept loop so it observes the flag.
        let _ = TcpStream::connect(self.addr);
        if let Some(handle) = self.accept_loop.take() {
            let _ = handle.join();
        }
    }
}

fn handle(
    stream: TcpStream,
    requests: &Mutex<Vec<Captured>>,
    responder: &Responder,
    before_body: &dyn Fn(),
) {
    let Some((captured, mut stream)) = read_request(stream) else {
        return;
    };
    let index = {
        let mut all = requests.lock().expect("mock requests lock");
        all.push(captured.clone());
        all.len() - 1
    };
    let reply = responder(index, &captured);
    let reason = match reply.status {
        200 => "OK",
        429 => "Too Many Requests",
        _ => "Mock",
    };
    let location = reply
        .location
        .map(|location| format!("Location: {location}\r\n"))
        .unwrap_or_default();
    let _ = write!(
        stream,
        "HTTP/1.1 {} {}\r\nContent-Type: application/json\r\n{location}Content-Length: {}\r\nConnection: close\r\n\r\n",
        reply.status,
        reason,
        reply.body.len(),
    );
    before_body();
    let _ = stream.write_all(reply.body.as_bytes());
    let _ = stream.flush();
}

/// Parse one HTTP/1.1 request: request line, headers to the blank line, then a
/// `Content-Length` body. Returns `None` on anything malformed (the connection
/// is simply dropped, which a test then fails on loudly).
fn read_request(stream: TcpStream) -> Option<(Captured, TcpStream)> {
    let mut reader = BufReader::new(stream);

    let mut request_line = String::new();
    reader.read_line(&mut request_line).ok()?;
    let path = request_line.split_whitespace().nth(1)?.to_string();

    let mut headers = HashMap::new();
    loop {
        let mut line = String::new();
        reader.read_line(&mut line).ok()?;
        let line = line.trim_end();
        if line.is_empty() {
            break;
        }
        let (name, value) = line.split_once(':')?;
        headers.insert(name.to_ascii_lowercase(), value.trim().to_string());
    }

    let length: usize = headers
        .get("content-length")
        .and_then(|value| value.parse().ok())
        .unwrap_or(0);
    let mut body = vec![0u8; length];
    reader.read_exact(&mut body).ok()?;
    let body = serde_json::from_slice(&body).unwrap_or(serde_json::Value::Null);

    Some((
        Captured {
            path,
            headers,
            body,
        },
        reader.into_inner(),
    ))
}
