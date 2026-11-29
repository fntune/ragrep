use anyhow::{Context, Result, ensure};
use objc2::rc::autoreleasepool;
use serde_json::{Value, json};
use std::{
    fs,
    io::{BufRead, BufReader, Read, Write},
    os::{
        fd::AsRawFd,
        unix::{
            fs::PermissionsExt,
            net::{UnixListener, UnixStream},
        },
    },
    path::{Path, PathBuf},
    sync::{
        Arc, Mutex,
        atomic::{AtomicBool, AtomicUsize, Ordering},
    },
    thread::{self, JoinHandle},
    time::Duration,
};

use super::{
    credentials,
    models::ModelHost,
    spotlight::{self, Spotlight},
};

const SOCKET_TIMEOUT: Duration = Duration::from_secs(30);
const MAX_FRAME: u64 = 64 * 1024 * 1024;
const MAX_CLIENTS: usize = 16;

pub struct Platform {
    socket: PathBuf,
    token: String,
    spotlight: Mutex<Spotlight>,
    models: ModelHost,
    credentials: Mutex<()>,
}

impl Platform {
    pub fn new(root: &Path, token: String) -> Result<Self> {
        Ok(Self {
            socket: root.join("platform.sock"),
            token,
            spotlight: Mutex::new(Spotlight::new(root)),
            models: ModelHost::new(root)?,
            credentials: Mutex::new(()),
        })
    }

    pub fn listen(self: &Arc<Self>, stop: Arc<AtomicBool>) -> Result<JoinHandle<()>> {
        let _ = fs::remove_file(&self.socket);
        let listener =
            UnixListener::bind(&self.socket).context("Listening on the platform socket")?;
        let permissions = fs::set_permissions(&self.socket, fs::Permissions::from_mode(0o600));
        if let Err(error) = permissions.and_then(|()| listener.set_nonblocking(true)) {
            let _ = fs::remove_file(&self.socket);
            return Err(error.into());
        }
        let this = Arc::clone(self);
        let clients = Arc::new(AtomicUsize::new(0));
        Ok(thread::spawn(move || {
            while !stop.load(Ordering::Relaxed) {
                match listener.accept() {
                    Ok((stream, _)) if same_user(&stream) => {
                        if clients.load(Ordering::Relaxed) < MAX_CLIENTS {
                            clients.fetch_add(1, Ordering::Relaxed);
                            let client = ClientSlot(Arc::clone(&clients));
                            let this = Arc::clone(&this);
                            thread::spawn(move || {
                                let _client = client;
                                autoreleasepool(|_| this.respond(stream));
                            });
                        }
                    }
                    Ok(_) => {}
                    Err(error) if error.kind() == std::io::ErrorKind::WouldBlock => {
                        thread::sleep(Duration::from_millis(30));
                    }
                    Err(error) if error.kind() == std::io::ErrorKind::Interrupted => {}
                    Err(error) => {
                        eprintln!("RagrepHost: platform listener failed: {error}");
                        break;
                    }
                }
            }
            let _ = fs::remove_file(&this.socket);
        }))
    }

    pub fn stop(&self) {
        self.models.stop();
    }

    fn respond(&self, mut stream: UnixStream) {
        if configure(&stream).is_err() {
            return;
        }
        let request = read_request(&stream);
        let response = match request {
            Ok(request) => self.handle(&request),
            Err(error) => failure("invalidRequest", &error.to_string()),
        };
        if serde_json::to_writer(&mut stream, &response).is_ok() {
            let _ = stream.write_all(b"\n");
        }
    }

    fn handle(&self, request: &Value) -> Value {
        if request["version"].as_u64() != Some(1)
            || request["token"].as_str() != Some(self.token.as_str())
        {
            return failure("unauthorized", "Platform authentication failed.");
        }
        let action = request["action"].as_str().unwrap_or_default();
        match self.perform(action, &request["params"]) {
            Ok(result) => json!({"result": result}),
            Err(error) => failure("setupRequired", &error.to_string()),
        }
    }

    fn perform(&self, action: &str, params: &Value) -> Result<Value> {
        let reference = params["reference"].as_str().unwrap_or_default();
        let source = params["sourceId"].as_str().unwrap_or_default();
        Ok(match action {
            "capabilities" => json!({
                "version": 1,
                "capabilities": [
                    "credential.read", "credential.status", "spotlight.replace", "spotlight.remove",
                    "spotlight.batches",
                    "localModel.start", "localModel.status", "localModel.pull",
                ],
            }),
            "credential.read" => {
                let _lock = self.credentials.lock().unwrap();
                json!({"credentials": credentials::read(reference)?})
            }
            "credential.status" => {
                let _lock = self.credentials.lock().unwrap();
                json!({"stored": credentials::stored(reference)?})
            }
            "credential.store" => {
                let _lock = self.credentials.lock().unwrap();
                credentials::store(reference, &params["credentials"])?;
                json!({"stored": true})
            }
            "credential.delete" => {
                let _lock = self.credentials.lock().unwrap();
                credentials::delete(reference)?;
                json!({"deleted": true})
            }
            "spotlight.replace" => {
                let records = params["records"]
                    .as_array()
                    .context("Spotlight requires a records array")?;
                let batch = spotlight::Batch {
                    generation: params["generation"].as_str().unwrap_or_default(),
                    index: params["index"].as_u64().unwrap_or(0),
                    last: params["last"].as_bool().unwrap_or(true),
                    exact_links: params["linkVersion"].as_u64() >= Some(2),
                };
                self.spotlight
                    .lock()
                    .unwrap()
                    .replace(source, records, batch)?;
                json!({"published": true})
            }
            "spotlight.remove" => {
                self.spotlight.lock().unwrap().remove(source)?;
                json!({"removed": true})
            }
            "localModel.start" => self.models.start()?,
            "localModel.status" => self.models.status(),
            "localModel.pull" => self
                .models
                .pull(params["model"].as_str().unwrap_or_default())?,
            _ => anyhow::bail!("The platform capability is unavailable: {action}"),
        })
    }
}

struct ClientSlot(Arc<AtomicUsize>);

impl Drop for ClientSlot {
    fn drop(&mut self) {
        self.0.fetch_sub(1, Ordering::Relaxed);
    }
}

fn same_user(stream: &UnixStream) -> bool {
    let mut uid = 0;
    let mut gid = 0;
    unsafe {
        libc::getpeereid(stream.as_raw_fd(), &mut uid, &mut gid) == 0 && uid == libc::getuid()
    }
}

fn configure(stream: &UnixStream) -> std::io::Result<()> {
    stream.set_read_timeout(Some(SOCKET_TIMEOUT))?;
    stream.set_write_timeout(Some(SOCKET_TIMEOUT))?;
    let enable: libc::c_int = 1;
    let status = unsafe {
        libc::setsockopt(
            stream.as_raw_fd(),
            libc::SOL_SOCKET,
            libc::SO_NOSIGPIPE,
            (&raw const enable).cast(),
            std::mem::size_of_val(&enable) as libc::socklen_t,
        )
    };
    if status == 0 {
        Ok(())
    } else {
        Err(std::io::Error::last_os_error())
    }
}

fn read_request(stream: &UnixStream) -> Result<Value> {
    let mut bytes = Vec::new();
    BufReader::new(stream)
        .take(MAX_FRAME + 1)
        .read_until(b'\n', &mut bytes)?;
    ensure!(
        bytes.len() as u64 <= MAX_FRAME,
        "The platform request exceeds the size limit."
    );
    Ok(serde_json::from_slice(&bytes)?)
}

fn failure(code: &str, message: &str) -> Value {
    json!({"error": {"code": code, "message": message}})
}
