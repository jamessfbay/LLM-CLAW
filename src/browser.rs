//! Bounded browser sessions on operator-owned CDP services. Never launch a shell.
use crate::{Result, transport};
#[test]
#[ignore = "requires isolated loopback CDP service and example.org"]
fn live_cdp() {
    let url = Url::parse("https://example.org/").unwrap();
    for _ in 0..2 {
        let (engine, raw) = render(&url, &["example.org".into()], 1_000_000).unwrap();
        assert_eq!(engine, "obscura");
        assert!(String::from_utf8(raw).unwrap().contains("Example Domain"));
    }
}
use base64::{Engine, engine::general_purpose::STANDARD};
use reqwest::Url;
use serde_json::{Value, json};
use std::{
    env,
    net::{SocketAddr, TcpStream},
    sync::Mutex,
    time::{Duration, Instant},
};
use tungstenite::{Message, WebSocket, client::IntoClientRequest};

type Socket = WebSocket<TcpStream>;
static SLOTS: [Mutex<Option<Connection>>; 2] = [Mutex::new(None), Mutex::new(None)];
struct Connection {
    engine: &'static str,
    socket: Socket,
    seq: u64,
}
fn connect(engine: &'static str) -> Result<Connection> {
    let (port, path, token) = if engine == "obscura" {
        let token = env::var("OBSCURA_CDP_TOKEN").map_err(|_| "obscura_token_missing")?;
        if token.len() < 32 {
            return Err("obscura_token_missing");
        }
        (
            env::var("CLAW_OBSCURA_PORT").unwrap_or_else(|_| "9222".to_owned()),
            "/".to_string(),
            Some(token),
        )
    } else {
        let path = env::var("CLAW_CHROMIUM_WS_PATH").map_err(|_| "chromium_not_configured")?;
        if !path.starts_with("/devtools/browser/") || path.contains(['?', '#', '\n', '\r']) {
            return Err("invalid_chromium_endpoint");
        }
        (
            env::var("CLAW_CHROMIUM_PORT").unwrap_or_else(|_| "9223".into()),
            path,
            None,
        )
    };
    let addr = SocketAddr::from((
        [127, 0, 0, 1],
        port.parse::<u16>().map_err(|_| "invalid_browser_port")?,
    ));
    let stream =
        TcpStream::connect_timeout(&addr, Duration::from_secs(3)).map_err(|_| "browser_offline")?;
    stream
        .set_read_timeout(Some(Duration::from_secs(8)))
        .map_err(|_| "browser_timeout")?;
    stream
        .set_write_timeout(Some(Duration::from_secs(5)))
        .map_err(|_| "browser_timeout")?;
    let mut request = format!("ws://{addr}{path}")
        .into_client_request()
        .map_err(|_| "invalid_cdp_endpoint")?;
    if let Some(key) = token {
        request.headers_mut().insert(
            "Authorization",
            format!("Bearer {key}")
                .parse()
                .map_err(|_| "invalid_browser_token")?,
        );
    }
    let (socket, _) = tungstenite::client(request, stream).map_err(|_| "cdp_connect_failed")?;
    Ok(Connection {
        engine,
        socket,
        seq: 0,
    })
}
struct Budget<'a> {
    end: Instant,
    allowed: &'a [String],
    remaining: usize,
    requests: usize,
    document: bool,
}

impl Connection {
    fn send(&mut self, method: &str, params: Value, session: &str) -> Result<u64> {
        self.seq += 1;
        let mut request = json!({"id":self.seq,"method":method,"params":params});
        if !session.is_empty() {
            request["sessionId"] = json!(session);
        }
        self.socket
            .send(Message::Text(request.to_string().into()))
            .map_err(|_| "cdp_send_failed")?;
        Ok(self.seq)
    }
    fn call(
        &mut self,
        method: &str,
        params: Value,
        session: &str,
        b: &mut Budget,
    ) -> Result<Value> {
        let seq = self.send(method, params, session)?;
        while Instant::now() < b.end {
            let msg = self.socket.read().map_err(|_| "cdp_read_failed")?;
            if !msg.is_text() {
                continue;
            }
            let event: Value =
                serde_json::from_slice(&msg.into_data()).map_err(|_| "invalid_cdp")?;
            if event["method"] == "Fetch.requestPaused" {
                let p = &event["params"];
                let request = &p["request"];
                let target = request["url"].as_str().ok_or("invalid_subrequest")?;
                b.requests += 1;
                let data = if b.requests <= 32
                    && request["method"] == "GET"
                    && target.starts_with("https://")
                    && matches!(
                        p["resourceType"].as_str(),
                        Some("Document" | "Script" | "XHR" | "Fetch" | "Stylesheet")
                    ) {
                    transport::download(target, b.allowed, "LLM-CLAW/1.0", b.remaining).ok()
                } else {
                    None
                };
                let sid = event["sessionId"].as_str().unwrap_or(session);
                if let Some((200, ct, enc, _, body)) = data {
                    let body = match enc.trim().to_lowercase().as_str() {
                        "" | "identity" => body,
                        "gzip" | "x-gzip" => {
                            use std::io::Read;
                            let mut bytes = Vec::new();
                            flate2::read::GzDecoder::new(&body[..])
                                .take(b.remaining as u64 + 1)
                                .read_to_end(&mut bytes)
                                .map_err(|_| "invalid_content_encoding")?;
                            if bytes.len() > b.remaining {
                                return Err("source_too_large");
                            }
                            bytes
                        }
                        _ => return Err("unsupported_content_encoding"),
                    };
                    b.remaining -= body.len();
                    let headers = vec![json!({"name":"Content-Type","value":ct})];
                    self.send(
                        "Fetch.fulfillRequest",
                        json!({"requestId":p["requestId"],"responseCode":200,
                        "responseHeaders":headers,"body":STANDARD.encode(body)}),
                        sid,
                    )?;
                    if p["resourceType"] == "Document" {
                        b.document = true;
                    }
                } else {
                    self.send(
                        "Fetch.failRequest",
                        json!({"requestId":p["requestId"],"errorReason":"BlockedByClient"}),
                        sid,
                    )?;
                    if p["resourceType"] == "Document" {
                        return Err("browser_document_denied");
                    }
                }
            } else if event["id"] == seq {
                if event.get("error").is_some() {
                    return Err("unsupported_cdp_operation");
                }
                return Ok(event["result"].clone());
            }
        }
        Err("browser_timeout")
    }
    fn render(&mut self, url: &Url, allowed: &[String], limit: usize) -> Result<Vec<u8>> {
        let mut b = Budget {
            end: Instant::now() + Duration::from_secs(25),
            allowed,
            remaining: limit,
            requests: 0,
            document: false,
        };
        let ctx = self.call(
            "Target.createBrowserContext",
            json!({"disposeOnDetach":true}),
            "",
            &mut b,
        )?;
        let context = ctx["browserContextId"]
            .as_str()
            .ok_or("context_unavailable")?;
        let target = self.call(
            "Target.createTarget",
            json!({"url":"about:blank","browserContextId":context}),
            "",
            &mut b,
        )?;
        let session = self.call(
            "Target.attachToTarget",
            json!({"targetId":target["targetId"],"flatten":true}),
            "",
            &mut b,
        )?;
        let sid = session["sessionId"].as_str().ok_or("session_unavailable")?;
        self.call(
            "Fetch.enable",
            json!({"patterns":[{"urlPattern":"*"}]}),
            sid,
            &mut b,
        )?;
        self.call("Page.navigate", json!({"url":url.as_str()}), sid, &mut b)?;
        let mut result = None;
        for _ in 0..12 {
            std::thread::sleep(Duration::from_millis(150));
            let page=self.call("Runtime.evaluate",json!({"expression":"[location.href,document.documentElement.outerHTML,document.body.innerText.length]","returnByValue":true}),sid,&mut b)?;
            let v = &page["result"]["value"];
            if b.document
                && v[0] == url.as_str()
                && v[2].as_u64().unwrap_or(0) >= 40
                && let Some(html) = v[1].as_str().filter(|s| s.len() <= limit)
            {
                result = Some(html.as_bytes().to_vec());
                break;
            }
        }
        self.call(
            "Target.disposeBrowserContext",
            json!({"browserContextId":context}),
            "",
            &mut b,
        )?;
        result.ok_or("browser_no_verified_document")
    }
}

pub fn render(url: &Url, allowed: &[String], limit: usize) -> Result<(&'static str, Vec<u8>)> {
    let mut slot = SLOTS
        .iter()
        .find_map(|slot| slot.try_lock().ok())
        .ok_or("browser_busy")?;
    let mut conn = match slot.take() {
        Some(conn) if conn.engine == "obscura" => conn,
        _ => match connect("obscura") {
            Ok(c) => c,
            Err("browser_offline") if env::var("CLAW_CHROMIUM_FALLBACK").as_deref() == Ok("1") => {
                connect("chromium")?
            }
            Err(e) => return Err(e),
        },
    };
    let html = conn.render(url, allowed, limit)?;
    let engine = conn.engine;
    *slot = Some(conn);
    Ok((engine, html))
}
