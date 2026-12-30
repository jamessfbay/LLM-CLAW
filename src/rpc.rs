use crate::{Result, atomic, hash, json_file, runtime};
use axum::{
    Json, Router,
    extract::{DefaultBodyLimit, State},
    http::{HeaderMap, StatusCode},
    routing::{get, post},
};
use serde::Deserialize;
use serde_json::{Value, json};
use std::{
    collections::HashMap,
    path::{Path, PathBuf},
    sync::Arc,
};
use subtle::ConstantTimeEq;

const SCHEMA: &str = "8763bd987a97f020f05a220167c21052c23aae47677862a91778aedb2773f242";
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Request {
    protocol_version: String,
    protocol_schema_hash: String,
    engine: String,
    command: Command,
    payload: Option<Value>,
    model_gateway: Option<Value>,
}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Command {
    protocol_version: String,
    command_id: String,
    run_id: String,
    attempt_id: Option<String>,
    adapter_id: String,
    capability: String,
    operation: String,
    input: Value,
    input_hash: String,
    idempotency_key: String,
    fencing: HashMap<String, i64>,
    lease_token: u64,
    deadline: i64,
    authorization_permit: Option<Value>,
}
pub fn invoke(root: &Path, req: Value) -> Result<Value> {
    let req: Request = serde_json::from_value(req).map_err(|_| "invalid_request")?;
    let c = req.command;
    if req.protocol_version != "3.5"
        || c.protocol_version != "3.5"
        || req.protocol_schema_hash != SCHEMA
    {
        return Err("schema_mismatch");
    }
    if req.engine != "llm-claw" || !matches!(c.adapter_id.as_str(), "claw" | "llm-claw") {
        return Err("engine_mismatch");
    }
    if c.capability != "observer" || c.operation != "outcome" {
        return Err("unsupported_operation");
    }
    if req.model_gateway.is_some() {
        return Err("gateway_rejected");
    }
    if c.authorization_permit.is_some() {
        return Err("authority_rejected");
    }
    if c.deadline <= chrono::Utc::now().timestamp_millis() {
        return Err("deadline_expired");
    }
    if c.run_id.is_empty()
        || c.command_id.is_empty()
        || c.attempt_id.is_some_and(|s| s.is_empty())
        || c.fencing.values().any(|n| *n < 0)
    {
        return Err("invalid_request");
    }
    if c.input_hash.len() != 64
        || !c
            .input_hash
            .bytes()
            .all(|b| b.is_ascii_hexdigit() && !b.is_ascii_uppercase())
    {
        return Err("invalid_input_hash");
    }
    let payload = req.payload.unwrap_or(c.input);
    let payload_hash = hash(&serde_json::to_vec(&(&payload, crate::truth::policy()?)).unwrap());
    runtime::locked(&root.join("rpc_operations"), &c.idempotency_key, |path| {
        let old = path.exists();
        let output = if old {
            let record = json_file(path)?;
            if record["input_hash"] != c.input_hash || record["native_hash"] != payload_hash {
                return Err("idempotency_conflict");
            }
            let output = &record["response"]["reply"]["output"];
            let mut artifact = output.clone();
            artifact
                .as_object_mut()
                .ok_or("invalid_receipt")?
                .remove("artifact_path");
            let stored = json_file(Path::new(
                output["artifact_path"].as_str().ok_or("invalid_receipt")?,
            ))?;
            if stored != artifact {
                return Err("artifact_changed");
            }
            crate::pack::verify_replay(&stored, root)?;
            output.clone()
        } else {
            let ctx = json!({"run_id":c.run_id,"input_hash":c.input_hash,"permission_profile":{"network_access":true}});
            runtime::execute(root, payload, false, Some(&ctx))?
        };
        let result = json!({"protocol_version":"3.5","protocol_schema_hash":SCHEMA,"engine":"llm-claw","replayed":old,
            "reply":{"protocol_version":"3.5","command_id":c.command_id,"input_hash":c.input_hash,
            "lease_token":c.lease_token,"output":output,"usage":null,"metadata":{"transport":"http","engine":"llm-claw"}}});
        if !old {
            atomic(path,&serde_json::to_vec(&json!({"input_hash":c.input_hash,"native_hash":payload_hash,"response":result})).unwrap())?;
        }
        if c.deadline <= chrono::Utc::now().timestamp_millis() {
            return Err("deadline_expired");
        }
        Ok(result)
    })
}

#[derive(Clone)]
struct Service {
    root: PathBuf,
    token: Arc<String>,
    slots: Arc<tokio::sync::Semaphore>,
}
type Reply = std::result::Result<Json<Value>, (StatusCode, Json<Value>)>;
fn problem(code: &str) -> (StatusCode, Json<Value>) {
    let status = match code {
        "unauthorized" => 401,
        "operation_in_progress"
        | "schema_mismatch"
        | "idempotency_conflict"
        | "artifact_changed" => 409,
        "deadline_expired" => 408,
        "busy" => 503,
        _ => 400,
    };
    (
        StatusCode::from_u16(status).unwrap(),
        Json(json!({"error":{"code":code,"message":code}})),
    )
}
fn authorized(headers: &HeaderMap, service: &Service) -> bool {
    headers
        .get("authorization")
        .is_some_and(|h| bool::from(h.as_bytes().ct_eq(service.token.as_bytes())))
}
async fn health(State(s): State<Service>, headers: HeaderMap) -> Reply {
    if !authorized(&headers, &s) {
        return Err(problem("unauthorized"));
    }
    Ok(Json(
        json!({"status":"ready","engine":"llm-claw","action_authority":false,"protocol_schema_hash":SCHEMA,"supported_protocol_versions":["3.5"]}),
    ))
}
async fn handle(State(s): State<Service>, headers: HeaderMap, body: axum::body::Bytes) -> Reply {
    if !authorized(&headers, &s) {
        return Err(problem("unauthorized"));
    }
    let permit = s.slots.try_acquire_owned().map_err(|_| problem("busy"))?;
    let result = tokio::task::spawn_blocking(move || {
        let _permit = permit;
        invoke(
            &s.root,
            serde_json::from_slice(&body).map_err(|_| "invalid_request")?,
        )
    })
    .await
    .map_err(|_| problem("worker_failure"))?;
    result.map(Json).map_err(problem)
}
pub fn serve(root: PathBuf, host: &str, port: u16) -> Result<()> {
    if host != "127.0.0.1" {
        return Err("loopback_only");
    }
    let secret = std::env::var("NOX_ENGINE_RPC_TOKEN").map_err(|_| "token_missing")?;
    if secret.len() < 32 {
        return Err("short_token");
    }
    let state = Service {
        root,
        token: Arc::new(format!("Bearer {secret}")),
        slots: Arc::new(tokio::sync::Semaphore::new(4)),
    };
    let app = Router::new()
        .route("/healthz", get(health))
        .route("/v3.5/invoke", post(handle))
        .layer(DefaultBodyLimit::max(8_000_000))
        .with_state(state);
    tokio::runtime::Runtime::new()
        .map_err(|_| "runtime_failed")?
        .block_on(async {
            let listener = tokio::net::TcpListener::bind((host, port))
                .await
                .map_err(|_| "bind_failed")?;
            eprintln!("CLAW RPC {}", listener.local_addr().unwrap());
            axum::serve(listener, app)
                .await
                .map_err(|_| "server_failed")
        })
}
