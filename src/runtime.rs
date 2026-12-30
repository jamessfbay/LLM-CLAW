use crate::{Result, acquire, artifact, atomic, hash, id, json_file, now, pack};
use serde_json::{Value, json};
use std::{
    fs,
    io::Write,
    path::{Path, PathBuf},
};

pub fn root(workspace: &Path) -> Result<PathBuf> {
    fs::create_dir_all(workspace).map_err(|_| "invalid_workspace")?;
    let dir = workspace
        .canonicalize()
        .map_err(|_| "invalid_workspace")?
        .join(".llm_claw");
    for sub in [
        "",
        "operations",
        "rpc_operations",
        "evidence_packs",
        "raw_sources",
        "kg_exports",
    ] {
        let p = dir.join(sub);
        if p.is_symlink() {
            return Err("invalid_store");
        }
        fs::create_dir_all(p).map_err(|_| "invalid_store")?;
    }
    Ok(dir)
}

pub fn locked<T>(root: &Path, key: &str, op: impl FnOnce(&Path) -> Result<T>) -> Result<T> {
    if key.trim().is_empty() {
        return Err("empty_key");
    }
    let path = root.join(format!("{}.json", hash(key.as_bytes())));
    let lock = fs::OpenOptions::new()
        .create(true)
        .append(true)
        .open(path.with_extension("lock"))
        .map_err(|_| "lock_failed")?;
    lock.try_lock().map_err(|_| "operation_in_progress")?;
    op(&path)
}

pub fn execute(root: &Path, data: Value, export: bool, ctx: Option<&Value>) -> Result<Value> {
    let net = ctx.is_none_or(|c| c["permission_profile"]["network_access"] == true);
    let mut out = if export {
        pack::export(&data, root)?
    } else {
        acquire::run(data, root, net, ctx)?
    };
    let path = artifact(
        root,
        if export {
            "kg_exports"
        } else {
            "evidence_packs"
        },
        &out,
    )?;
    out["artifact_path"] = json!(path);
    Ok(out)
}

pub fn stream(
    root: &Path,
    data: Value,
    export: bool,
    ctx: &Value,
    key: Option<&str>,
) -> Result<()> {
    if ctx["protocol_version"] != "1.0"
        || ctx["engine"] != "llm-claw"
        || [
            "command_id",
            "correlation_id",
            "decision_id",
            "run_id",
            "step_id",
            "operation",
            "input_hash",
        ]
        .iter()
        .any(|k| ctx[*k].as_str().is_none_or(str::is_empty))
    {
        return Err("invalid_runtime_context");
    }
    let key = key.or(ctx["idempotency_key"].as_str()).ok_or("empty_key")?;
    let mut seq = 0;
    let mut emit = |kind: &str, status: &str, refs: Value, payload: Value, error: Option<&str>| {
        seq += 1;
        let mut event = json!({"protocol_version":"1.0","event_id":id("evt"),"sequence":seq,"occurred_at":now(),
            "correlation_id":ctx["correlation_id"],"decision_id":ctx["decision_id"],"run_id":ctx["run_id"],
            "step_id":ctx["step_id"],"engine":"llm-claw","operation":ctx["operation"],"kind":kind,"status":status,
            "tenant_context":ctx.get("tenant_context").cloned().unwrap_or_else(||json!({"organization_id":"local","workspace_id":"default"})),
            "references":refs,"payload":payload});
        if let Some(code) = error {
            event["error"] = json!({"code":code,"message":code,"retryable":false});
        }
        println!("{event}");
        let _ = std::io::stdout().flush();
    };
    let res = locked(&root.join("operations"), key, |receipt| {
        if let Some(deadline) = ctx["deadline_at"].as_str() {
            let d =
                chrono::DateTime::parse_from_rfc3339(deadline).map_err(|_| "invalid_deadline")?;
            if d <= chrono::Utc::now() {
                return Err("deadline_expired");
            }
        }
        let fingerprint = hash(
            &serde_json::to_vec(&(
                &data,
                export,
                &ctx["tenant_context"],
                &ctx["permission_profile"],
            ))
            .unwrap(),
        );
        if receipt.exists() {
            let old = json_file(receipt)?;
            if old["input_hash"] != ctx["input_hash"]
                || old["operation"] != ctx["operation"]
                || old["native_hash"] != fingerprint
            {
                return Err("idempotency_conflict");
            }
            let path = old["output"]["artifact_path"]
                .as_str()
                .ok_or("missing_artifact")?;
            let bytes = fs::read(path).map_err(|_| "missing_artifact")?;
            if hash(&bytes) != old["artifact_sha256"] {
                return Err("artifact_changed");
            }
            emit(
                "step.completed",
                old["status"].as_str().ok_or("invalid_status")?,
                old["output"].clone(),
                json!({"replayed":true}),
                None,
            );
            return Ok(());
        }
        let started = now();
        emit(
            "step.started",
            "running",
            json!({}),
            json!({"phase":if export{"kg_export"}else{"acquisition"}}),
            None,
        );
        let out = execute(root, data, export, Some(ctx))?;
        let count = out["evidence"]
            .as_array()
            .unwrap()
            .iter()
            .filter(|e| !export || e["review_state"] == "auto_accepted")
            .count();
        let state = if count > 0 && out["missing_data"].as_array().is_some_and(Vec::is_empty) {
            "succeeded"
        } else {
            "insufficient"
        };
        let mut refs = json!({"request_id":out["request_id"],"artifact_path":out["artifact_path"]});
        for (k, array, field) in [
            ("fetch_attempt_ids", "source_fetch_diagnostics", "id"),
            ("raw_source_paths", "raw_sources", "raw_path"),
        ] {
            refs[k] = Value::Array(
                out[array]
                    .as_array()
                    .into_iter()
                    .flatten()
                    .filter_map(|s| s.get(field).cloned())
                    .collect(),
            );
        }
        let record = json!({"input_hash":ctx["input_hash"],"native_hash":fingerprint,"operation":ctx["operation"],
            "artifact_sha256":hash(&fs::read(out["artifact_path"].as_str().unwrap()).map_err(|_|"missing_artifact")?),
            "idempotency_key":key,"status":state,"output":refs,"started_at":started,"completed_at":now()});
        atomic(receipt, &serde_json::to_vec(&record).unwrap())?;
        emit(
            "artifact.created",
            state,
            refs.clone(),
            json!({"evidence_count":count}),
            None,
        );
        emit(
            "step.completed",
            state,
            refs,
            json!({"evidence_count":count,"missing_data_count":out["missing_data"].as_array().map_or(0,Vec::len)}),
            None,
        );
        Ok(())
    });
    if let Err(e) = res {
        emit("step.failed", "failed", json!({}), json!({}), Some(e));
    }
    res
}
