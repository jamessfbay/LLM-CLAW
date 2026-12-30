use llm_claw_rs::{pack, rpc, runtime};
use serde_json::{Value, json};
use std::{fs, path::Path, process::Command};
use tempfile::tempdir;

fn command(root: &Path) -> Command {
    let mut cmd = Command::new(env!("CARGO_BIN_EXE_llm-claw"));
    cmd.env_clear()
        .env("PATH", "")
        .env("LLM_CLAW_SOURCE_FILE_ROOTS", root)
        .arg("--workspace")
        .arg(root);
    cmd
}
fn sample(root: &Path) -> std::path::PathBuf {
    let path = root.join("report.html");
    fs::write(&path, include_str!("fixtures/staff_report.html")).unwrap();
    let input = root.join("task.json");
    fs::write(&input,json!({"entity":{"name":"Example Housing Project"},"data_needed":["planning status","CEQA status"],
        "seed_sources":[{"provider":"crawler","title":"Planning Commission","url":reqwest::Url::from_file_path(path).unwrap().as_str()}]}).to_string()).unwrap();
    input
}
#[test]
fn standalone_pack_export_and_tampering() {
    let t = tempdir().unwrap();
    let task = sample(t.path());
    let out = command(t.path()).arg("run").arg(&task).output().unwrap();
    assert!(out.status.success(), "{:?}", out.stderr);
    let mut pack: Value = serde_json::from_slice(&out.stdout).unwrap();
    assert_eq!(pack["evidence"].as_array().unwrap().len(), 2);
    let export = command(t.path())
        .arg("export-kg")
        .arg(pack["artifact_path"].as_str().unwrap())
        .output()
        .unwrap();
    let kg: Value = serde_json::from_slice(&export.stdout).unwrap();
    assert_eq!(kg["claims"][0]["status"], "active");
    let root = runtime::root(t.path()).unwrap();
    let mut spoof = pack.clone();
    spoof["raw_sources"][0]["source_url"] = json!("https://example.org/changed");
    spoof["evidence"][0]["source_url"] = spoof["raw_sources"][0]["source_url"].clone();
    assert_eq!(
        pack::export(&spoof, &root).unwrap()["claims"][0]["status"],
        "uncertain"
    );
    let merged = pack::merge(pack.clone(), vec![pack.clone()]).unwrap();
    assert_eq!(
        pack::export(&merged, &root).unwrap()["claims"][0]["status"],
        "active"
    );
    pack["evidence"][0]["quote_end"] = json!(0);
    assert_eq!(
        pack::export(&pack, &root).unwrap()["claims"][0]["status"],
        "uncertain"
    );
    fs::write(
        pack["raw_sources"][0]["raw_path"].as_str().unwrap(),
        b"altered",
    )
    .unwrap();
    let downgraded = pack::export(&pack, &root).unwrap();
    assert_eq!(downgraded["documents"], json!([]));
    assert_eq!(downgraded["evidence"][1]["review_state"], "pending_review");
}

#[test]
fn stream_is_idempotent_and_conflict_safe() {
    let t = tempdir().unwrap();
    let task = sample(t.path());
    let run = || {
        command(t.path())
            .arg("run")
            .arg(&task)
            .args([
                "--event-stream",
                "--runtime-context",
                "tests/fixtures/runtime_command_v1.json",
            ])
            .output()
            .unwrap()
    };
    let first = run();
    assert!(first.status.success());
    let events: Vec<Value> = String::from_utf8(first.stdout)
        .unwrap()
        .lines()
        .map(|s| serde_json::from_str(s).unwrap())
        .collect();
    assert_eq!(events.last().unwrap()["status"], "succeeded");
    let second: Value = serde_json::from_slice(&run().stdout).unwrap();
    assert_eq!(second["payload"]["replayed"], true);
    assert_eq!(second["references"], events.last().unwrap()["references"]);
    fs::write(&task, b"{}").unwrap();
    assert!(!run().status.success());
}

#[test]
fn rpc_respects_authority_deadline_and_idempotency() {
    let t = tempdir().unwrap();
    let root = runtime::root(t.path()).unwrap();
    let mut req = json!({"protocol_version":"3.5","engine":"llm-claw",
       "protocol_schema_hash":"8763bd987a97f020f05a220167c21052c23aae47677862a91778aedb2773f242",
       "command":{"protocol_version":"3.5","command_id":"co","run_id":"run","adapter_id":"claw",
          "capability":"observer","operation":"outcome","input":{"entity":{"name":"Foo"},"data_needed":["Revenue"]},
          "input_hash":"a".repeat(64),"idempotency_key":"key","fencing":{},"lease_token":1,
          "deadline":chrono::Utc::now().timestamp_millis()+30000}});
    let response = rpc::invoke(&root, req.clone()).unwrap();
    assert_eq!(response["reply"]["output"]["evidence"], json!([]));
    assert_eq!(
        response["reply"]["output"]["missing_data"],
        json!(["Revenue"])
    );
    assert_eq!(rpc::invoke(&root, req.clone()).unwrap()["replayed"], true);
    req["payload"] = json!({});
    assert_eq!(
        rpc::invoke(&root, req.clone()).unwrap_err(),
        "idempotency_conflict"
    );
    req["command"]["authorization_permit"] = json!({});
    assert_eq!(
        rpc::invoke(&root, req.clone()).unwrap_err(),
        "authority_rejected"
    );
    req["command"]["authorization_permit"] = Value::Null;
    req["command"]["deadline"] = json!(1);
    assert_eq!(rpc::invoke(&root, req).unwrap_err(), "deadline_expired");
}
