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
fn strict_mode_blocks_single_source_and_mock_even_on_legacy_export() {
    let t = tempdir().unwrap();
    let output = command(t.path())
        .env("CLAW_VERIFICATION", "strict")
        .arg("run")
        .arg(sample(t.path()))
        .output()
        .unwrap();
    assert!(output.status.success(), "{:?}", output.stderr);
    let mut p: Value = serde_json::from_slice(&output.stdout).unwrap();
    assert_eq!(p["structured_data"]["production_eligible"], false);
    assert!(!p["missing_data"].as_array().unwrap().is_empty());
    let root = runtime::root(t.path()).unwrap();
    let blocked = pack::export(&p, &root).unwrap();
    for key in ["documents", "evidence", "claims"] {
        assert_eq!(blocked[key], json!([]));
    }
    p["raw_sources"][0]["source_url"] = json!("mock://pretend");
    assert_eq!(pack::export(&p, &root).unwrap_err(), "simulated_input");
}

#[test]
fn feedback_requires_pinned_outcomes_and_strict_originals() {
    let t = tempdir().unwrap();
    let run = command(t.path())
        .arg("run")
        .arg(sample(t.path()))
        .output()
        .unwrap();
    let pack: Value = serde_json::from_slice(&run.stdout).unwrap();
    let path = t.path().join("labels.json");
    let eval = |pin: &str| {
        command(t.path())
            .env("CLAW_VERIFICATION", "strict")
            .args(["learn", "--outcomes"])
            .arg(&path)
            .arg("--pin")
            .arg(pin)
            .output()
            .unwrap()
    };
    fs::write(&path, "[]").unwrap();
    let empty_hash = llm_claw_rs::hash(b"[]");
    let held: Value = serde_json::from_slice(&eval(&empty_hash).stdout).unwrap();
    assert_eq!(held["status"], "hold");
    assert_eq!(held["candidate_brier"], Value::Null);
    let labels=json!([{"outcome_id":"review_01","reviewer_id":"external","request_id":pack["request_id"],
        "pack_sha256":llm_claw_rs::hash(&fs::read(pack["artifact_path"].as_str().unwrap()).unwrap()),
        "evidence_id":pack["evidence"][0]["id"],"reviewed_at":llm_claw_rs::now(),"accepted":true}]).to_string();
    fs::write(&path, &labels).unwrap();
    assert!(String::from_utf8_lossy(&eval(&empty_hash).stderr).contains("feedback_changed"));
    assert!(
        String::from_utf8_lossy(&eval(&llm_claw_rs::hash(labels.as_bytes())).stderr)
            .contains("ineligible_pack")
    );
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
fn original_record_and_complete_inventory_are_required() {
    let t = tempdir().unwrap();
    let root = runtime::root(t.path()).unwrap();
    let task = sample(t.path());
    let out = command(t.path()).arg("run").arg(&task).output().unwrap();
    let original: Value = serde_json::from_slice(&out.stdout).unwrap();
    let mut changed = original.clone();
    changed["evidence"][0]["confidence"] = json!(0.99);
    let exported = pack::export(&changed, &root).unwrap();
    assert_eq!(exported["claims"][0]["review_state"], "pending_review");
    assert_eq!(exported["claims"][1]["review_state"], "auto_accepted");
    let mut partial = original.clone();
    partial["evidence"].as_array_mut().unwrap().pop();
    assert_eq!(
        pack::export(&partial, &root).unwrap_err(),
        "incomplete_evidence"
    );
    let mut duplicate = original.clone();
    duplicate["evidence"][1]["claim_id"] = original["evidence"][0]["claim_id"].clone();
    assert_eq!(
        pack::export(&duplicate, &root).unwrap_err(),
        "ambiguous_claim"
    );
    let mut data = llm_claw_rs::json_file(&task).unwrap();
    data["data_needed"] = json!(["planning status", "missing zoning approval"]);
    let mut unresolved = runtime::execute(&root, data, false, None).unwrap();
    unresolved["missing_data"] = json!([]);
    assert_eq!(
        pack::export(&unresolved, &root).unwrap_err(),
        "incomplete_requirements"
    );
}

#[test]
fn mixed_review_is_insufficient_and_replay_rechecks_bytes() {
    let t = tempdir().unwrap();
    let task = sample(t.path());
    let run = |cmd: &str, path: &Path| {
        command(t.path())
            .arg(cmd)
            .arg(path)
            .args([
                "--event-stream",
                "--runtime-context",
                "tests/fixtures/runtime_command_v1.json",
                "--idempotency-key",
                cmd,
            ])
            .output()
            .unwrap()
    };
    let last = |out: &std::process::Output| -> Value {
        serde_json::from_str(String::from_utf8_lossy(&out.stdout).lines().last().unwrap()).unwrap()
    };
    let acquired = last(&run("run", &task));
    let mut data = llm_claw_rs::json_file(Path::new(
        acquired["references"]["artifact_path"].as_str().unwrap(),
    ))
    .unwrap();
    data["evidence"][0]["quote_start"] = json!(9999);
    let altered = t.path().join("altered.json");
    fs::write(&altered, data.to_string()).unwrap();
    let exported = last(&run("export-kg", &altered));
    assert_eq!(exported["status"], "insufficient");
    assert_eq!(exported["payload"]["pending_review_count"], 1);
    let replay = last(&run("export-kg", &altered));
    assert_eq!(replay["payload"]["pending_review_count"], 1);
    assert_eq!(replay["payload"]["replayed"], true);
    fs::write(
        data["raw_sources"][0]["raw_path"].as_str().unwrap(),
        "changed",
    )
    .unwrap();
    for (cmd, path) in [("run", &task), ("export-kg", &altered)] {
        let out = run(cmd, path);
        assert!(!out.status.success());
        assert_eq!(last(&out)["error"]["code"], "artifact_changed");
    }
}

#[test]
fn historical_offsets_are_review_only_and_panels_stay_intact() {
    let t = tempdir().unwrap();
    let root = runtime::root(t.path()).unwrap();
    let make_source = |name: &str, text: &str| {
        let bytes = format!("<p>{text}</p>");
        let hash = llm_claw_rs::hash(bytes.as_bytes());
        let file = root.join("raw_sources").join(format!("{hash}.html"));
        fs::write(&file, bytes).unwrap();
        json!({"id":name,"source_url":format!("https://{name}.example.org"),
               "content_hash":hash,"raw_path":file,"text":text})
    };
    let quote = "Planning status is under public review.";
    let seed = make_source("primary", quote);
    let write_pack = |a: Value, b: Value, legacy: bool| {
        let mut p = pack::compile(
            json!({"name":"sample"}),
            &["planning status".into()],
            vec![a, b],
        );
        if legacy {
            p["structured_data"] = json!({});
        }
        llm_claw_rs::artifact(&root, "evidence_packs", &p).unwrap()
    };
    write_pack(seed.clone(), make_source("other", "Local records."), false);
    write_pack(seed.clone(), make_source("third", "New records."), false);
    let report = llm_claw_rs::learning::propose(&root).unwrap();
    assert_eq!(report["excluded"]["overlapping_panel"], 1);
    assert_eq!(
        report["training_panels"].as_u64().unwrap() + report["validation"].as_u64().unwrap(),
        1
    );
    let mut moved = make_source("old", &format!("上次 {quote}"));
    moved["text"] = json!(quote);
    let file = write_pack(moved, make_source("extra", "Some notes."), true);
    let original = fs::read(&file).unwrap();
    let output = command(t.path())
        .args(["learn", "--historical", "--suggest-offsets"])
        .output()
        .unwrap();
    assert!(output.status.success());
    let replay: Value = serde_json::from_slice(&output.stdout).unwrap();
    assert_eq!(replay["status"], "hold");
    assert_eq!(replay["production_authorized"], false);
    let candidate = &replay["historical_quotes_checked"]["review_candidates"][0];
    assert_eq!(candidate["proposed"], json!([3, 3 + quote.chars().count()]));
    assert_eq!(candidate["status"], "pending_review");
    assert!(!replay.to_string().contains(quote));
    assert_eq!(fs::read(file).unwrap(), original);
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
