//! Offline calibration from operator-pinned, independently reviewed outcomes.
//! No network, deployment or modification of source claims.
use crate::{Result, hash, learning, pack, truth, valid_id};
use chrono::{DateTime, Utc};
use serde::Deserialize;
use serde_json::{Value, json};
use std::{
    collections::{BTreeMap, BTreeSet},
    fs,
    path::Path,
};

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Label {
    outcome_id: String,
    request_id: String,
    pack_sha256: String,
    evidence_id: String,
    reviewer_id: String,
    reviewed_at: String,
    accepted: bool,
}

struct Observation {
    host: String,
    subject: String,
    accepted: bool,
}

pub fn evaluate(root: &Path, file: &Path, pin: &str) -> Result<Value> {
    if !truth::strict()? {
        return Err("strict_verification_required");
    }
    let bytes = fs::read(file).map_err(|_| "feedback_unreadable")?;
    if hash(&bytes) != pin {
        return Err("feedback_changed");
    }
    let labels: Vec<Label> = serde_json::from_slice(&bytes).map_err(|_| "invalid_feedback")?;
    let mut outcomes = BTreeSet::new();
    let mut seen = BTreeSet::new();
    let mut docs = BTreeMap::new();
    let mut rows = vec![];
    for label in labels {
        let reviewed = label
            .reviewed_at
            .parse::<DateTime<Utc>>()
            .map_err(|_| "invalid_review_time")?;
        if !valid_id(&label.request_id)
            || !valid_id(&label.reviewer_id)
            || !valid_id(&label.outcome_id)
            || !valid_id(&label.evidence_id)
            || reviewed > Utc::now()
        {
            return Err("invalid_label");
        }
        if !outcomes.insert(label.outcome_id) {
            return Err("duplicate_outcome");
        }
        let path = root
            .join("evidence_packs")
            .join(format!("{}.json", label.request_id));
        if path.is_symlink() || root.join("evidence_packs").is_symlink() {
            return Err("invalid_pack_path");
        }
        let raw = fs::read(path).map_err(|_| "missing_pack")?;
        if hash(&raw) != label.pack_sha256 {
            return Err("pack_changed");
        }
        let p: Value = serde_json::from_slice(&raw).map_err(|_| "invalid_pack")?;
        if p["request_id"] != label.request_id
            || p["merged_requests"].is_array()
            || p["structured_data"]["production_eligible"] != true
            || p["structured_data"]["execution_mode"] != "strict"
            || p["structured_data"]["order_sha256"].is_string()
            || pack::export(&p, root)?["evidence"]
                .as_array()
                .is_none_or(Vec::is_empty)
        {
            return Err("ineligible_pack");
        }
        let evidence = p["evidence"].as_array().ok_or("invalid_evidence")?;
        let row = evidence
            .iter()
            .find(|r| r["id"] == label.evidence_id)
            .ok_or("missing_evidence")?;
        let verified = row["verification"]["verified_at"]
            .as_str()
            .unwrap_or("")
            .parse::<DateTime<Utc>>()
            .map_err(|_| "invalid_verification_time")?;
        if reviewed < verified {
            return Err("review_predates_verification");
        }
        let host = learning::host(row["source_url"].as_str().ok_or("missing_url")?)
            .ok_or("invalid_host")?;
        let subject = ["subject_id", "project_name", "name", "address"]
            .iter()
            .find_map(|k| {
                p["entity"][*k]
                    .as_str()
                    .map(str::trim)
                    .filter(|v| !v.is_empty())
            })
            .ok_or("missing_subject")?;
        let subject = hash(subject.to_lowercase().as_bytes());
        if !seen.insert((host.clone(), subject.clone())) {
            return Err("duplicate_subject_host");
        }
        for source in p["raw_sources"].as_array().ok_or("missing_sources")? {
            let key = hash(source["text"].as_str().ok_or("missing_text")?.as_bytes());
            if docs
                .insert(key, subject.clone())
                .is_some_and(|previous| previous != subject)
            {
                return Err("shared_document_across_subjects");
            }
        }
        rows.push(Observation {
            host,
            subject,
            accepted: label.accepted,
        });
    }
    let mut report = calibrate(&rows);
    report["feedback_sha256"] = json!(pin);
    report["policy_sha256"] = json!(truth::policy()?);
    report["created_at"] = json!(crate::now());
    Ok(report)
}

fn calibrate(rows: &[Observation]) -> Value {
    let mut train: BTreeMap<String, (usize, usize)> = BTreeMap::new();
    let mut validation = vec![];
    let mut subjects = BTreeSet::new();
    let mut hits = 0;
    for r in rows {
        if r.subject.as_bytes()[0].is_multiple_of(4) {
            subjects.insert(&r.subject);
            validation.push(r);
        } else {
            let count = train.entry(r.host.clone()).or_default();
            count.0 += usize::from(r.accepted);
            count.1 += 1;
            hits += usize::from(r.accepted);
        }
    }
    let n = validation.len();
    let rate = |yes: usize, total: usize| (yes + 1) as f64 / (total + 2) as f64;
    let baseline = rate(hits, rows.len() - n);
    let estimates: BTreeMap<_, _> = train
        .iter()
        .filter(|(_, (_, total))| *total >= 20)
        .map(|(host, (yes, total))| (host.clone(), rate(*yes, *total)))
        .collect();
    let mut scores: BTreeMap<String, (usize, f64, f64)> = BTreeMap::new();
    let (mut base, mut candidate) = (0., 0.);
    for r in validation {
        let score = scores.entry(r.host.clone()).or_default();
        let y = f64::from(r.accepted);
        let a = (baseline - y).powi(2);
        let b = (estimates.get(&r.host).unwrap_or(&baseline) - y).powi(2);
        score.0 += 1;
        score.1 += a;
        score.2 += b;
        base += a;
        candidate += b;
    }
    let mut blockers = vec![];
    if subjects.len() < 20 {
        blockers.push("insufficient_validation_subjects");
    }
    if estimates.len() < 2
        || estimates
            .keys()
            .any(|k| scores.get(k).is_none_or(|s| s.0 < 10))
    {
        blockers.push("insufficient_host_support");
    }
    if candidate >= base {
        blockers.push("no_holdout_gain");
    }
    if scores.values().any(|(_, a, b)| b > a) {
        blockers.push("host_regression");
    }
    let mut order = vec![];
    if blockers.is_empty() {
        order.extend(estimates.keys().cloned());
        order.sort_by(|a, b| estimates[b].total_cmp(&estimates[a]));
    }
    let mean = |x: f64| (n > 0).then(|| x / n as f64);
    json!({"schema":"claw-outcomes/1","metric":"review_acceptance_brier","production_authorized":false,
        "status":if blockers.is_empty(){"needs_review"}else{"hold"},"blockers":blockers,"order":order,
        "training":rows.len()-n,"validation":n,"validation_subjects":subjects.len(),
        "baseline_brier":mean(base),"candidate_brier":mean(candidate),"estimates":estimates,
        "training_counts":train,"validation_counts_and_squared_error":scores})
}

#[test]
fn no_promotion_on_sparse_or_reversed_feedback() {
    assert_eq!(calibrate(&[])["status"], "hold");
    let mut rows = vec![];
    for prefix in ["a", "0"] {
        for host in ["a", "b"] {
            for i in 0..22 {
                rows.push(Observation {
                    subject: format!("{prefix}{i}"),
                    host: host.into(),
                    accepted: host == "b",
                });
            }
        }
    }
    let good = calibrate(&rows);
    assert_eq!(good["status"], "needs_review");
    assert_eq!(good["order"], json!(["b", "a"]));
    assert_eq!(good["production_authorized"], false);
    for r in &mut rows[44..] {
        r.accepted = !r.accepted;
    }
    let worse = calibrate(&rows);
    assert_eq!(worse["order"], json!([]));
    assert_eq!(worse["status"], "hold");
}
