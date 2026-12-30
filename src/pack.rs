use crate::{Result, document, hash, id, now, valid_id};
use serde_json::{Value, json};
use std::{collections::HashSet, fs, path::Path};

fn terms(s: &str) -> Vec<String> {
    s.to_lowercase()
        .split(|ch: char| !ch.is_alphanumeric())
        .filter(|s| {
            !s.is_empty() && !matches!(*s, "the" | "a" | "and" | "of" | "is" | "for" | "in" | "to")
        })
        .map(String::from)
        .collect()
}

fn excerpt<'a>(text: &'a str, need: &str) -> Option<(usize, &'a str)> {
    let keywords = terms(need);
    if keywords.is_empty() {
        return None;
    }
    for line in text.lines() {
        let line = line.trim();
        if !(20..=8192).contains(&line.len()) {
            continue;
        }
        let tokens = terms(line);
        if keywords.iter().all(|k| tokens.contains(k)) {
            let byte = line.as_ptr() as usize - text.as_ptr() as usize;
            return Some((text[..byte].chars().count(), line));
        }
    }
    None
}

pub fn compile(entity: Value, needs: &[String], sources: Vec<Value>) -> Value {
    let mut evidence = Vec::new();
    let mut missing = Vec::new();
    let mut seen = HashSet::new();
    for need in needs {
        let mut found = false;
        for s in &sources {
            let Some((start, quote)) = excerpt(s["text"].as_str().unwrap(), need) else {
                continue;
            };
            found = true;
            if !seen.insert((s["id"].to_string(), start)) {
                continue;
            }
            evidence.push(json!({"contract_version":"evidence-artifact/2.0","id":id("ev"),"claim_id":id("claim"),
                "claim":quote,"source_id":s["id"],"source_title":s["source_title"],"publisher":s["publisher"],
                "source_url":s["source_url"],"source_type":s["source_type"],"evidence_text":quote,
                "retrieved_at":s["retrieved_at"],"observed_at":s["retrieved_at"],"confidence":0.0,
                "verified_by":[],"raw_content_hash":s["content_hash"],"quote_start":start,
                "quote_end":start+quote.chars().count(),"quote_match":"exact","extractor_version":"claw-rust/excerpt-v1"}));
        }
        if !found {
            missing.push(need);
        }
    }
    let actions: Vec<_> = missing
        .iter()
        .map(|need| format!("Acquire primary evidence for {need}"))
        .collect();
    json!({"contract_version":"observer-output/2.0","capability_role":"observer","request_id":id("task"),
       "entity":entity,"summary":format!("{} exact excerpts; {} unresolved requests.",evidence.len(),missing.len()),
       "structured_data":{"runtime":"rust","confidence_calibrated":false},"evidence":evidence,
       "raw_sources":sources,"missing_data":missing,"recommended_next_actions":actions,
       "verification_notes":[],"provider_trace":[],"created_at":now()})
}

fn check(p: &Value) -> Result<()> {
    if p["contract_version"] != "observer-output/2.0"
        || p["capability_role"] != "observer"
        || !p["request_id"].as_str().is_some_and(valid_id)
        || !p["entity"].is_object()
        || !p["raw_sources"].is_array()
        || !p["evidence"].is_array()
    {
        return Err("invalid_pack");
    }
    Ok(())
}

fn matches_raw(s: &Value, root: &Path) -> bool {
    let Some(digest) = s["content_hash"].as_str() else {
        return false;
    };
    if digest.len() != 64 || !digest.bytes().all(|c| c.is_ascii_hexdigit()) {
        return false;
    }
    let Some(file) = s["raw_path"].as_str() else {
        return false;
    };
    let path = Path::new(file);
    let Some(ext) = path.extension().and_then(|v| v.to_str()) else {
        return false;
    };
    let fmt = match ext {
        "pdf" => "pdf",
        "html" | "htm" => "html",
        "geojson" | "json" => "json",
        _ => return false,
    };
    if path != root.join("raw_sources").join(format!("{digest}.{ext}")) || path.is_symlink() {
        return false;
    }
    let Ok(bytes) = fs::read(path) else {
        return false;
    };
    if hash(&bytes) != digest {
        return false;
    }
    std::panic::catch_unwind(|| document::parse_bytes(fmt, bytes, digest))
        .ok()
        .and_then(Result::ok)
        .is_some_and(|doc| doc["text"] == s["text"])
}

fn bound(s: &Value, e: &Value) -> bool {
    let (Some(a), Some(b), Some(q), Some(text)) = (
        e["quote_start"].as_u64(),
        e["quote_end"].as_u64(),
        e["evidence_text"].as_str(),
        s["text"].as_str(),
    ) else {
        return false;
    };
    a < b
        && b <= text.len() as u64
        && !q.trim().is_empty()
        && q.chars().count() as u64 == b - a
        && e["quote_match"] == "exact"
        && e["source_url"] == s["source_url"]
        && e["raw_content_hash"] == s["content_hash"]
        && text
            .chars()
            .skip(a as usize)
            .take((b - a) as usize)
            .eq(q.chars())
}

pub fn export(p: &Value, root: &Path) -> Result<Value> {
    check(p)?;
    // A caller can change both URLs without changing the raw bytes. Only
    // sources recorded by this workspace can be accepted automatically.
    let mut originals = std::collections::HashMap::new();
    let mut requests = vec![&p["request_id"]];
    if let Some(ids) = p["merged_requests"].as_array() {
        requests.extend(ids);
    }
    for request in requests {
        let rid = request
            .as_str()
            .filter(|v| valid_id(v))
            .ok_or("invalid_request_id")?;
        let path = root.join("evidence_packs").join(format!("{rid}.json"));
        if path.is_symlink() || !path.is_file() {
            continue;
        }
        let mut local = crate::json_file(&path)?;
        if local["request_id"] == *request && local["entity"] == p["entity"] {
            for source in local["raw_sources"].as_array_mut().into_iter().flatten() {
                if let Some(id) = source["id"].as_str() {
                    originals
                        .entry(id.to_owned())
                        .or_insert_with(|| source.take());
                }
            }
        }
    }
    let mut sources = std::collections::HashMap::new();
    let mut docs = vec![];
    for s in p["raw_sources"].as_array().unwrap() {
        let sid = s["id"].as_str().ok_or("source_id_missing")?;
        if sources.contains_key(sid) {
            return Err("ambiguous_source");
        }
        let valid = originals.get(sid) == Some(s) && matches_raw(s, root);
        sources.insert(sid, (s, valid));
        if !valid {
            continue;
        }
        let kind = if s["source_type"].as_str().is_some_and(|t| t.contains("pdf")) {
            "pdf"
        } else {
            "md"
        };
        docs.push(json!({"id":sid,"title":s["source_title"],"source_path":s["raw_path"],"source_type":kind,
            "content":s["text"],"hash":s["content_hash"],"metadata":{"source_url":s["source_url"],"publisher":s["publisher"],
            "retrieved_at":s["retrieved_at"],"llm_claw_source_type":s["source_type"]}}));
    }
    let mut claims = vec![];
    let mut records = vec![];
    for e in p["evidence"].as_array().unwrap() {
        let good = e["source_id"]
            .as_str()
            .and_then(|sid| sources.get(sid))
            .is_some_and(|(s, valid)| *valid && bound(s, e))
            && e["claim"] == e["evidence_text"];
        let state = if good {
            "auto_accepted"
        } else {
            "pending_review"
        };
        let note = if good {
            "Exact raw-source excerpt verified."
        } else {
            "Source, claim or quote requires review."
        };
        records.push(json!({"id":e["id"],"source_id":e["source_id"],"quote":e["evidence_text"],"page_number":e["page_number"],
            "url":e["source_url"],"source_mode":"native_text","confidence":e["confidence"],"review_state":state,
            "source_content_hash":e["raw_content_hash"],"quote_start":e["quote_start"],"quote_end":e["quote_end"],
            "observed_at":e["observed_at"],"extractor_version":e["extractor_version"],"governance_notes":note}));
        claims.push(json!({"id":e["claim_id"],"text":e["claim"],"source_ids":[e["source_id"]],"evidence_ids":[e["id"]],
            "confidence":e["confidence"],"status":if good{"active"}else{"uncertain"},"review_state":state,
            "observed_at":e["observed_at"],"governance_notes":note}));
    }
    Ok(
        json!({"format":"llm-kg-import","contract_version":"evidence-import/2.0","request_id":p["request_id"],
        "documents":docs,"evidence":records,"claims":claims,"missing_data":p["missing_data"],
        "recommended_next_actions":p["recommended_next_actions"]}),
    )
}

pub fn merge(mut base: Value, others: Vec<Value>) -> Result<Value> {
    check(&base)?;
    let mut ids = Vec::new();
    for p in std::iter::once(&base).chain(&others) {
        if let Some(children) = p["merged_requests"].as_array() {
            ids.extend(children.iter().cloned());
        } else {
            ids.push(p["request_id"].clone());
        }
    }
    base["merged_requests"] = json!(ids);
    base.as_object_mut().unwrap().remove("artifact_path");
    for other in others {
        check(&other)?;
        if base["entity"] != other["entity"] {
            return Err("different_entity");
        }
        for key in [
            "evidence",
            "raw_sources",
            "missing_data",
            "candidate_sources",
            "provider_trace",
            "source_fetch_diagnostics",
            "recommended_next_actions",
            "verification_notes",
        ] {
            if base[key].is_null() {
                base[key] = json!([]);
            }
            let rows = base[key].as_array_mut().ok_or("invalid_pack")?;
            for entry in other[key].as_array().into_iter().flatten() {
                if rows.contains(entry) {
                    continue;
                }
                if !entry["id"].is_null() && rows.iter().any(|x| x["id"] == entry["id"]) {
                    if key == "raw_sources"
                        && rows.iter().any(|x| {
                            x["id"] == entry["id"]
                                && x["content_hash"] == entry["content_hash"]
                                && x["text"] == entry["text"]
                        })
                    {
                        continue;
                    }
                    return Err("conflicting_record");
                }
                rows.push(entry.clone());
            }
        }
    }
    base["request_id"] = json!(id("task"));
    base["summary"] = json!(format!(
        "{} merged evidence items; unresolved requirements retained.",
        base["evidence"].as_array().unwrap().len()
    ));
    Ok(base)
}
