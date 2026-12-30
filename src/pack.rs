use crate::{Result, document, id, now, valid_id};
use serde_json::{Value, json};
use std::{
    collections::{HashMap, HashSet},
    fs,
    path::Path,
};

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
    if crate::truth::simulated(p) {
        return Err("simulated_input");
    }
    if p["contract_version"] != "observer-output/2.0"
        || p["capability_role"] != "observer"
        || !p["request_id"].as_str().is_some_and(valid_id)
        || !p["entity"].is_object()
        || !p["raw_sources"].is_array()
        || !p["evidence"].is_array()
        || !p["missing_data"].is_array()
    {
        return Err("invalid_pack");
    }
    Ok(())
}

fn read_raw(s: &Value, root: &Path, historical: bool) -> Result<Value> {
    let digest = s["content_hash"].as_str().ok_or("missing_hash")?;
    if digest.len() != 64 || !digest.bytes().all(|c| c.is_ascii_hexdigit()) {
        return Err("invalid_hash");
    }
    let path = Path::new(s["raw_path"].as_str().ok_or("missing_path")?);
    let ext = path
        .extension()
        .and_then(|v| v.to_str())
        .ok_or("invalid_path")?;
    let fmt = match ext {
        "pdf" => "pdf",
        "html" | "htm" => "html",
        "geojson" | "json" => "json",
        _ => return Err("unsupported_format"),
    };
    let local = root.join("raw_sources").join(format!("{digest}.{ext}"));
    if (!historical && path != local) || path.file_name() != local.file_name() || local.is_symlink()
    {
        return Err("invalid_source_path");
    }
    if !local.is_file() {
        return Err("missing_raw_source");
    }
    let bytes = fs::read(local).map_err(|_| "raw_read_failed")?;
    // parse_bytes verifies the digest before it consults the parsed-text cache.
    std::panic::catch_unwind(|| document::parse_bytes(fmt, bytes, digest))
        .map_err(|_| "parser_panicked")?
}

fn matches_raw(s: &Value, root: &Path) -> bool {
    read_raw(s, root, false).is_ok_and(|doc| doc["text"] == s["text"])
}

pub(crate) fn verify_replay(pack: &Value, root: &Path) -> Result<()> {
    check(pack)?;
    if !pack["raw_sources"]
        .as_array()
        .unwrap()
        .iter()
        .all(|s| matches_raw(s, root))
    {
        return Err("artifact_changed");
    }
    Ok(())
}

pub(crate) fn bound(s: &Value, e: &Value) -> bool {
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

#[derive(Default, serde::Serialize)]
pub(crate) struct QuoteAudit {
    same_offset: usize,
    moved_unique: usize,
    moved_ambiguous: usize,
    absent: usize,
    invalid_original: usize,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(crate) review_candidates: Option<Vec<Value>>,
}

// Historical Python packs may have relative paths. Never follow a recorded
// directory outside this workspace or grant a historical row export authority.
pub(crate) fn historical_hits<'a>(
    pack: &'a Value,
    root: &Path,
    audit: &mut QuoteAudit,
) -> Result<HashSet<&'a str>> {
    check(pack)?;
    let mut sources = HashMap::new();
    for s in pack["raw_sources"].as_array().unwrap() {
        let sid = s["id"].as_str().ok_or("source_id_missing")?;
        let mut replay = read_raw(s, root, true)?;
        let mut local = s.clone();
        local["text"] = replay["text"].take();
        if sources.insert(sid, (s, local)).is_some() {
            return Err("ambiguous_source");
        }
    }
    let mut hits = HashSet::new();
    let mut problem = None;
    for e in pack["evidence"].as_array().unwrap() {
        // This diagnostic measures exact quote availability, not how many
        // unbound summaries were produced by a legacy extractor.
        if e["quote_match"] != "exact" {
            continue;
        }
        let sid = e["source_id"].as_str().ok_or("source_id_missing")?;
        let (old, current) = sources.get(sid).ok_or("missing_source")?;
        if !bound(old, e) {
            audit.invalid_original += 1;
            problem = Some("unverified_quote");
            continue;
        }
        if !bound(current, e) {
            let text = current["text"].as_str().ok_or("missing_text")?;
            let quote = e["evidence_text"].as_str().ok_or("missing_quote")?;
            match (text.find(quote), text.rfind(quote)) {
                (None, _) => audit.absent += 1,
                (Some(byte), Some(last)) if byte == last => {
                    audit.moved_unique += 1;
                    if let Some(rows) = audit.review_candidates.as_mut() {
                        let start = text[..byte].chars().count();
                        rows.push(json!({
                            "status":"pending_review",
                            "request_id_sha256":crate::hash(pack["request_id"].as_str().unwrap().as_bytes()),
                            "evidence_id_sha256":crate::hash(e["id"].as_str().ok_or("evidence_id_missing")?.as_bytes()),
                            "raw_sha256":old["content_hash"],
                            "quote_sha256":crate::hash(quote.as_bytes()),
                            "original":[e["quote_start"],e["quote_end"]],
                            "proposed":[start,start+quote.chars().count()]
                        }));
                    }
                }
                _ => audit.moved_ambiguous += 1,
            }
            problem.get_or_insert("quote_not_reproduced");
            continue;
        }
        audit.same_offset += 1;
        hits.insert(sid);
    }
    if let Some(reason) = problem {
        return Err(reason);
    }
    if hits.is_empty() {
        return Err("no_exact_labels");
    }
    Ok(hits)
}

pub fn export(p: &Value, root: &Path) -> Result<Value> {
    check(p)?;
    // A caller can change both URLs without changing the raw bytes. Only
    // sources recorded by this workspace can be accepted automatically.
    let mut originals = HashMap::new();
    let mut excerpts = HashMap::new();
    let mut gaps = HashSet::new();
    let mut visited = HashSet::new();
    let mut strict = crate::truth::strict()? || p["structured_data"]["execution_mode"] == "strict";
    let mut requests = vec![&p["request_id"]];
    if let Some(ids) = p["merged_requests"].as_array() {
        requests.extend(ids);
    }
    for request in requests {
        let rid = request
            .as_str()
            .filter(|v| valid_id(v))
            .ok_or("invalid_request_id")?;
        if !visited.insert(rid) {
            continue;
        }
        let path = root.join("evidence_packs").join(format!("{rid}.json"));
        if path.is_symlink() || !path.is_file() {
            continue;
        }
        let mut local = crate::json_file(&path)?;
        if local["request_id"] == *request && local["entity"] == p["entity"] {
            check(&local)?;
            if local["structured_data"]["execution_mode"] == "strict" {
                strict = true;
            }
            for row in local["evidence"].as_array_mut().into_iter().flatten() {
                let id = row["id"].as_str().ok_or("evidence_id_missing")?.to_owned();
                if let Some(previous) = excerpts.get(&id) {
                    if previous != row {
                        return Err("ambiguous_evidence");
                    }
                } else {
                    excerpts.insert(id, row.take());
                }
            }
            gaps.extend(
                local["missing_data"]
                    .as_array()
                    .into_iter()
                    .flatten()
                    .cloned(),
            );
            for source in local["raw_sources"].as_array_mut().into_iter().flatten() {
                if let Some(id) = source["id"].as_str() {
                    originals
                        .entry(id.to_owned())
                        .or_insert_with(|| source.take());
                }
            }
        }
    }
    for gap in p["missing_data"].as_array().unwrap() {
        gaps.remove(gap);
    }
    if !gaps.is_empty() {
        return Err("incomplete_requirements");
    }
    let mut sources = HashMap::new();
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
    let mut evidence_ids = HashSet::new();
    let mut claim_ids = HashSet::new();
    let policy = crate::truth::policy()?;
    let production = strict
        && p["structured_data"]["production_eligible"] == true
        && p["structured_data"]["policy_sha256"] == policy
        && p["missing_data"] == json!([])
        && docs.len() == sources.len()
        && !excerpts.is_empty()
        && p["evidence"].as_array().unwrap().iter().all(|e| {
            let v = &e["verification"];
            v["independently_verified"] == true
                && v["verdict"] == "supported"
                && v["policy_sha256"] == policy
                && v["model_invocation_id"]
                    .as_str()
                    .is_some_and(|s| !s.is_empty())
                && ["request_sha256", "response_sha256"].iter().all(|k| {
                    v[*k]
                        .as_str()
                        .is_some_and(|s| s.len() == 64 && s.bytes().all(|b| b.is_ascii_hexdigit()))
                })
                && excerpts.get(e["id"].as_str().unwrap_or("")) == Some(e)
                && sources.contains_key(e["source_id"].as_str().unwrap_or(""))
                && sources.contains_key(v["corroborating_source_id"].as_str().unwrap_or(""))
        });
    for e in p["evidence"].as_array().unwrap() {
        let eid = e["id"]
            .as_str()
            .filter(|s| !s.is_empty())
            .ok_or("evidence_id_missing")?;
        let cid = e["claim_id"]
            .as_str()
            .filter(|s| !s.is_empty())
            .ok_or("claim_id_missing")?;
        if !evidence_ids.insert(eid) {
            return Err("ambiguous_evidence");
        }
        if !claim_ids.insert(cid) {
            return Err("ambiguous_claim");
        }
        // Validate the complete original record, including confidence, page and time.
        let good = excerpts.remove(eid).as_ref() == Some(e)
            && (!strict || production)
            && e["source_id"]
                .as_str()
                .and_then(|sid| sources.get(sid))
                .is_some_and(|(s, valid)| *valid && bound(s, e))
            && (production || e["claim"] == e["evidence_text"]);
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
    if !excerpts.is_empty() {
        return Err("incomplete_evidence");
    }
    let mut missing = p["missing_data"].clone();
    if strict
        && (!production
            || records.is_empty()
            || records.iter().any(|e| e["review_state"] != "auto_accepted"))
    {
        docs.clear();
        claims.clear();
        records.clear();
        missing
            .as_array_mut()
            .unwrap()
            .push(json!("Strict verification blocked KG export."));
    }
    Ok(
        json!({"format":"llm-kg-import","contract_version":"evidence-import/2.0","request_id":p["request_id"],
        "documents":docs,"evidence":records,"claims":claims,"missing_data":missing,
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
