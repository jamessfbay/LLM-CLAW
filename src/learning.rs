//! Source ordering proposals only: no new providers, privileges or budgets.
use crate::{Result, hash, json_file, now};
use reqwest::Url;
use serde_json::{Value, json};
use std::{
    collections::{BTreeMap, HashSet},
    fs,
    path::Path,
};

pub(crate) fn host(url: &str) -> Option<String> {
    let u = Url::parse(url).ok()?;
    if u.scheme() != "https" {
        return None;
    }
    Some(hash(u.host_str()?.as_bytes()))
}

pub fn load_order(root: &Path) -> Result<Vec<String>> {
    let Ok(pin) = std::env::var("CLAW_APPROVED_ORDER_SHA256") else {
        return Ok(vec![]);
    };
    let path = root.join("approved_order.json");
    if path.is_symlink() {
        return Err("invalid_order");
    }
    let data = fs::read(path).map_err(|_| "missing_order")?;
    if hash(&data) != pin {
        return Err("order_changed");
    }
    let record: Value = serde_json::from_slice(&data).map_err(|_| "invalid_order")?;
    let reviewed = record["schema"] == "claw-outcomes/1"
        && crate::truth::strict()?
        && record["policy_sha256"] == crate::truth::policy()?
        && record["blockers"] == json!([]);
    if (!reviewed && record["schema"] != "claw-order/1")
        || record["status"] != "needs_review"
        || record["production_authorized"] != false
    {
        return Err("invalid_order");
    }
    serde_json::from_value(record["order"].clone()).map_err(|_| "invalid_order")
}

pub fn priority(order: &[String], url: &str) -> usize {
    host(url)
        .and_then(|key| order.iter().position(|v| v == &key))
        .unwrap_or(usize::MAX)
}

pub fn propose(root: &Path) -> Result<Value> {
    evaluate(root, false, false)
}

type Observation = (String, String, bool);

fn cohort(
    pack: &Value,
    root: &Path,
    historical: bool,
    audit: &mut crate::pack::QuoteAudit,
) -> Result<Vec<Observation>> {
    if crate::truth::simulated(pack) {
        return Err("simulated_input");
    }
    if pack["merged_requests"].is_array() || pack["structured_data"]["order_sha256"].is_string() {
        return Err("not_original_order");
    }
    let native = pack["structured_data"]["runtime"] == "rust";
    if historical == native {
        return Err("different_runtime");
    }
    let sources = pack["raw_sources"].as_array().ok_or("invalid_pack")?;
    if sources.len() < 2 {
        return Err("too_few_sources");
    }
    let verified;
    let accepted = if historical {
        crate::pack::historical_hits(pack, root, audit)?
    } else {
        verified = crate::pack::export(pack, root)?;
        let evidence = verified["evidence"].as_array().unwrap();
        if verified["documents"].as_array().unwrap().len() != sources.len()
            || evidence
                .iter()
                .any(|e| e["review_state"] != "auto_accepted")
        {
            return Err("unverified_pack");
        }
        evidence
            .iter()
            .filter_map(|e| e["source_id"].as_str())
            .collect()
    };
    let mut row = vec![];
    let mut inputs = HashSet::new();
    for s in sources {
        let key = s["source_url"].as_str().and_then(host).ok_or("not_https")?;
        let fingerprint = s["content_hash"].as_str().ok_or("missing_hash")?;
        if !inputs.insert(fingerprint) {
            return Err("duplicate_within_pack");
        }
        row.push((
            key,
            fingerprint.to_owned(),
            accepted.contains(s["id"].as_str().ok_or("source_id_missing")?),
        ));
    }
    Ok(row)
}

pub fn evaluate(root: &Path, historical: bool, suggest_offsets: bool) -> Result<Value> {
    let mut paths = fs::read_dir(root.join("evidence_packs"))
        .map_err(|_| "missing_packs")?
        .map(|e| e.map(|f| f.path()).map_err(|_| "read_failed"))
        .collect::<Result<Vec<_>>>()?;
    paths.sort();
    let mut train = BTreeMap::<String, (usize, usize)>::new();
    let mut validation = vec![];
    let mut seen = HashSet::new();
    let mut entities = HashSet::new();
    let mut skipped = BTreeMap::<&str, usize>::new();
    let mut eligible = BTreeMap::new();
    let mut scanned = 0;
    let mut ignored_unbound = 0;
    let mut audit = crate::pack::QuoteAudit::default();
    if historical && suggest_offsets {
        audit.review_candidates = Some(Vec::new());
    }
    for path in paths {
        if path.is_symlink() || path.extension().and_then(|v| v.to_str()) != Some("json") {
            continue;
        }
        scanned += 1;
        let pack = json_file(&path)?;
        if historical && pack["contract_version"] == "observer-output/2.0" {
            ignored_unbound += pack["evidence"]
                .as_array()
                .into_iter()
                .flatten()
                .filter(|e| e["quote_match"] != "exact")
                .count();
        }
        let row = match cohort(&pack, root, historical, &mut audit) {
            Ok(row) => row,
            Err(reason) => {
                *skipped.entry(reason).or_default() += 1;
                continue;
            }
        };
        let entity = hash(pack["entity"].to_string().as_bytes());
        // Cohort priority must not depend on observed success.
        let inputs: Vec<_> = row.iter().map(|(host, raw, _)| (host, raw)).collect();
        let key = hash(&serde_json::to_vec(&(&entity, inputs)).unwrap());
        if let Some((_, prior)) = eligible.get(&key) {
            if prior != &row {
                return Err("conflicting_panel_labels");
            }
            *skipped.entry("duplicate_panel").or_default() += 1;
        } else {
            eligible.insert(key, (entity, row));
        }
    }
    // Select whole panels in deterministic order. Removing a single repeated
    // source can change the baseline, including flipping a loss into a gain.
    let mut training_panels = 0;
    for (entity, row) in eligible.into_values() {
        let holdout = entity.as_bytes()[0].is_multiple_of(4);
        if row.iter().any(|(_, h, _)| seen.contains(h)) {
            *skipped.entry("overlapping_panel").or_default() += 1;
            continue;
        }
        if holdout && !entities.insert(entity.clone()) {
            *skipped.entry("repeated_holdout_entity").or_default() += 1;
            continue;
        }
        seen.extend(row.iter().map(|(_, h, _)| h.clone()));
        if holdout {
            validation.push((entity, row));
        } else {
            training_panels += 1;
            for (k, _, ok) in row {
                let stats = train.entry(k).or_default();
                stats.0 += usize::from(ok);
                stats.1 += 1;
            }
        }
    }
    let mut order: Vec<_> = train
        .iter()
        .filter(|(_, v)| v.1 >= 12)
        .map(|(k, _)| k.clone())
        .collect();
    order.sort_by_key(|k| {
        let (hits, n) = train[k];
        std::cmp::Reverse(10000 * (hits + 1) / (n + 2))
    });
    let (mut fixed, mut lost) = (0, 0);
    for (_, row) in &validation {
        let old = row[0].2;
        let new = row
            .iter()
            .min_by_key(|(k, _, _)| order.iter().position(|v| v == k).unwrap_or(usize::MAX))
            .unwrap()
            .2;
        fixed += usize::from(!old && new);
        lost += usize::from(old && !new);
    }
    let mut blockers = vec![];
    if historical {
        blockers.push("historical_only");
    }
    if order.is_empty() {
        blockers.push("insufficient_host_support");
    }
    if validation.len() < 12 {
        blockers.push("insufficient_validation");
    }
    if !validation.is_empty() && fixed == 0 {
        blockers.push("no_improvement");
    }
    if lost > 0 {
        blockers.push("regression");
    }
    let status = if blockers.is_empty() {
        "needs_review"
    } else {
        "hold"
    };
    Ok(
        json!({"schema":if historical{"claw-historical-replay/1"}else{"claw-order/1"},
        "scanned":scanned,"excluded":skipped,"training_panels":training_panels,"blockers":blockers,"ignored_unbound":ignored_unbound,
        "historical_quotes_checked":historical.then_some(audit),
        "status":status,"production_authorized":false,"created_at":now(),
        "order":order,"metric":"first_source_with_exact_excerpt","validation":validation.len(),"fixed":fixed,"lost":lost,
        "training":train,"cohort_sha256":hash(&serde_json::to_vec(&validation).unwrap())}),
    )
}

#[test]
fn rank_cannot_introduce_a_source() {
    let order = vec![hash(b"example.org")];
    assert_eq!(priority(&order, "https://example.org/file"), 0);
    assert_eq!(
        priority(&order, "https://example.org.invalid/file"),
        usize::MAX
    );
}
