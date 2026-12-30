//! Source ordering proposals only: no new providers, privileges or budgets.
use crate::{Result, hash, json_file, now};
use reqwest::Url;
use serde_json::{Value, json};
use std::{
    collections::{BTreeMap, HashSet},
    fs,
    path::Path,
};

fn host(url: &str) -> Option<String> {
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
    if record["schema"] != "claw-order/1"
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
    let mut paths = fs::read_dir(root.join("evidence_packs"))
        .map_err(|_| "missing_packs")?
        .map(|e| e.map(|f| f.path()).map_err(|_| "read_failed"))
        .collect::<Result<Vec<_>>>()?;
    paths.sort();
    let mut train = BTreeMap::<String, (usize, usize)>::new();
    let mut validation = vec![];
    let mut seen = HashSet::new();
    for path in paths {
        if path.is_symlink() || path.extension().and_then(|v| v.to_str()) != Some("json") {
            continue;
        }
        let pack = json_file(&path)?;
        if pack["structured_data"]["runtime"] != "rust" {
            continue;
        }
        let verified = crate::pack::export(&pack, root)?;
        let accepted: HashSet<_> = verified["evidence"]
            .as_array()
            .unwrap()
            .iter()
            .filter(|v| v["review_state"] == "auto_accepted")
            .filter_map(|v| v["source_id"].as_str())
            .collect();
        let mut row = vec![];
        for s in pack["raw_sources"].as_array().unwrap() {
            let Some(key) = s["source_url"].as_str().and_then(host) else {
                continue;
            };
            let fingerprint = s["content_hash"].as_str().ok_or("missing_hash")?.to_owned();
            if !seen.insert(fingerprint.clone()) {
                continue;
            }
            let ok = accepted.contains(s["id"].as_str().unwrap_or_default());
            row.push((key, fingerprint, ok));
        }
        if row.len() < 2 {
            continue;
        }
        if hash(pack["entity"].to_string().as_bytes()).as_bytes()[0].is_multiple_of(4) {
            validation.push(row);
        } else {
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
    for row in &validation {
        let old = row[0].2;
        let new = row
            .iter()
            .min_by_key(|(k, _, _)| order.iter().position(|v| v == k).unwrap_or(usize::MAX))
            .unwrap()
            .2;
        fixed += usize::from(!old && new);
        lost += usize::from(old && !new);
    }
    let status = if validation.len() >= 12 && fixed > 0 && lost == 0 {
        "needs_review"
    } else {
        "hold"
    };
    Ok(
        json!({"schema":"claw-order/1","status":status,"production_authorized":false,"created_at":now(),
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
