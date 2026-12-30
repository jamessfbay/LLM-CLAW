use crate::{MAX_BYTES, Result, atomic, browser, document, hash, id, now, pack, transport};
use rayon::prelude::*;
use reqwest::Url;
use serde::Deserialize;
use serde_json::{Value, json};
use std::{env, fs, io::Read, path::Path};

#[derive(Deserialize)]
struct Seed {
    provider: String,
    title: String,
    url: String,
    #[serde(default)]
    publisher: Option<String>,
    #[serde(default)]
    is_official: bool,
}
#[derive(Deserialize)]
struct Task {
    entity: Value,
    data_needed: Vec<String>,
    #[serde(default)]
    seed_sources: Vec<Seed>,
    #[serde(default)]
    provider_policy: Value,
    #[serde(default)]
    source_policy: Value,
}
pub fn validate(input: &Value) -> Result<()> {
    let task: Task = serde_json::from_value(input.clone()).map_err(|_| "invalid_task")?;
    if task
        .seed_sources
        .iter()
        .any(|s| s.provider == "mock" || s.url.trim().to_lowercase().starts_with("mock:"))
    {
        return Err("mock_seed_forbidden");
    }
    if !task.entity.is_object()
        || task.data_needed.is_empty()
        || task.data_needed.len() > 200
        || task
            .data_needed
            .iter()
            .any(|s| s.trim().is_empty() || s.len() > 1024)
        || task.seed_sources.len() > 200
        || task.source_policy["max_sources"]
            .as_u64()
            .is_some_and(|n| !(1..=200).contains(&n))
    {
        return Err("invalid_task");
    }
    Ok(())
}
pub fn list(name: &str) -> Vec<String> {
    env::var(name)
        .unwrap_or_default()
        .split(',')
        .map(|s| s.trim().to_lowercase())
        .filter(|s| !s.is_empty())
        .collect()
}

fn local(url: &Url, limit: usize) -> Result<Vec<u8>> {
    let path = url
        .to_file_path()
        .map_err(|_| "invalid_file_path")?
        .canonicalize()
        .map_err(|_| "file_not_found")?;
    let roots = env::var_os("LLM_CLAW_SOURCE_FILE_ROOTS").unwrap_or_default();
    if !path.is_file()
        || !env::split_paths(&roots)
            .filter(|p| p.is_absolute())
            .filter_map(|p| p.canonicalize().ok())
            .any(|p| path.starts_with(p))
    {
        return Err("file_path_not_allowed");
    }
    let mut data = Vec::new();
    fs::File::open(path)
        .and_then(|file| file.take(limit as u64 + 1).read_to_end(&mut data))
        .map_err(|_| "file_read_failed")?;
    Ok(data)
}

fn gap(text: &str) -> Option<&'static str> {
    let t = text.to_lowercase();
    if [
        "access denied",
        "verify you are human",
        "checking your browser",
        "request rate threshold exceeded",
        "complete the challenge",
        "automated access to our sites",
        "captcha required",
        "maintenance mode",
    ]
    .iter()
    .any(|m| t.contains(m))
    {
        Some("blocked_response")
    } else if t.trim().chars().count() < 40 || (t.len() < 500 && t.contains("enable javascript")) {
        Some("insufficient_text")
    } else {
        None
    }
}

fn persist(
    store: &Path,
    bytes: Vec<u8>,
    format: &str,
    diag: &mut Value,
) -> Result<(String, String)> {
    let digest = hash(&bytes);
    let path = store.join("raw_sources").join(format!("{digest}.{format}"));
    atomic(&path, &bytes)?;
    diag["raw_path"] = json!(path);
    diag["bytes"] = json!(bytes.len());
    let mut parsed = std::panic::catch_unwind(|| document::parse_bytes(format, bytes, &digest))
        .map_err(|_| "parser_panicked")??;
    let text = match parsed["text"].take() {
        Value::String(t) => t,
        _ => return Err("missing_text"),
    };
    diag["text_length"] = json!(text.chars().count());
    Ok((digest, text))
}

fn source(seed: &Seed, store: &Path, net: bool, diag: &mut Value) -> Result<Value> {
    let url = Url::parse(&seed.url).map_err(|_| "invalid_source_url")?;
    let limit = env::var("LLM_CLAW_SOURCE_MAX_BYTES")
        .ok()
        .and_then(|s| s.parse::<usize>().ok())
        .unwrap_or(10_000_000)
        .min(MAX_BYTES);
    let allowed = list("LLM_CLAW_SOURCE_ALLOWED_HOSTS");
    let mut mime = String::new();
    let bytes = if url.scheme() == "file" {
        diag["fetch_mode"] = json!("file");
        local(&url, limit)?
    } else {
        if !net {
            return Err("network_disabled");
        }
        let agent = env::var("CLAW_SOURCE_USER_AGENT")
            .or_else(|_| env::var("NOX_SEC_USER_AGENT"))
            .unwrap_or_else(|_| "LLM-CLAW/1.0".into());
        let (status, ct, enc, final_url, data) =
            transport::download(&seed.url, &allowed, &agent, limit)?;
        diag["http_status"] = json!(status);
        diag["content_type"] = json!(ct);
        diag["final_url"] = json!(final_url);
        diag["bytes"] = json!(data.len());
        if !(200..300).contains(&status) {
            return Err("http_status_not_allowed");
        }
        mime = ct.to_lowercase();
        match enc.trim().to_lowercase().as_str() {
            "" | "identity" => data,
            "gzip" | "x-gzip" => {
                let mut decoded = Vec::new();
                flate2::read::GzDecoder::new(&data[..])
                    .take(limit as u64 + 1)
                    .read_to_end(&mut decoded)
                    .map_err(|_| "invalid_content_encoding")?;
                decoded
            }
            _ => return Err("unsupported_content_encoding"),
        }
    };
    if bytes.len() > limit {
        return Err("source_too_large");
    }
    let format = if bytes.starts_with(b"%PDF-") {
        "pdf"
    } else if mime.contains("json")
        || url.path().ends_with(".json")
        || url.path().ends_with(".geojson")
    {
        serde_json::from_slice::<Value>(&bytes).map_err(|_| "invalid_json")?;
        "json"
    } else {
        "html"
    };
    let (mut digest, mut text) = persist(store, bytes, format, diag)?;
    if gap(&text) == Some("insufficient_text")
        && format == "html"
        && url.scheme() == "https"
        && env::var("CLAW_ENABLE_BROWSER_FETCH").as_deref() == Ok("1")
    {
        diag["initial_raw_path"] = diag["raw_path"].clone();
        let (engine, rendered) = browser::render(&url, &allowed, limit)?;
        diag["fetch_mode"] = json!(engine);
        (digest, text) = persist(store, rendered, format, diag)?;
    }
    if let Some(reason) = gap(&text) {
        return Err(reason);
    }
    let official = url.scheme() == "https"
        && url
            .host_str()
            .is_some_and(|h| list("CLAW_OFFICIAL_HOSTS").iter().any(|v| v == h));
    let kind = match (format, url.scheme(), official) {
        ("json", _, true) => "government_api",
        ("pdf", "file", _) => "local_pdf",
        ("pdf", _, true) => "official_pdf",
        ("pdf", _, false) => "pdf",
        (_, "file", _) => "local_html",
        (_, _, true) => "official_html",
        _ => "webpage",
    };
    Ok(
        json!({"id":format!("src_{}_{}",&digest[..16],&hash(seed.url.as_bytes())[..12]),"candidate_id":diag["candidate_id"],
        "source_url":seed.url,"source_title":seed.title,"publisher":seed.publisher,"source_type":kind,"retrieved_at":now(),
        "content_hash":digest,"raw_path":diag["raw_path"],"text":text,
        "metadata":{"parser_runtime":"rust","fetch_mode":diag["fetch_mode"],"format":format}}),
    )
}

pub fn run(input: Value, store: &Path, net: bool, context: Option<&Value>) -> Result<Value> {
    validate(&input)?;
    let (extra, traces) = if net
        && input["seed_sources"].as_array().is_none_or(Vec::is_empty)
        && !list("LLM_CLAW_SOURCE_ALLOWED_HOSTS").is_empty()
    {
        crate::discovery::discover(&input)
    } else {
        (vec![], vec![])
    };
    let mut task: Task = serde_json::from_value(input).map_err(|_| "invalid_task")?;
    for link in extra {
        task.seed_sources
            .push(serde_json::from_value(link).map_err(|_| "invalid_candidate")?);
    }
    let n = task.source_policy["max_sources"].as_u64().unwrap_or(50) as usize;
    let allowed = list("LLM_CLAW_PROVIDER_ALLOWLIST");
    let permits = |p: &str| {
        (allowed.is_empty() || allowed.iter().any(|v| v == p))
            && task
                .provider_policy
                .get("allowed_providers")
                .is_none_or(|a| a.as_array().is_some_and(|v| v.iter().any(|s| s == p)))
    };
    let order = crate::learning::load_order(store)?;
    if !order.is_empty() {
        task.seed_sources
            .sort_by_cached_key(|s| crate::learning::priority(&order, &s.url));
    }
    let mut seen = std::collections::HashSet::new();
    let seeds: Vec<_> = task
        .seed_sources
        .iter()
        .filter(|s| seen.insert(&s.url))
        .take(n)
        .collect();
    let mut sources = Vec::new();
    let mut candidates = Vec::new();
    let mut diagnostics = Vec::new();
    let mut total = 0;
    for chunk in seeds.chunks(4) {
        let items:Vec<_>=chunk.par_iter().map(|seed|{
            let candidate=json!({"id":id("cand"),"provider":seed.provider,"title":seed.title,"url":seed.url,
                "is_official":seed.is_official,"publisher":seed.publisher});
            let mut diag=json!({"id":id("fetch"),"candidate_id":candidate["id"],"title":seed.title,
                "url":seed.url,"fetch_mode":"rust_http","created_at":now()});
            let result=if !permits(&seed.provider) || !(matches!(seed.provider.as_str(),"crawler"|"government_api") || crate::discovery::SEARCH.contains(&seed.provider.as_str())){
                Err("provider_not_enabled")
            }else if total>=MAX_BYTES{Err("pack_capacity")}else{source(seed,store,net,&mut diag)};
            (candidate,diag,result)
        }).collect();
        for (candidate, mut diag, result) in items {
            match result {
                Ok(s) if total + s["text"].as_str().unwrap().len() <= MAX_BYTES => {
                    total += s["text"].as_str().unwrap().len();
                    sources.push(s);
                    diag["status"] = json!("fetched");
                }
                err => {
                    diag["status"] = json!("dropped");
                    diag["drop_reason"] = json!(err.err().unwrap_or("pack_capacity"));
                }
            }
            candidates.push(candidate);
            diagnostics.push(diag);
        }
    }
    let can_verify = net
        && task.provider_policy["allowed_providers"]
            .as_array()
            .is_some_and(|ps| ps.iter().any(|v| v == "claude"));
    let mut output = pack::compile(task.entity, &task.data_needed, sources);
    output["candidate_sources"] = json!(candidates);
    output["provider_trace"] = json!(traces);
    if !order.is_empty() {
        output["structured_data"]["order_sha256"] =
            json!(env::var("CLAW_APPROVED_ORDER_SHA256").ok());
    }
    output["source_fetch_diagnostics"] = json!(diagnostics);
    if let Some(ctx) = context {
        for k in [
            "correlation_id",
            "decision_id",
            "run_id",
            "step_id",
            "input_hash",
        ] {
            output[k] = ctx[k].clone();
        }
    }
    crate::truth::apply(&mut output, store, can_verify)?;
    Ok(output)
}
