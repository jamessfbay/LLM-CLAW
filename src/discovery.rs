//! Search responses are hints only. Do not import provider summaries as evidence.
use crate::{Result, acquire::list, now};
use reqwest::{Url, blocking::Client, redirect::Policy};
use serde_json::{Value, json};
use std::{
    env,
    io::Read,
    time::{Duration, Instant},
};

pub const SEARCH: &[&str] = &[
    "search_api",
    "perplexity",
    "github",
    "stack_exchange",
    "hacker_news",
    "aisa_exa",
    "aisa_tavily",
    "aisa_scholar",
    "aisa_reddit",
    "aisa_twitter",
    "gemini",
    "openai_web_search",
];
fn key(provider: &str) -> Option<&'static str> {
    match provider {
        "claude" => Some("ANTHROPIC_API_KEY"),
        "search_api" => Some("SEARCH_API_KEY"),
        "perplexity" => Some("PERPLEXITY_API_KEY"),
        "openai_web_search" => Some("OPENAI_API_KEY"),
        "gemini" => Some("GEMINI_API_KEY"),
        p if p.starts_with("aisa_") => Some("AISA_API_KEY"),
        _ => None,
    }
}
pub fn providers() -> Value {
    let allowed = list("LLM_CLAW_PROVIDER_ALLOWLIST");
    Value::Array(
        ["crawler", "government_api", "claude"]
            .iter()
            .chain(SEARCH)
            .map(|p| {
                let enabled = allowed.iter().any(|a| a == p)
                    || (allowed.is_empty() && matches!(*p, "crawler" | "government_api"));
                let configured = key(p)
                    .is_none_or(|name| env::var(name).is_ok_and(|s| !s.trim().is_empty()))
                    && (*p != "claude"
                        || env::var("CLAW_VERIFIER_MODEL").is_ok_and(|s| !s.trim().is_empty()));
                json!({"provider":p,"enabled":enabled,"configured":configured,"runtime":"rust"})
            })
            .collect(),
    )
}

fn links(obj: &Value, out: &mut Vec<Value>, p: &str) {
    if out.len() >= 10 {
        return;
    }
    match obj {
        Value::Array(items) => {
            for item in items {
                links(item, out, p);
            }
        }
        Value::Object(map) => {
            let url = ["html_url", "link", "uri", "url", "permalink", "tweet_url"]
                .iter()
                .find_map(|k| obj[*k].as_str());
            if let Some(url) = url {
                let url = if p == "aisa_reddit" && url.starts_with('/') {
                    format!("https://www.reddit.com{url}")
                } else {
                    url.into()
                };
                if let Ok(parsed) = Url::parse(&url)
                    && parsed.scheme() == "https"
                    && parsed.username().is_empty()
                    && parsed.password().is_none()
                    && !out.iter().any(|v| v["url"] == url)
                {
                    let title = obj["title"]
                        .as_str()
                        .unwrap_or(&url)
                        .chars()
                        .take(300)
                        .collect::<String>();
                    out.push(json!({"title":title,"url":url,"provider":p}));
                }
            } else {
                for v in map.values() {
                    links(v, out, p);
                }
            }
        }
        _ => {}
    }
}

fn search(p: &str, q: &str, receipt: &mut Value) -> Result<Vec<Value>> {
    let c = Client::builder()
        .no_proxy()
        .redirect(Policy::none())
        .timeout(Duration::from_secs(15))
        .user_agent("LLM-CLAW/1.0")
        .build()
        .map_err(|_| "client_failed")?;
    let secret = key(p).and_then(|k| env::var(k).ok()).unwrap_or_default();
    let post = |url: &str, data: Value| {
        c.post(url)
            .bearer_auth(&secret)
            .header("content-type", "application/json")
            .body(data.to_string())
    };
    let req = match p {
        "search_api" => c
            .get("https://www.searchapi.io/api/v1/search")
            .bearer_auth(&secret)
            .query(&[("engine", "google"), ("q", q)]),
        "perplexity" => post(
            "https://api.perplexity.ai/search",
            json!({"query":q,"max_results":10}),
        ),
        "github" => c
            .get("https://api.github.com/search/issues")
            .query(&[("q", format!("{q} is:issue")), ("per_page", "10".into())]),
        "stack_exchange" => c
            .get("https://api.stackexchange.com/2.3/search/advanced")
            .query(&[("q", q), ("site", "stackoverflow"), ("pagesize", "10")]),
        "hacker_news" => c
            .get("https://hn.algolia.com/api/v1/search_by_date")
            .query(&[("query", q), ("hitsPerPage", "10")]),
        "aisa_exa" => post(
            "https://api.aisa.one/apis/v1/exa/search",
            json!({"query":q,"numResults":5}),
        ),
        "aisa_tavily" => post(
            "https://api.aisa.one/apis/v1/tavily/search",
            json!({"query":q,"max_results":5}),
        ),
        "aisa_scholar" => post(
            "https://api.aisa.one/apis/v1/scholar/search/scholar",
            json!({}),
        )
        .query(&[("query", q), ("max_num_results", "5")]),
        "aisa_reddit" => c
            .get("https://api.aisa.one/apis/v1/reddit/search")
            .bearer_auth(&secret)
            .query(&[("query", q), ("limit", "10")]),
        "aisa_twitter" => c
            .get("https://api.aisa.one/apis/v1/twitter/tweet/advanced_search")
            .bearer_auth(&secret)
            .query(&[("query", q), ("queryType", "Latest")]),
        "openai_web_search" => post(
            "https://api.openai.com/v1/responses",
            json!({
            "model":env::var("LLM_CLAW_OPENAI_MODEL").unwrap_or_else(|_|"gpt-4.1-mini".into()),
            "tools":[{"type":"web_search"}],"input":q}),
        ),
        "gemini" => {
            let model =
                env::var("LLM_CLAW_GEMINI_MODEL").unwrap_or_else(|_| "gemini-2.5-flash".into());
            if !model
                .bytes()
                .all(|c| c.is_ascii_alphanumeric() || matches!(c, b'.' | b'-' | b'_'))
            {
                return Err("invalid_model");
            }
            c.post(format!(
                "https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"
            ))
            .header("x-goog-api-key", secret)
            .header("content-type", "application/json")
            .body(
                json!({"contents":[{"parts":[{"text":q}]}],"tools":[{"google_search":{}}]})
                    .to_string(),
            )
        }
        _ => return Err("unsupported_provider"),
    };
    let req = req.build().map_err(|_| "invalid_request")?;
    let input = req
        .body()
        .and_then(|b| b.as_bytes())
        .unwrap_or_else(|| req.url().as_str().as_bytes());
    receipt["request_sha256"] = json!(crate::hash(input));
    let res = c.execute(req).map_err(|_| "provider_failed")?;
    receipt["http_status"] = json!(res.status().as_u16());
    if !res.status().is_success() {
        return Err("provider_http_error");
    }
    let mut bytes = Vec::new();
    res.take(4_000_001)
        .read_to_end(&mut bytes)
        .map_err(|_| "provider_read_failed")?;
    if bytes.len() > 4_000_000 {
        return Err("provider_response_too_large");
    }
    let mut links_found = Vec::new();
    let response: Value = serde_json::from_slice(&bytes).map_err(|_| "invalid_search_response")?;
    receipt["response_sha256"] = json!(crate::hash(&bytes));
    if matches!(p, "openai_web_search" | "gemini") {
        receipt["model_invocation_id"] =
            response[if p == "gemini" { "responseId" } else { "id" }].clone();
        receipt["model"] = response[if p == "gemini" {
            "modelVersion"
        } else {
            "model"
        }]
        .clone();
    }
    let rows = match p {
        "search_api" => &response["organic_results"],
        "perplexity" => &response["results"],
        _ => &response,
    };
    if matches!(p, "search_api" | "perplexity") && !rows.is_array() {
        return Err("invalid_search_response");
    }
    links(rows, &mut links_found, p);
    Ok(links_found)
}

pub fn discover(input: &Value) -> (Vec<Value>, Vec<Value>) {
    let mut traces = vec![];
    let mut candidates = vec![];
    let Some(allowed) = input["provider_policy"]["allowed_providers"].as_array() else {
        return (candidates, traces);
    };
    let entity = &input["entity"];
    let subject = ["project_name", "name", "address"]
        .iter()
        .find_map(|k| entity[*k].as_str())
        .unwrap_or("");
    let q = format!(
        "{} {}",
        subject,
        input["data_needed"][0].as_str().unwrap_or("")
    );
    for provider in providers().as_array().unwrap() {
        let p = provider["provider"].as_str().unwrap();
        if !SEARCH.contains(&p) || !allowed.iter().any(|name| name == p) {
            continue;
        }
        let start = Instant::now();
        let mut receipt = json!({});
        let (status, msg, rows) = if provider["enabled"] != true || provider["configured"] != true {
            ("disabled", "not enabled or configured", vec![])
        } else {
            match search(p, &q, &mut receipt) {
                Ok(rows) => ("ok", "candidate links only", rows),
                Err(err) => ("error", err, vec![]),
            }
        };
        traces.push(json!({"provider":p,"query":q,"status":status,"message":msg,"receipt":receipt,
            "duration_ms":start.elapsed().as_millis(),"created_at":now(),"candidate_count":rows.len()}));
        candidates.extend(rows);
    }
    (candidates, traces)
}

#[test]
fn strips_summary_and_unsafe_schemes() {
    let mut out = vec![];
    links(
        &json!({"items":[{"url":"file:///bad"},{"html_url":"https://example.org/", "summary":"unsupported"}]}),
        &mut out,
        "github",
    );
    assert_eq!(out.len(), 1);
    assert!(out[0].get("summary").is_none());
}
