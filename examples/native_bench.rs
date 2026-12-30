//! Measure the full local in-process path including durable pack publication.
use llm_claw_rs::runtime;
use serde_json::json;
use std::{path::Path, time::Instant};

fn main() {
    let file = Path::new("tests/fixtures/staff_report.html")
        .canonicalize()
        .unwrap();
    let url = reqwest::Url::from_file_path(file).unwrap();
    let mut samples = Vec::new();
    for i in 0..55 {
        let workspace = tempfile::tempdir().unwrap();
        let root = runtime::root(workspace.path()).unwrap();
        let input = json!({"entity":{"project_name":"Example Housing Project"},
            "data_needed":["planning status"],"provider_policy":{"allowed_providers":["crawler"]},
            "seed_sources":[{"provider":"crawler","title":"Staff report","url":url.as_str()}]});
        let start = Instant::now();
        let pack = runtime::execute(&root, input, false, None).unwrap();
        let elapsed = (start.elapsed().as_secs_f64() * 10_000_000.).round() / 10_000.;
        assert_eq!(pack["raw_sources"].as_array().unwrap().len(), 1);
        assert_eq!(pack["evidence"][0]["quote_match"], "exact");
        assert!(Path::new(pack["artifact_path"].as_str().unwrap()).is_file());
        if i >= 5 {
            samples.push(elapsed);
        }
    }
    let mut sorted = samples.clone();
    sorted.sort_by(f64::total_cmp);
    println!(
        "{}",
        json!({"samples_ms":samples,"p50_ms":((sorted[24]+sorted[25])*500.).round()/1000.,
        "p95_ms":(sorted[47]*1000.).round()/1000.})
    );
}
