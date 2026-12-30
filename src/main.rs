mod document;
mod transport;

use rayon::prelude::*;
use serde::Deserialize;
use serde_json::{Value, json};
use std::io::{self, BufRead, Read, Write};

type Result<T> = std::result::Result<T, &'static str>;
const MAX_BYTES: usize = 32 * 1024 * 1024;
#[derive(Deserialize)]
#[serde(tag = "op", rename_all = "snake_case", deny_unknown_fields)]
enum Operation {
    Parse {
        format: String,
        data: String,
        sha256: String,
    },
    Bind {
        text: String,
        quotes: Vec<String>,
    },
    Fetch {
        url: String,
        allowed_hosts: Vec<String>,
        user_agent: String,
        limit: usize,
    },
    Health,
}

fn dispatch(op: Operation) -> Value {
    let result = std::panic::catch_unwind(|| match op {
        Operation::Parse {
            format,
            data,
            sha256,
        } => document::parse(&format, &data, &sha256),
        Operation::Bind { text, quotes } => Ok(document::bind(&text, quotes)),
        Operation::Fetch {
            url,
            allowed_hosts,
            user_agent,
            limit,
        } => transport::fetch(&url, &allowed_hosts, &user_agent, limit),
        Operation::Health => Ok(json!({"version":env!("CARGO_PKG_VERSION"),"protocol":"claw/1"})),
    })
    .unwrap_or(Err("operation_panicked"));
    match result {
        Ok(value) => json!({"ok":true,"result":value}),
        Err(message) => json!({"ok":false,"error":message}),
    }
}

fn handle(input: &[u8]) -> Value {
    if let Ok(op) = serde_json::from_slice::<Operation>(input) {
        return dispatch(op);
    }
    if let Ok(ops) = serde_json::from_slice::<Vec<Operation>>(input)
        && (1..=8).contains(&ops.len())
    {
        return Value::Array(ops.into_par_iter().map(dispatch).collect());
    }
    json!({"ok":false,"error":"invalid_request"})
}

fn main() -> io::Result<()> {
    let serve = match std::env::args().nth(1).as_deref() {
        Some("serve") => true,
        Some("once") => false,
        _ => {
            eprintln!("Usage: llm-claw-rs once|serve < requests.ndjson");
            std::process::exit(2);
        }
    };
    rayon::ThreadPoolBuilder::new()
        .num_threads(4)
        .build_global()
        .unwrap();
    let mut stdin = io::stdin().lock();
    let mut stdout = io::stdout().lock();
    let mut line = Vec::new();
    loop {
        line.clear();
        let size = stdin
            .by_ref()
            .take(64 * 1024 * 1024 + 1)
            .read_until(b'\n', &mut line)?;
        if size == 0 {
            break;
        }
        if size > 64 * 1024 * 1024 {
            return Err(io::Error::other("request_too_large"));
        }
        serde_json::to_writer(&mut stdout, &handle(&line))?;
        writeln!(stdout)?;
        stdout.flush()?;
        if !serve {
            break;
        }
    }
    Ok(())
}

#[test]
fn ordered_batch() {
    let results = handle(br#"[{"op":"health"},{"op":"bind","text":"ok","quotes":["ok"]}]"#);
    assert_eq!(results[0]["result"]["protocol"], "claw/1");
    assert_eq!(results[1]["result"], json!([[0, 2]]));
    assert_eq!(handle(br#"{"op":"other"}"#)["ok"], false);
}
