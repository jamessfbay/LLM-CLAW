use crate::{MAX_BYTES, Result};
use base64::{Engine, engine::general_purpose::STANDARD};
use html5ever::tokenizer::{
    BufferQueue, StartTag, Tag, Token, TokenSink, TokenSinkResult, Tokenizer, TokenizerOpts,
    states::RawKind,
};
use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use std::cell::RefCell;
use std::{
    collections::VecDeque,
    sync::{Mutex, OnceLock},
};

type Cache = VecDeque<(String, String)>;
static CACHE: OnceLock<Mutex<Cache>> = OnceLock::new();

pub fn parse(format: &str, encoded: &str, expected: &str) -> Result<Value> {
    let raw = STANDARD.decode(encoded).map_err(|_| "invalid_base64")?;
    parse_bytes(format, raw, expected)
}

pub fn parse_bytes(format: &str, raw: Vec<u8>, expected: &str) -> Result<Value> {
    if raw.len() > MAX_BYTES {
        return Err("source_too_large");
    }
    let hash = format!("{:x}", Sha256::digest(&raw));
    if hash != expected {
        return Err("content_hash_mismatch");
    }
    let key = format!("{format}:{hash}");
    let cache = CACHE.get_or_init(Default::default);
    if let Some((_, text)) = cache.lock().unwrap().iter().find(|(k, _)| k == &key) {
        return Ok(json!({"text":text,"sha256":hash,"cached":true}));
    }
    let text = match format {
        "pdf" if raw.starts_with(b"%PDF-") => {
            let pages = pdf_extract::extract_text_from_mem_by_pages(&raw)
                .map_err(|_| "pdf_parse_failed")?;
            if !pages.iter().any(|s| !s.trim().is_empty()) {
                return Err("pdf_no_text");
            }
            pages
                .iter()
                .enumerate()
                .map(|(i, t)| {
                    format!(
                        "[Page {}]\n{}",
                        i + 1,
                        t.trim_start_matches('\n').replace("\n\n", "\n")
                    )
                })
                .collect::<Vec<_>>()
                .join("\n\n")
        }
        "pdf" | "html" => {
            let input = std::str::from_utf8(&raw).map_err(|_| "invalid_utf8")?;
            if format == "pdf" && !input.trim_start().starts_with('<') {
                return Err("invalid_pdf");
            }
            readable(input)?
        }
        "json" => String::from_utf8(raw).map_err(|_| "invalid_utf8")?,
        _ => return Err("unsupported_format"),
    };
    if text.len() > MAX_BYTES {
        return Err("output_too_large");
    }
    if !text.is_empty() && text.len() <= 256_000 {
        let mut entries = cache.lock().unwrap();
        if entries.len() >= 16 {
            entries.pop_front();
        }
        entries.push_back((key, text.clone()));
    }
    Ok(json!({"text":text,"sha256":hash,"cached":false}))
}

// Consume source-order tokens: DOM tree repair can move text and break historical spans.
#[derive(Default)]
struct Reader {
    parse_error: bool,
    out: String,
    chunk: String,
    skip: usize,
    breaks: usize,
    row: Option<usize>,
    href: Option<String>,
}

impl Reader {
    fn append(&mut self, value: &str) {
        if !self.out.is_empty() {
            self.out.push_str(separator(self.breaks));
        }
        self.breaks = 0;
        self.out.push_str(value);
    }

    fn flush(&mut self) {
        if self.chunk.is_empty() {
            return;
        }
        let mut value = self.chunk.split_whitespace().collect::<Vec<_>>().join(" ");
        self.chunk.clear();
        if value.is_empty() {
            return;
        }
        if let Some(url) = &self.href {
            value.push_str(" (");
            value.push_str(url);
            value.push(')');
        }
        self.append(&value);
    }

    fn tag(&mut self, tag: &Tag, open: bool) {
        match &*tag.name {
            "script" | "style" | "svg" | "noscript" => {
                if open {
                    self.skip += 1;
                } else {
                    self.skip = self.skip.saturating_sub(1);
                }
            }
            _ if self.skip != 0 => {}
            "a" => {
                self.href = tag
                    .attrs
                    .iter()
                    .find(|a| {
                        open && &*a.name.local == "href"
                            && (a.value.starts_with("https://") || a.value.starts_with("http://"))
                    })
                    .map(|a| a.value.to_string())
            }
            "tr" => {
                self.row = open.then_some(0);
                self.breaks += 1;
            }
            "title" | "h1" | "h2" | "h3" | "p" | "li" | "button" | "label" | "option" | "div"
            | "section"
                if self.row.is_none() =>
            {
                self.breaks += 1
            }
            "td" | "th" if open => {
                if let Some(n) = &mut self.row {
                    *n += 1;
                    if *n > 1 {
                        self.append("|");
                    }
                }
            }
            _ => {}
        }
    }
}

#[derive(Default)]
struct Sink(RefCell<Reader>);
impl TokenSink for Sink {
    type Handle = ();
    fn process_token(&self, token: Token, _: u64) -> TokenSinkResult<()> {
        let mut r = self.0.borrow_mut();
        if r.out.len() > MAX_BYTES {
            return TokenSinkResult::Continue;
        }
        let after_error = std::mem::take(&mut r.parse_error);
        match token {
            Token::CharacterTokens(value) => {
                if r.skip == 0 {
                    // HTMLParser separates a literal malformed tag opener, but not &lt;.
                    if after_error && &*value == "<" {
                        r.flush();
                        r.chunk.push('<');
                        r.flush();
                    } else {
                        r.chunk.push_str(&value);
                    }
                }
            }
            Token::ParseError(_) => r.parse_error = true,
            Token::NullCharacterToken => {
                if r.skip == 0 {
                    r.chunk.push('\0');
                }
            }
            Token::TagToken(tag) => {
                r.flush();
                let open = tag.kind == StartTag;
                r.tag(&tag, open);
                if open && tag.self_closing {
                    r.tag(&tag, false);
                } else if open && matches!(&*tag.name, "script" | "style") {
                    return TokenSinkResult::RawData(RawKind::Rawtext);
                }
            }
            _ => r.flush(),
        }
        TokenSinkResult::Continue
    }
}

fn readable(input: &str) -> Result<String> {
    let tokenizer = Tokenizer::new(
        Sink::default(),
        TokenizerOpts {
            discard_bom: false,
            ..Default::default()
        },
    );
    let queue = BufferQueue::default();
    queue.push_back(input.into());
    let _ = tokenizer.feed(&queue);
    tokenizer.end();
    Ok(tokenizer.sink.0.into_inner().out)
}

fn separator(breaks: usize) -> &'static str {
    match breaks {
        0 => " ",
        1 => "\n",
        _ => "\n\n",
    }
}

pub fn bind(text: &str, quotes: Vec<String>) -> Value {
    // EvidenceArtifact offsets are Unicode scalar positions, not UTF-8 byte indices.
    Value::Array(
        quotes
            .iter()
            .map(|quote| {
                if quote.trim().is_empty() {
                    return Value::Null;
                }
                match text.find(quote) {
                    None => Value::Null,
                    Some(byte) => {
                        let start = text[..byte].chars().count();
                        json!([start, start + quote.chars().count()])
                    }
                }
            })
            .collect(),
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn layout() {
        assert_eq!(
            readable("<p>1<3 with &lt;foo</p>").unwrap(),
            "1 < 3 with <foo"
        );
        assert_eq!(
            readable("<table><tr><td></td><td>B</td></tr><tr><td></td><td>A</td></tr></table>")
                .unwrap(),
            "| B\n\n| A"
        );
        let s=readable("<title>资料</title><script>secret</script><p>A <a href='https://example.org'>B</a></p><table><tr><th>X</th><td>Y &amp; Z</td></tr></table>").unwrap();
        assert_eq!(s, "资料\n\nA B (https://example.org)\n\nX | Y & Z");
        assert_eq!(readable("<script>hidden</script>").unwrap(), "");
    }
    #[test]
    fn offsets() {
        assert_eq!(
            bind("甲文a文", vec!["文".into(), "b".into(), "".into()]),
            json!([[1, 2], null, null])
        );
    }
    #[test]
    fn cache_partition() {
        let b = b"<p>Alpha</p>";
        let hash = format!("{:x}", Sha256::digest(b));
        let data = STANDARD.encode(b);
        assert_eq!(parse("html", &data, &hash).unwrap()["text"], "Alpha");
        assert_eq!(parse("html", &data, &hash).unwrap()["cached"], true);
        assert_eq!(parse("json", &data, &hash).unwrap()["text"], "<p>Alpha</p>");
        assert_eq!(
            parse("html", &data, "bad").unwrap_err(),
            "content_hash_mismatch"
        );
    }
}
