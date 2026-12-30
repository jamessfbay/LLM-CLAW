use crate::{MAX_BYTES, Result};
use base64::{Engine, engine::general_purpose::STANDARD};
use reqwest::{Url, blocking::Client, redirect::Policy};
use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use std::{
    io::Read,
    net::{IpAddr, ToSocketAddrs},
    time::Duration,
};

fn public(addr: IpAddr) -> bool {
    match addr {
        IpAddr::V4(ip) => !matches!(
            ip.octets(),
            [0 | 10 | 127, ..]
                | [100, 64..=127, ..]
                | [169, 254, ..]
                | [172, 16..=31, ..]
                | [192, 0, 0 | 2, _]
                | [192, 88, 99, _]
                | [192, 168, ..]
                | [198, 18 | 19, ..]
                | [198, 51, 100, _]
                | [203, 0, 113, _]
                | [224..=255, ..]
        ),
        IpAddr::V6(ip) => {
            matches!(ip.segments(), [0x2000..=0x3fff, ..])
                && !matches!(
                    ip.segments(),
                    [0x2001, 0..=0x1ff | 0xdb8, ..] | [0x2002, ..] | [0x3fff, ..]
                )
        }
    }
}

pub fn fetch(input: &str, allowed: &[String], agent: &str, limit: usize) -> Result<Value> {
    let (status, content_type, encoding, url, body) = download(input, allowed, agent, limit)?;
    Ok(
        json!({"status":status,"content_type":content_type,"encoding":encoding,"url":url,
       "sha256":format!("{:x}",Sha256::digest(&body)),"data":STANDARD.encode(body)}),
    )
}

pub type Response = (u16, String, String, String, Vec<u8>);
pub fn download(input: &str, allowed: &[String], agent: &str, limit: usize) -> Result<Response> {
    let url = Url::parse(input).map_err(|_| "invalid_remote_url")?;
    let host = url.host_str().ok_or("invalid_remote_url")?;
    if !matches!(url.scheme(), "http" | "https")
        || url.password().is_some()
        || !url.username().is_empty()
        || !matches!(url.port_or_known_default(), Some(80 | 443))
    {
        return Err("invalid_remote_url");
    }
    if !allowed.iter().any(|a| a.eq_ignore_ascii_case(host)) {
        return Err("host_not_allowed");
    }
    let addrs: Vec<_> = (host, url.port_or_known_default().unwrap())
        .to_socket_addrs()
        .map_err(|_| "unresolved_host")?
        .collect();
    if addrs.is_empty() || !addrs.iter().all(|a| public(a.ip())) {
        return Err("private_network_not_allowed");
    }
    // Pin the checked answers. Never follow redirects or environment proxies.
    let client = Client::builder()
        .no_proxy()
        .redirect(Policy::none())
        .resolve_to_addrs(host, &addrs)
        .timeout(Duration::from_secs(15))
        .user_agent(agent)
        .build()
        .map_err(|_| "client_failed")?;
    let response = client
        .get(url)
        .header("accept-encoding", "gzip, identity")
        .send()
        .map_err(|_| "fetch_failed")?;
    let status = response.status().as_u16();
    let header = |key: &str| {
        response
            .headers()
            .get(key)
            .and_then(|value| value.to_str().ok())
            .unwrap_or("")
            .to_owned()
    };
    let content_type = header("content-type");
    let encoding = header("content-encoding");
    let url = response.url().to_string();
    let mut body = Vec::new();
    let limit = limit.min(MAX_BYTES);
    response
        .take(limit as u64 + 1)
        .read_to_end(&mut body)
        .map_err(|_| "read_failed")?;
    if body.len() > limit {
        return Err("source_too_large");
    }
    Ok((status, content_type, encoding, url, body))
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn policy() {
        for ip in [
            "127.0.0.1",
            "10.1.2.3",
            "169.254.169.254",
            "::1",
            "::ffff:127.0.0.1",
            "fc00::1",
        ] {
            assert!(!public(ip.parse().unwrap()));
        }
        assert!(public("8.8.8.8".parse().unwrap()));
        assert_eq!(
            fetch("http://127.0.0.1", &["127.0.0.1".into()], "test", 100).unwrap_err(),
            "private_network_not_allowed"
        );
        assert_eq!(
            fetch("https://example.org", &[], "test", 100).unwrap_err(),
            "host_not_allowed"
        );
    }
}
