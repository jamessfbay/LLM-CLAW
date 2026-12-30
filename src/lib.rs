pub mod acquire;
mod browser;
pub mod discovery;
pub mod document;
pub mod feedback;
pub mod learning;
pub mod pack;
pub mod rpc;
pub mod runtime;
pub mod transport;
pub mod truth;
use serde_json::Value;
use sha2::{Digest, Sha256};
use std::{
    fs,
    io::Write,
    path::{Path, PathBuf},
};

pub type Result<T> = std::result::Result<T, &'static str>;
pub const MAX_BYTES: usize = 32 * 1024 * 1024;
pub fn hash(bytes: &[u8]) -> String {
    format!("{:x}", Sha256::digest(bytes))
}
pub fn now() -> String {
    chrono::Utc::now().to_rfc3339()
}
pub fn id(prefix: &str) -> String {
    format!("{}_{}", prefix, uuid::Uuid::new_v4().simple())
}
pub fn valid_id(s: &str) -> bool {
    (1..=128).contains(&s.len())
        && s.bytes()
            .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'-' | b'_'))
}
pub fn json_file(path: &Path) -> Result<Value> {
    serde_json::from_slice(&fs::read(path).map_err(|_| "input_read_failed")?)
        .map_err(|_| "invalid_json")
}
pub fn atomic(path: &Path, bytes: &[u8]) -> Result<()> {
    let dir = path.parent().ok_or("invalid_path")?;
    fs::create_dir_all(dir).map_err(|_| "create_directory_failed")?;
    let mut tmp = tempfile::NamedTempFile::new_in(dir).map_err(|_| "temporary_file_failed")?;
    tmp.write_all(bytes)
        .and_then(|_| tmp.as_file().sync_all())
        .map_err(|_| "write_failed")?;
    tmp.persist(path).map_err(|_| "persist_failed")?;
    Ok(())
}

pub fn artifact(root: &Path, kind: &str, data: &Value) -> Result<PathBuf> {
    let request = data["request_id"]
        .as_str()
        .filter(|s| valid_id(s))
        .ok_or("invalid_request_id")?;
    let dir = root.join(kind);
    fs::create_dir_all(&dir).map_err(|_| "create_directory_failed")?;
    let path = dir.join(format!("{request}.json"));
    let bytes = serde_json::to_vec(data).map_err(|_| "invalid_artifact")?;
    let mut tmp = tempfile::NamedTempFile::new_in(dir).map_err(|_| "temporary_file_failed")?;
    tmp.write_all(&bytes)
        .and_then(|_| tmp.as_file().sync_all())
        .map_err(|_| "write_failed")?;
    if tmp.persist_noclobber(&path).is_err() && fs::read(&path).ok().as_ref() != Some(&bytes) {
        return Err("artifact_conflict");
    }
    Ok(path)
}
