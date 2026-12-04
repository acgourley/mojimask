//! The CoreML compile cache: where CoreML's compiled copy of a model is kept, and when it is deleted. The detectors'
//! (mm-engine, `<cache>/coreml`) and the analysis models' (mm-analysis, `<cache>/analysis`) follow the same rules.
//!
//! - **One folder per compile**, keyed by the model file (name, size and a hash of its first and last MiB: builds copy
//!   the models with new dates), its pinned input sizes, the engine and the ONNX Runtime version, so a changed model
//!   never loads a stale compile.
//! - **Inside it ONNX Runtime makes one folder per model path** (a hash of the path; `model.txt` in it says which), so
//!   the same model opened by another path compiles again, at about twice the model's size. Two things keep that to
//!   one: the model is opened by its real path ([`real`]: no `..`, no links), and compiles whose path isn't absolute
//!   or no longer exists are deleted. A path that still exists (a second copy of the app) keeps its compile.
//! - **Unused for [`PRUNE_DAYS`]**: deleted, folders and the compiles inside them (each use marks both).
//!
//! 2026-12-03, a checkout's cache: 4.9 GB, 0.6 GB of it second compiles (a relative path, a deleted scratch folder);
//! the analysis models' 1.5 GB was never pruned.
use crate::rt::Ep;
use std::io::{Read, Result, Seek, SeekFrom};
use std::path::{Path, PathBuf};
use std::time::{Duration, SystemTime};

pub const PRUNE_DAYS: u64 = 14;
/// What our ONNX Runtime is (the plan and CoreML caches are keyed by it).
pub const ORT_VERSION: &str = "onnxruntime-1.31/ort-2.0.0-rc.15";

/// FNV-1a 64: our cache key's hash (any stable hash does; md5 isn't in the workspace).
pub fn fnv(data: &[u8], mut h: u64) -> u64 {
    for &b in data {
        h ^= b as u64;
        h = h.wrapping_mul(0x100000001b3);
    }
    h
}
pub const FNV0: u64 = 0xcbf29ce484222325;

/// The path to open a model by: its real one (module doc), or as given if it has none.
pub fn real(model: &Path) -> PathBuf {
    model.canonicalize().unwrap_or_else(|_| model.to_path_buf())
}

/// The folder in `base` for CoreML's compiled copy of a model, made and marked used; old ones pruned (module doc).
/// `model`: the path it will be opened by ([`real`]).
pub fn folder(base: &Path, model: &Path, ep: Ep, dims: &[(String, i64)]) -> Result<PathBuf> {
    let size = std::fs::metadata(model)?.len();
    let mut f = std::fs::File::open(model)?;
    let mut head = vec![0u8; (1 << 20).min(size as usize)];
    f.read_exact(&mut head)?;
    f.seek(SeekFrom::Start(size.saturating_sub(1 << 20)))?;
    let mut tail = vec![];
    f.read_to_end(&mut tail)?;
    let content = fnv(&tail, fnv(&head, FNV0));
    let mut dims = dims.to_vec();
    dims.sort();
    let name = model.file_name().unwrap().to_string_lossy().to_string();
    let key = format!("{name}|{size}|{content:016x}|{dims:?}|{}|{ORT_VERSION}", ep.name());
    let stem = model.file_stem().unwrap().to_string_lossy().to_string();
    let d = base.join(format!("{stem}-{:016x}", fnv(key.as_bytes(), FNV0)));
    std::fs::create_dir_all(&d)?;
    mark(&d);
    for p in folders(base) {
        if p != d && unused(&p) {
            let _ = std::fs::remove_dir_all(&p);
        }
    }
    for p in folders(&d) {
        // no model.txt (yet): maybe another session is writing it, so only its age counts
        let of = std::fs::read_to_string(p.join("model.txt")).ok().map(|s| PathBuf::from(s.trim()));
        if of.as_deref() == Some(model) {
            mark(&p);
        } else if unused(&p) || of.is_some_and(|m| !m.is_absolute() || !m.exists()) {
            let _ = std::fs::remove_dir_all(&p);
        }
    }
    Ok(d)
}

fn folders(d: &Path) -> Vec<PathBuf> {
    std::fs::read_dir(d).map(|rd| rd.flatten().map(|e| e.path()).filter(|p| p.is_dir()).collect()).unwrap_or_default()
}

/// Mark a folder used: its mtime.
fn mark(d: &Path) {
    let _ = std::fs::File::open(d).and_then(|h| h.set_modified(SystemTime::now()));
}

fn unused(d: &Path) -> bool {
    let old = SystemTime::now() - Duration::from_secs(PRUNE_DAYS * 86400);
    d.metadata().and_then(|m| m.modified()).is_ok_and(|t| t < old)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tmp(name: &str) -> PathBuf {
        let d = std::env::temp_dir().join(format!("mm-cache-{name}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&d);
        std::fs::create_dir_all(&d).unwrap();
        d.canonicalize().unwrap()
    }
    fn run(d: &Path, name: &str, model: Option<&Path>) -> PathBuf {
        let p = d.join(name);
        std::fs::create_dir_all(&p).unwrap();
        if let Some(m) = model {
            std::fs::write(p.join("model.txt"), m.to_str().unwrap()).unwrap();
        }
        p
    }
    fn age(d: &Path, days: u64) {
        let t = SystemTime::now() - Duration::from_secs(days * 86400);
        std::fs::File::open(d).unwrap().set_modified(t).unwrap();
    }

    #[test]
    fn second_compiles_go_and_live_ones_stay() {
        let t = tmp("second");
        let (m, other) = (t.join("m.onnx"), t.join("copy.onnx"));
        std::fs::write(&m, b"model").unwrap();
        std::fs::write(&other, b"model").unwrap();
        let base = t.join("cache");
        let d = folder(&base, &m, Ep::Gpu, &[]).unwrap();
        let own = run(&d, "1", Some(&m));
        age(&own, 30);
        let relative = run(&d, "2", Some(Path::new("../m.onnx")));
        let gone = run(&d, "3", Some(&t.join("gone.onnx")));
        let copy = run(&d, "4", Some(&other));
        let old_copy = run(&d, "5", Some(&other));
        age(&old_copy, 30);
        let writing = run(&d, "6", None);
        assert_eq!(folder(&base, &m, Ep::Gpu, &[]).unwrap(), d);
        assert!(own.exists() && copy.exists() && writing.exists());
        assert!(!relative.exists() && !gone.exists() && !old_copy.exists());
        assert!(!unused(&own), "a use marks its compile");
        std::fs::remove_dir_all(t).unwrap();
    }

    #[test]
    fn unused_folders_go_and_keys_follow_the_content() {
        let t = tmp("unused");
        let m = t.join("m.onnx");
        std::fs::write(&m, b"one").unwrap();
        let base = t.join("cache");
        let a = folder(&base, &m, Ep::Gpu, &[]).unwrap();
        let recent = folder(&base, &m, Ep::Ane, &[]).unwrap();
        let legacy = run(&base, "m-gpu-height378", None);
        age(&a, 30);
        age(&legacy, 30);
        age(&recent, 3);
        std::fs::write(&m, b"two").unwrap();
        let b = folder(&base, &m, Ep::Gpu, &[]).unwrap();
        assert_ne!(a, b);
        assert!(!a.exists() && !legacy.exists() && recent.exists() && b.exists());
        std::fs::remove_dir_all(t).unwrap();
    }
}
