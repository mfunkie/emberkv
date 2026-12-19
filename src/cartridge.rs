// A cartridge represents one ordered token prefix. Never join unrelated sequence states.
use super::{Engine, Handle};
use anyhow::{ensure, Result};
use std::{
    env,
    ffi::CString,
    fs,
    os::unix::fs::{DirBuilderExt, MetadataExt},
    path::{Path, PathBuf},
    time::Instant,
};
extern "C" {
    fn gr_store_kv(b: Handle, draft: i32, file: *const i8, ids: *const i32, n: usize) -> usize;
    fn gr_restore_kv(b: Handle, draft: i32, file: *const i8, ids: *mut i32, cap: usize) -> usize;
}
pub struct Store {
    root: PathBuf,
    parts: usize,
}
fn digest(path: &Path) -> Result<String> {
    ensure!(fs::symlink_metadata(path)?.is_file(), "Invalid cache file");
    let mut hash = blake3::Hasher::new();
    hash.update_reader(fs::File::open(path)?)?;
    Ok(hash.finalize().to_hex().to_string())
}
fn key(ids: &[i32]) -> String {
    let mut h = blake3::Hasher::new();
    for id in ids {
        h.update(&id.to_le_bytes());
    }
    format!("{}-{}", ids.len(), h.finalize().to_hex())
}
fn private(dir: &Path) -> Result<()> {
    if !dir.exists() {
        fs::DirBuilder::new().mode(0o700).create(dir)?;
    }
    let m = fs::symlink_metadata(dir)?;
    ensure!(
        m.is_dir() && m.mode() & 0o077 == 0 && m.uid() == fs::metadata(".")?.uid(),
        "KV_DIR must be a private directory owned by the project owner"
    );
    Ok(())
}
impl Store {
    pub fn open(engine: &Engine) -> Result<Option<Self>> {
        if env::var("PERSIST_KV").as_deref() != Ok("1") {
            return Ok(None);
        }
        ensure!(
            env::var("SNAPSHOT").as_deref() != Ok("1"),
            "Use one persistence mode"
        );
        ensure!(
            env::var_os("MODEL").is_none() && env::var_os("DRAFT_MODEL").is_none(),
            "Persistent KV requires the official model files"
        );
        let dir = PathBuf::from(env::var_os("KV_DIR").unwrap_or_else(|| "cache".into()));
        private(&dir)?;
        let mut config = format!(
            "v1-ca6e2e4-{}-{}-{}-{}-{}-{}",
            engine.context,
            engine.batch,
            engine.draft,
            engine.lookup_limit,
            env::var("KV").unwrap_or("f16".into()),
            env::var_os("GGML_METAL_Q4_K_PACKED_MMA").is_some()
        );
        let parts = if engine.draft > 0 { 2 } else { 1 };
        for prefix in ["", "dflash-"].iter().take(parts) {
            let meta = fs::metadata(format!(
                "weights/{prefix}Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf"
            ))?;
            config += &format!(
                "-{}-{}-{}-{}",
                meta.ino(),
                meta.len(),
                meta.mtime(),
                meta.mtime_nsec()
            );
        }
        let root = dir.join(format!(
            "glimmer-{}",
            blake3::hash(config.as_bytes()).to_hex()
        ));
        private(&root)?;
        Ok(Some(Self { root, parts }))
    }
    fn entries(&self) -> Result<Vec<(usize, PathBuf)>> {
        let mut found = vec![];
        for entry in fs::read_dir(&self.root)? {
            let e = entry?;
            if !e.file_type()?.is_dir() {
                continue;
            }
            let name = e.file_name();
            let name = name.to_string_lossy();
            if let Some((num, hash)) = name.split_once('-') {
                if hash.len() == 64 && hash.bytes().all(|x| x.is_ascii_hexdigit()) {
                    if let Ok(n) = num.parse::<usize>() {
                        found.push((n, e.path()))
                    }
                }
            }
        }
        Ok(found)
    }
    fn load(&self, engine: &mut Engine, dir: &Path, ids: &[i32]) -> Result<()> {
        let mut tokens = vec![0; ids.len()];
        for part in 0..self.parts {
            let path = dir.join(format!("{part}.kv"));
            ensure!(
                digest(&path)? == fs::read_to_string(dir.join(format!("{part}.hash")))?,
                "Invalid KV checksum"
            );
            let file = CString::new(path.as_os_str().as_encoded_bytes())?;
            let n = unsafe {
                gr_restore_kv(
                    engine.backend.as_ptr(),
                    part as i32,
                    file.as_ptr(),
                    tokens.as_mut_ptr(),
                    ids.len(),
                )
            };
            ensure!(n == ids.len() && ids == tokens, "KV state mismatch");
        }
        engine.history.extend_from_slice(ids);
        Ok(())
    }
    pub fn restore(&self, engine: &mut Engine, ids: &[i32]) -> Result<usize> {
        let mut entries = self.entries()?;
        entries.sort_by_key(|e| std::cmp::Reverse(e.0));
        for (n, dir) in entries {
            if n >= ids.len() || n <= engine.history.len() || dir != self.root.join(key(&ids[..n]))
            {
                continue;
            }
            engine.reset();
            match self.load(engine, &dir, &ids[..n]) {
                Ok(()) => return Ok(n),
                Err(err) => {
                    engine.reset();
                    eprintln!("Ignoring damaged KV state: {err}");
                    fs::remove_dir_all(dir)?;
                }
            }
        }
        Ok(0)
    }
    pub fn save(&self, engine: &Engine) -> Result<()> {
        let ids = &engine.history;
        let path = self.root.join(key(ids));
        if path.exists() {
            return Ok(());
        }
        let tmp = tempfile::Builder::new()
            .prefix(".write")
            .tempdir_in(&self.root)?;
        for part in 0..self.parts {
            let dst = tmp.path().join(format!("{part}.kv"));
            let file = CString::new(dst.as_os_str().as_encoded_bytes())?;
            let size = unsafe {
                gr_store_kv(
                    engine.backend.as_ptr(),
                    part as i32,
                    file.as_ptr(),
                    ids.as_ptr(),
                    ids.len(),
                )
            };
            ensure!(
                size > 0 && size as u64 == fs::metadata(&dst)?.len(),
                "Could not save KV part {part}"
            );
            fs::write(tmp.path().join(format!("{part}.hash")), digest(&dst)?)?;
        }
        fs::rename(tmp.path(), &path)?;
        let mut entries = self.entries()?;
        entries.sort_by_key(|e| e.1.metadata().and_then(|m| m.modified()).ok());
        let excess = entries.len().saturating_sub(4);
        for (_, old) in entries.into_iter().take(excess) {
            fs::remove_dir_all(old)?;
        }
        Ok(())
    }
}
impl Engine {
    pub fn pack(&mut self, text: &str) -> Result<()> {
        let store = Store::open(self)?.ok_or_else(|| anyhow::anyhow!("Enable PERSIST_KV=1"))?;
        // Find the boundary with the real template and tokenizer, including any BPE merges.
        let probe = |question: &str| {
            self.tokens(&crate::prompt::render(
                &serde_json::json!([{"role":"user","content":format!("{text}\n\n{question}")}]),
            )?)
        };
        let ids = probe("A")?;
        let n = crate::shared(&ids, &probe("B")?);
        ensure!(
            !text.is_empty() && n > 0 && ids.len() < self.context,
            "Empty or oversized document"
        );
        let start = Instant::now();
        let disk = store.restore(self, &ids[..=n])?;
        for part in ids[disk..n].chunks(self.batch) {
            self.eval(part, false)?;
        }
        store.save(self)?;
        println!(
            "Stored {n} tokens ({disk} restored) in {:.3} seconds",
            start.elapsed().as_secs_f64()
        );
        Ok(())
    }
}
#[test]
fn exact_order() {
    assert_ne!(key(&[1, 2, 3]), key(&[2, 1, 3]));
    assert_ne!(key(&[1, 2]), key(&[1, 2, 0]));
}
