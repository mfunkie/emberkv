// Optional snapshot of the initial prompt. Never persist prompts by default.
use super::{Engine, Handle};
use anyhow::{ensure, Result};
use std::{
    env,
    ffi::CString,
    fs,
    os::unix::fs::{DirBuilderExt, MetadataExt},
    path::PathBuf,
};
extern "C" {
    fn gr_save(b: Handle, file: *const i8, ids: *const i32, n: usize) -> usize;
    fn gr_load(b: Handle, file: *const i8, ids: *mut i32, cap: usize) -> usize;
}
impl Engine {
    pub fn snapshot_path(&self) -> Result<Option<PathBuf>> {
        if env::var("SNAPSHOT").as_deref() != Ok("1") {
            return Ok(None);
        }
        ensure!(
            self.draft == 0 && env::var_os("MODEL").is_none(),
            "Snapshots require the default model without DFlash"
        );
        let dir = PathBuf::from("cache");
        if !dir.exists() {
            fs::DirBuilder::new().mode(0o700).create(&dir)?;
        }
        let meta = fs::symlink_metadata(&dir)?;
        ensure!(
            meta.is_dir() && meta.mode() & 0o077 == 0 && meta.uid() == fs::metadata(".")?.uid(),
            "Use a private cache directory"
        );
        let kv = env::var("KV").unwrap_or("f16".into());
        Ok(Some(dir.join(format!(
            "ded20b3b-ca6e2e4-{kv}-{}-{}.bin",
            self.context, self.batch
        ))))
    }
    pub fn restore(&mut self) -> Result<()> {
        let Some(path) = self.snapshot_path()? else {
            return Ok(());
        };
        if !path.exists() {
            return Ok(());
        }
        ensure!(fs::symlink_metadata(&path)?.is_file(), "Invalid snapshot");
        let name = CString::new(path.as_os_str().as_encoded_bytes())?;
        let mut ids = vec![0; self.context];
        let n = unsafe {
            gr_load(
                self.backend.as_ptr(),
                name.as_ptr(),
                ids.as_mut_ptr(),
                ids.len(),
            )
        };
        if n == 0 || n > ids.len() {
            self.reset();
            anyhow::bail!("Invalid snapshot: {}", path.display());
        }
        ids.truncate(n);
        self.history = ids;
        Ok(())
    }
    pub fn save(&self, path: PathBuf) -> Result<()> {
        let tmp = path.with_extension(format!("{}.tmp", std::process::id()));
        let name = CString::new(tmp.as_os_str().as_encoded_bytes())?;
        let bytes = unsafe {
            gr_save(
                self.backend.as_ptr(),
                name.as_ptr(),
                self.history.as_ptr(),
                self.history.len(),
            )
        };
        ensure!(bytes > 0, "Failed to save snapshot");
        fs::rename(tmp, path)?;
        Ok(())
    }
}
