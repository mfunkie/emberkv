//! Persistent, exact-prefix KV cache for the native Metal engine.
use crate::gpu::Model;
use anyhow::{ensure, Context, Result};
use memmap2::Mmap;
use std::{
    fs::{self, File},
    io::{ErrorKind, Write},
    ops::Range,
    os::unix::fs::{DirBuilderExt, MetadataExt},
    path::{Path, PathBuf},
};

const MAGIC: &[u8; 8] = b"EMBERKV2";
const TOKEN_BYTES: usize = 4;
const KV_ROW_BYTES: usize = 512;
const DRAFT_KV_ROW_BYTES: usize = 2048;
const SWA_ROWS: usize = 2048;
const RING_ROWS: usize = 4096;
// At most one prefill group plus one draft tile can follow a checkpoint
// before save(). Those rows fit in the unused half of every local ring.
const _: () = assert!(crate::gpu::PREFILL + 16 <= RING_ROWS - SWA_ROWS);
const DIGEST_BYTES: usize = 32;
const RETAIN: usize = 4;

pub struct Store {
    root: PathBuf,
    has_draft: bool,
}

/// A one-shot write of an immutable, already evaluated prompt prefix.
#[derive(Default)]
pub struct Checkpoint<'a> {
    pending: Option<(&'a Store, &'a [u32])>,
    pub elapsed_ms: f64,
}

impl<'a> Checkpoint<'a> {
    pub fn new(store: &'a Store, ids: &'a [u32]) -> Self {
        Self {
            pending: Some((store, ids)),
            elapsed_ms: 0.,
        }
    }

    pub fn flush(&mut self, model: &Model, committed: usize, end: usize) {
        let Some((store, ids)) = self.pending else {
            return;
        };
        if ids.len() > committed {
            return;
        }
        self.pending = None;
        // The GPU may read the same prefix. Its only KV writes are in
        // [committed, end). Reject any overlap, including after a ring wrap.
        if !prefix_intact(ids.len(), committed, end) {
            eprintln!("Skipped expired KV checkpoint");
            return;
        }
        let start = std::time::Instant::now();
        if let Err(err) = store.save(model, ids) {
            eprintln!("Cache write failed: {err}");
        }
        self.elapsed_ms = start.elapsed().as_secs_f64() * 1000.;
    }
}

fn prefix_intact(cut: usize, committed: usize, end: usize) -> bool {
    cut <= committed && committed <= end && end - cut <= RING_ROWS - SWA_ROWS
}

fn key(ids: &[u32]) -> String {
    let mut hash = blake3::Hasher::new();
    for id in ids {
        hash.update(&id.to_le_bytes());
    }
    format!("{}-{}.kv", ids.len(), hash.finalize().to_hex())
}

fn private(dir: &Path) -> Result<()> {
    if let Err(err) = fs::DirBuilder::new().mode(0o700).create(dir) {
        if err.kind() != ErrorKind::AlreadyExists {
            return Err(err).with_context(|| format!("Create {}", dir.display()));
        }
    }
    let meta = fs::symlink_metadata(dir)?;
    ensure!(
        meta.is_dir() && meta.mode() & 0o077 == 0 && meta.uid() == fs::metadata(".")?.uid(),
        "KV_DIR must be a private directory owned by the project owner"
    );
    Ok(())
}

fn model_identity(hash: &mut blake3::Hasher, path: &Path) -> Result<()> {
    let meta = fs::metadata(path)?;
    ensure!(meta.is_file(), "Expected a regular model file");
    hash.update(&meta.dev().to_le_bytes());
    hash.update(&meta.ino().to_le_bytes());
    hash.update(&meta.len().to_le_bytes());
    for value in [
        meta.mtime(),
        meta.mtime_nsec(),
        meta.ctime(),
        meta.ctime_nsec(),
    ] {
        hash.update(&value.to_le_bytes());
    }
    Ok(())
}

impl Store {
    pub fn new(path: &Path, model_path: &Path) -> Result<Self> {
        Self::with_draft(path, model_path, None)
    }

    pub fn with_draft(path: &Path, model_path: &Path, draft_path: Option<&Path>) -> Result<Self> {
        private(path)?;
        let mut hash = blake3::Hasher::new();
        hash.update(MAGIC);
        model_identity(&mut hash, model_path)?;
        hash.update(&[
            u8::from(draft_path.is_some()),
            u8::from(crate::gpu::prepare_weights()),
        ]);
        if let Some(draft_path) = draft_path {
            model_identity(&mut hash, draft_path)?;
            hash.update(blake3::hash(include_bytes!("draft.metal")).as_bytes());
            hash.update(blake3::hash(include_bytes!("draft.rs")).as_bytes());
            hash.update(blake3::hash(include_bytes!("selector.metal")).as_bytes());
        }
        // Cache values are sensitive to even small changes to the evaluation math.
        for code in [
            include_bytes!("gpu.rs").as_slice(),
            include_bytes!("quant.metal"),
            include_bytes!("project.metal"),
            include_bytes!("mv.metal"),
            include_bytes!("ops.metal"),
            include_bytes!("argmax.metal"),
            include_bytes!("attention.metal"),
        ] {
            hash.update(blake3::hash(code).as_bytes());
        }
        let root = path.join(format!("emberkv-native-{}", hash.finalize().to_hex()));
        private(&root)?;
        Ok(Self {
            root,
            has_draft: draft_path.is_some(),
        })
    }

    fn entries(&self) -> Result<Vec<(usize, fs::DirEntry)>> {
        let mut found = Vec::new();
        for item in fs::read_dir(&self.root)? {
            let entry = item?;
            let name = entry.file_name();
            let Some((count, digest)) = name
                .to_str()
                .and_then(|name| name.strip_suffix(".kv"))
                .and_then(|name| name.split_once('-'))
            else {
                continue;
            };
            if digest.len() == 64
                && digest.bytes().all(|b| b.is_ascii_hexdigit())
                && entry.file_type()?.is_file()
            {
                if let Ok(count) = count.parse::<usize>() {
                    found.push((count, entry));
                }
            }
        }
        Ok(found)
    }

    pub fn restore(&self, model: &mut Model, ids: &[u32], min: usize) -> Result<usize> {
        ensure!(
            self.has_draft == model.draft.is_some(),
            "Native KV draft configuration mismatch"
        );
        let mut entries = self.entries()?;
        entries.sort_by_key(|entry| std::cmp::Reverse(entry.0));
        for (n, entry) in entries {
            if n <= min
                || n >= ids.len()
                || n > model.cap
                || entry.file_name() != key(&ids[..n]).as_str()
            {
                continue;
            }
            let path = entry.path();
            let buffers = regions(model, n)?;
            let lengths = buffers.iter().map(|region| region.len).collect::<Vec<_>>();
            match CheckedEntry::open(&path, &ids[..n], &lengths) {
                Ok(state) => {
                    let mut remainder = state.payload();
                    // The Metal buffers are shared, the model is exclusively borrowed,
                    // and evaluation waits for completion before returning.
                    for region in buffers {
                        let (src, tail) = remainder.split_at(region.len);
                        remainder = tail;
                        unsafe {
                            std::ptr::copy_nonoverlapping(
                                src.as_ptr(),
                                region.buffer.contents().cast::<u8>().add(region.offset),
                                region.len,
                            );
                        }
                    }
                    return Ok(n);
                }
                Err(error) => {
                    if let Err(remove) = fs::remove_file(&path) {
                        if remove.kind() != ErrorKind::NotFound {
                            return Err(remove).context("Remove damaged native KV cache");
                        }
                    }
                    eprintln!("Ignoring damaged native KV state: {error:#}");
                }
            }
        }
        Ok(0)
    }

    pub fn save(&self, model: &Model, ids: &[u32]) -> Result<()> {
        ensure!(
            self.has_draft == model.draft.is_some(),
            "Native KV draft configuration mismatch"
        );
        ensure!(!ids.is_empty(), "Cannot save an empty token prefix");
        let path = self.root.join(key(ids));
        if path.exists() {
            return Ok(());
        }
        let buffers = regions(model, ids.len())?;
        let mut temp = tempfile::NamedTempFile::new_in(&self.root)?;
        // All commands that wrote the prefix have completed. Checkpoint::flush
        // allows only disjoint writes to later positions during this read.
        let regions = buffers.iter().map(|region| unsafe {
            std::slice::from_raw_parts(
                region.buffer.contents().cast::<u8>().add(region.offset),
                region.len,
            )
        });
        write_entry(temp.as_file_mut(), ids, regions)?;
        temp.as_file().sync_all()?;
        if let Err(err) = temp.persist_noclobber(&path) {
            if err.error.kind() != ErrorKind::AlreadyExists {
                return Err(err.error).context("Publish native KV cache");
            }
        }
        let mut entries = self.entries()?;
        entries.sort_by_key(|(_, entry)| entry.metadata().and_then(|meta| meta.modified()).ok());
        let excess = entries.len().saturating_sub(RETAIN);
        for (_, entry) in entries.into_iter().take(excess) {
            if let Err(err) = fs::remove_file(entry.path()) {
                if err.kind() != ErrorKind::NotFound {
                    return Err(err).context("Prune native KV cache");
                }
            }
        }
        Ok(())
    }
}

struct Region<'a> {
    buffer: &'a metal::Buffer,
    offset: usize,
    len: usize,
}

fn row_ranges(tokens: usize, sliding: bool) -> [Range<usize>; 2] {
    if !sliding {
        return [0..tokens, 0..0];
    }
    let keep = tokens.min(SWA_ROWS);
    let start = (tokens - keep) % RING_ROWS;
    let end = start + keep;
    [start..end.min(RING_ROWS), 0..end.saturating_sub(RING_ROWS)]
}

fn layer_regions<'a>(
    regions: &mut Vec<Region<'a>>,
    buffers: [&'a metal::Buffer; 2],
    row_bytes: usize,
    tokens: usize,
    sliding: bool,
) -> Result<()> {
    for buffer in buffers {
        for rows in row_ranges(tokens, sliding) {
            if rows.is_empty() {
                continue;
            }
            let offset = rows
                .start
                .checked_mul(row_bytes)
                .context("Native KV offset overflow")?;
            let end = rows
                .end
                .checked_mul(row_bytes)
                .context("Native KV size overflow")?;
            ensure!(
                buffer.length() >= end as u64
                    && buffer.storage_mode() == metal::MTLStorageMode::Shared
                    && !buffer.contents().is_null(),
                "Invalid Metal KV buffers"
            );
            regions.push(Region {
                buffer,
                offset,
                len: end - offset,
            });
        }
    }
    Ok(())
}

fn regions(model: &Model, tokens: usize) -> Result<Vec<Region<'_>>> {
    ensure!(
        tokens > 0 && tokens <= model.cap,
        "Invalid native KV token count"
    );
    let mut regions = Vec::new();
    for (i, layer) in model.layers.iter().enumerate() {
        layer_regions(
            &mut regions,
            [&layer.key, &layer.val],
            KV_ROW_BYTES,
            tokens,
            i % 4 != 3,
        )?;
    }
    if let Some(draft) = &model.draft {
        for layer in &draft.layers {
            layer_regions(
                &mut regions,
                [&layer.key, &layer.val],
                DRAFT_KV_ROW_BYTES,
                tokens,
                true,
            )?;
        }
    }
    ensure!(!regions.is_empty(), "No Metal KV buffers");
    Ok(regions)
}

fn write_entry<'a>(
    out: &mut impl Write,
    ids: &[u32],
    regions: impl IntoIterator<Item = &'a [u8]>,
) -> Result<()> {
    let mut hash = blake3::Hasher::new();
    let mut write = |bytes: &[u8]| -> Result<()> {
        out.write_all(bytes)?;
        hash.update(bytes);
        Ok(())
    };
    write(MAGIC)?;
    write(&(ids.len() as u64).to_le_bytes())?;
    let token_data: Vec<u8> = ids.iter().flat_map(|id| id.to_le_bytes()).collect();
    write(&token_data)?;
    for region in regions {
        write(region)?;
    }
    out.write_all(hash.finalize().as_bytes())?;
    Ok(())
}

struct CheckedEntry {
    map: Mmap,
    payload_start: usize,
    payload_end: usize,
}

impl CheckedEntry {
    fn open(path: &Path, ids: &[u32], lengths: &[usize]) -> Result<Self> {
        let payload_start = ids
            .len()
            .checked_mul(TOKEN_BYTES)
            .and_then(|size| size.checked_add(MAGIC.len() + 8))
            .context("Native KV token header overflow")?;
        let payload_end = lengths.iter().try_fold(payload_start, |offset, &len| {
            offset
                .checked_add(len)
                .context("Native KV payload overflow")
        })?;
        let len = payload_end
            .checked_add(DIGEST_BYTES)
            .context("Native KV file length overflow")?;
        ensure!(
            fs::symlink_metadata(path)?.is_file(),
            "Invalid native KV cache file"
        );
        let file = File::open(path)?;
        ensure!(
            file.metadata()?.len() == len as u64,
            "Invalid native KV file length"
        );
        // Entries in the private cache are immutable. Store only adds complete
        // files and unlinks old entries. Unlinking does not change an open map.
        let map = unsafe { Mmap::map(&file) }?;
        ensure!(
            map.len() == len && map.starts_with(MAGIC),
            "Invalid native KV header"
        );
        ensure!(
            map[8..16] == (ids.len() as u64).to_le_bytes(),
            "Invalid native KV count"
        );
        ensure!(
            map[16..payload_start]
                .as_chunks::<TOKEN_BYTES>()
                .0
                .iter()
                .zip(ids)
                .all(|(bytes, id)| *bytes == id.to_le_bytes()),
            "Native KV token mismatch"
        );
        ensure!(
            blake3::hash(&map[..payload_end]).as_bytes() == &map[payload_end..],
            "Invalid native KV checksum"
        );
        Ok(Self {
            map,
            payload_start,
            payload_end,
        })
    }

    fn payload(&self) -> &[u8] {
        &self.map[self.payload_start..self.payload_end]
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn concurrent_checkpoint_requires_disjoint_cache_rows() {
        for cut in [256, 2048, 4093, 4096, 8191] {
            assert!(prefix_intact(cut, cut, cut + 16));
            assert!(prefix_intact(cut, cut + 512, cut + 528));
            assert!(prefix_intact(cut, cut + 2040, cut + 2048));
            assert!(!prefix_intact(cut, cut + 2040, cut + 2049));
            assert!(!prefix_intact(cut, cut - 1, cut + 16));
            assert!(!prefix_intact(cut, cut + 1, cut));
        }
    }

    #[test]
    #[ignore = "requires Glimmer weights, 20 GB Metal memory and 360 MB of temporary space"]
    fn queued_prefill_and_concurrent_save_match_serial() -> Result<()> {
        use crate::gpu::BATCH;
        use std::io::Read;
        // Start with zeros, evaluate four distinct input buffers, then
        // verify a draft across the ring boundary during the disk write.
        const END: usize = RING_ROWS - 3;
        const START: usize = END - (3 * BATCH + 9);
        let root = Path::new(env!("CARGO_MANIFEST_DIR")).parent().unwrap();
        let model = Model::new(
            &root.join(crate::WEIGHTS),
            8192,
            Some(&root.join(crate::DRAFT_PATH)),
        )?;
        let work = tempfile::tempdir()?;
        let store = Store {
            root: work.path().to_owned(),
            has_draft: true,
        };
        let mut ids = vec![0; END];
        for (i, id) in ids[START..].iter_mut().enumerate() {
            *id = (i * 467 % 10000) as u32;
        }
        let mut token = None;
        for (i, part) in ids[START..].chunks(BATCH).enumerate() {
            let pos = START + i * BATCH;
            token = model
                .eval(part, pos, usize::from(pos + part.len() == END))?
                .first()
                .copied();
        }
        store.save(&model, &ids)?;
        let path = store.root.join(key(&ids));
        let reference = work.path().join("serial");
        fs::rename(&path, &reference)?;
        // No outstanding GPU commands. Clear the prefix so a missed KV
        // write in the second pass cannot inherit the reference value.
        for region in regions(&model, END)? {
            unsafe {
                std::ptr::write_bytes(
                    region.buffer.contents().cast::<u8>().add(region.offset),
                    0,
                    region.len,
                )
            };
        }
        let mut batch = model.eval(&ids[START..], START, 1)?;
        assert_eq!(batch, [token.unwrap()]);
        let mut checkpoint = Checkpoint::new(&store, &ids);
        model.verify_draft(&mut batch, END, 7, true, &mut checkpoint)?;
        assert!(checkpoint.pending.is_none());
        let mut a = File::open(reference)?;
        let mut b = File::open(path)?;
        let mut left = vec![0; 65536];
        let mut right = vec![0; 65536];
        assert_eq!(a.metadata()?.len(), b.metadata()?.len());
        loop {
            let n = a.read(&mut left)?;
            if n == 0 {
                break;
            }
            b.read_exact(&mut right[..n])?;
            assert!(left[..n] == right[..n], "checkpoint bytes differ");
        }
        Ok(())
    }

    #[test]
    fn roundtrip_and_damage() -> Result<()> {
        let ids = [82, 122, 421];
        let regions: [&[u8]; 2] = [b"key", b"vals"];
        let mut file = tempfile::NamedTempFile::new()?;
        write_entry(file.as_file_mut(), &ids, regions)?;
        let checked = CheckedEntry::open(file.path(), &ids, &[3, 4])?;
        assert_eq!(checked.payload(), b"keyvals");
        assert!(CheckedEntry::open(file.path(), &[82, 421, 122], &[3, 4]).is_err());
        assert!(CheckedEntry::open(file.path(), &ids, &[3, 4, 7]).is_err());
        drop(checked);

        let mut damaged = fs::read(file.path())?;
        damaged[16 + ids.len() * TOKEN_BYTES] ^= 0x80;
        fs::write(file.path(), damaged)?;
        assert!(CheckedEntry::open(file.path(), &ids, &[3, 4]).is_err());
        Ok(())
    }

    #[test]
    fn separates_target_and_draft() -> Result<()> {
        let work = tempfile::tempdir()?;
        let cache = work.path().join("cache");
        let target = work.path().join("target.gguf");
        let draft = work.path().join("draft.gguf");
        fs::write(&target, b"target")?;
        fs::write(&draft, b"draft")?;
        let target_only = Store::new(&cache, &target)?;
        let with_draft = Store::with_draft(&cache, &target, Some(&draft))?;
        assert_ne!(target_only.root, with_draft.root);
        assert!(with_draft.has_draft);
        fs::write(&draft, b"new draft data")?;
        assert_ne!(
            Store::with_draft(&cache, &target, Some(&draft))?.root,
            with_draft.root
        );
        Ok(())
    }

    #[test]
    fn sliding_ranges_wrap_in_token_order() {
        assert_eq!(row_ranges(1024, true), [0..1024, 0..0]);
        assert_eq!(row_ranges(4095, true), [2047..4095, 0..0]);
        assert_eq!(row_ranges(4096, true), [2048..4096, 0..0]);
        assert_eq!(row_ranges(4097, true), [2049..4096, 0..1]);
        assert_eq!(row_ranges(6144, true), [0..2048, 0..0]);
        assert_eq!(row_ranges(8191, true), [2047..4095, 0..0]);
        assert_eq!(row_ranges(8192, true), [2048..4096, 0..0]);
        assert_eq!(row_ranges(8193, true), [2049..4096, 0..1]);
        assert_eq!(row_ranges(8193, false), [0..8193, 0..0]);
    }

    #[test]
    fn exact_order() {
        assert_ne!(key(&[1, 2, 3]), key(&[2, 1, 3]));
        assert_ne!(key(&[1, 2]), key(&[1, 2, 0]));
    }
}
