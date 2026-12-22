//! Persistent, exact-prefix KV cache for the native Metal engine.
use crate::gpu::Model;
use anyhow::{ensure, Context, Result};
use memmap2::Mmap;
use std::{
    fs::{self, File},
    io::{ErrorKind, Read, Write},
    ops::Range,
    os::unix::fs::{DirBuilderExt, MetadataExt},
    path::{Path, PathBuf},
    time::{Duration, SystemTime},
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
/// A shared prefix of at most this many tokens keeps every row, not just the
/// sliding window, so a prompt can also reuse only its beginning.
const WHOLE_ROWS: usize = 3072;
const _: () = assert!(WHOLE_ROWS + crate::gpu::PREFILL + 16 <= RING_ROWS);
/// Loading a snapshot takes about as long as evaluating this many tokens.
const MIN_GAIN: usize = 32;

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Kind {
    /// A system prompt or packed document that starts many conversations.
    Shared,
    /// The latest state of one conversation.
    Chat,
}

impl Kind {
    const ALL: [Self; 2] = [Self::Shared, Self::Chat];

    fn suffix(self) -> &'static str {
        match self {
            Self::Shared => "shared",
            Self::Chat => "kv",
        }
    }

    fn retain(self) -> usize {
        match self {
            Self::Shared => 8,
            Self::Chat => 4,
        }
    }

    /// How many of the last rows of a sliding layer a snapshot holds.
    fn rows(self, tokens: usize) -> usize {
        if self == Self::Shared && tokens <= WHOLE_ROWS {
            tokens
        } else {
            tokens.min(SWA_ROWS)
        }
    }
}

/// Whether the rings still hold all rows that a shared snapshot must have.
/// `floor` is 2,048 tokens before the furthest row written so far.
pub fn can_share(tokens: usize, floor: usize) -> bool {
    tokens > WHOLE_ROWS || floor <= RING_ROWS - SWA_ROWS
}

/// The start of a prompt that came from disk.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Restored {
    pub tokens: usize,
    /// The local layers cannot go back to a length below this.
    pub floor: usize,
}

struct Entry {
    count: usize,
    kind: Kind,
    path: PathBuf,
    used: SystemTime,
}

impl Entry {
    fn holds(&self, ids: &[u32]) -> bool {
        self.count <= ids.len()
            && self.path.file_name().and_then(|name| name.to_str())
                == Some(&file_name(&ids[..self.count], self.kind))
    }

    fn tokens(&self) -> Result<Vec<u32>> {
        let mut data = vec![0; MAGIC.len() + 8 + self.count * TOKEN_BYTES];
        File::open(&self.path)?.read_exact(&mut data)?;
        Ok(data[MAGIC.len() + 8..]
            .as_chunks::<TOKEN_BYTES>()
            .0
            .iter()
            .map(|bytes| u32::from_le_bytes(*bytes))
            .collect())
    }

    /// The number of tokens of a prompt that this snapshot can stand in for.
    fn covers(&self, ids: &[u32]) -> usize {
        if self.count < ids.len() && self.holds(ids) {
            return self.count;
        }
        if self.kind == Kind::Chat || self.count > WHOLE_ROWS {
            return 0;
        }
        // The loader checks the whole file. This only selects a candidate.
        let common = self.tokens().map_or(0, |tokens| {
            tokens.iter().zip(ids).take_while(|(a, b)| a == b).count()
        });
        common.min(ids.len().saturating_sub(1))
    }
}

pub struct Store {
    root: PathBuf,
    has_draft: bool,
}

/// One-shot writes of immutable, already evaluated prompt prefixes.
#[derive(Default)]
pub struct Checkpoint<'a> {
    pending: Vec<(&'a Store, &'a [u32], Kind)>,
    pub elapsed_ms: f64,
}

impl<'a> Checkpoint<'a> {
    /// Adds a prefix. Each one must be longer than the one before it.
    pub fn add(&mut self, store: &'a Store, ids: &'a [u32], kind: Kind) {
        self.pending.push((store, ids, kind));
    }

    pub fn flush(&mut self, model: &Model, committed: usize, end: usize) {
        let ready = self
            .pending
            .iter()
            .take_while(|(_, ids, _)| ids.len() <= committed)
            .count();
        for (store, ids, kind) in self.pending.drain(..ready) {
            // The GPU may read the same prefix. Its only KV writes are in
            // [committed, end). Reject any overlap, including after a ring wrap.
            if !prefix_intact(ids.len(), committed, end) {
                eprintln!("Skipped expired KV checkpoint");
                continue;
            }
            let start = std::time::Instant::now();
            if let Err(err) = store.save(model, ids, kind) {
                eprintln!("Cache write failed: {err}");
            }
            self.elapsed_ms += start.elapsed().as_secs_f64() * 1000.;
        }
    }
}

fn prefix_intact(cut: usize, committed: usize, end: usize) -> bool {
    cut <= committed && committed <= end && end - cut <= RING_ROWS - SWA_ROWS
}

fn file_name(ids: &[u32], kind: Kind) -> String {
    let mut hash = blake3::Hasher::new();
    for id in ids {
        hash.update(&id.to_le_bytes());
    }
    format!(
        "{}-{}.{}",
        ids.len(),
        hash.finalize().to_hex(),
        kind.suffix()
    )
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

    fn entries(&self) -> Result<Vec<Entry>> {
        let mut found = Vec::new();
        for item in fs::read_dir(&self.root)? {
            let entry = item?;
            let name = entry.file_name();
            let Some((stem, suffix)) = name.to_str().and_then(|name| name.split_once('.')) else {
                continue;
            };
            let Some(kind) = Kind::ALL.into_iter().find(|kind| kind.suffix() == suffix) else {
                continue;
            };
            let Some((count, digest)) = stem.split_once('-') else {
                continue;
            };
            if digest.len() == 64
                && digest.bytes().all(|b| b.is_ascii_hexdigit())
                && entry.file_type()?.is_file()
            {
                if let Ok(count) = count.parse() {
                    found.push(Entry {
                        count,
                        kind,
                        path: entry.path(),
                        used: entry.metadata()?.modified()?,
                    });
                }
            }
        }
        Ok(found)
    }

    /// Snapshots that save work for this prompt, best first.
    fn candidates(&self, ids: &[u32], cached: usize) -> Result<Vec<(usize, Entry)>> {
        let mut found: Vec<_> = self
            .entries()?
            .into_iter()
            .map(|entry| (entry.covers(ids), entry))
            .filter(|(covered, _)| *covered >= cached + MIN_GAIN)
            .collect();
        found.sort_by_key(|(covered, _)| std::cmp::Reverse(*covered));
        Ok(found)
    }

    pub fn restore(&self, model: &mut Model, ids: &[u32], cached: usize) -> Result<Restored> {
        ensure!(
            self.has_draft == model.draft.is_some(),
            "Native KV draft configuration mismatch"
        );
        for (covered, entry) in self.candidates(ids, cached)? {
            if entry.count > model.cap {
                continue;
            }
            let tokens = entry.tokens().unwrap_or_default();
            let buffers = regions(model, entry.count, entry.kind)?;
            let lengths = buffers.iter().map(|region| region.len).collect::<Vec<_>>();
            match CheckedEntry::open(&entry.path, &tokens, &lengths) {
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
                    touch(&entry.path);
                    self.touch_beginnings(ids)?;
                    let whole = entry.kind.rows(entry.count) == entry.count;
                    return Ok(Restored {
                        tokens: covered,
                        floor: if whole { 0 } else { covered },
                    });
                }
                Err(error) => {
                    if let Err(remove) = fs::remove_file(&entry.path) {
                        if remove.kind() != ErrorKind::NotFound {
                            return Err(remove).context("Remove damaged native KV cache");
                        }
                    }
                    eprintln!("Ignoring damaged native KV state: {error:#}");
                }
            }
        }
        Ok(Restored::default())
    }

    pub fn save(&self, model: &Model, ids: &[u32], kind: Kind) -> Result<()> {
        ensure!(
            self.has_draft == model.draft.is_some(),
            "Native KV draft configuration mismatch"
        );
        ensure!(!ids.is_empty(), "Cannot save an empty token prefix");
        let buffers = regions(model, ids.len(), kind)?;
        // All commands that wrote the prefix have completed. Checkpoint::flush
        // allows only disjoint writes to later positions during this read.
        self.publish(
            ids,
            kind,
            buffers.iter().map(|region| unsafe {
                std::slice::from_raw_parts(
                    region.buffer.contents().cast::<u8>().add(region.offset),
                    region.len,
                )
            }),
        )
    }

    fn publish<'a>(
        &self,
        ids: &[u32],
        kind: Kind,
        regions: impl IntoIterator<Item = &'a [u8]>,
    ) -> Result<()> {
        let path = self.root.join(file_name(ids, kind));
        if path.exists() {
            touch(&path);
            return Ok(());
        }
        let mut temp = tempfile::NamedTempFile::new_in(&self.root)?;
        write_entry(temp.as_file_mut(), ids, regions)?;
        temp.as_file().sync_all()?;
        if let Err(err) = temp.persist_noclobber(&path) {
            if err.error.kind() != ErrorKind::AlreadyExists {
                return Err(err.error).context("Publish native KV cache");
            }
        }
        self.touch_beginnings(ids)?;
        self.prune(ids, kind)
    }

    /// A snapshot is in use while something that extends it is. The shortest
    /// one ends up as the last used, because it helps the most projects.
    fn touch_beginnings(&self, ids: &[u32]) -> Result<()> {
        let mut entries = self.entries()?;
        entries.retain(|entry| entry.kind == Kind::Shared && entry.holds(ids));
        entries.sort_by_key(|entry| std::cmp::Reverse(entry.count));
        entries.iter().for_each(|entry| touch(&entry.path));
        Ok(())
    }

    fn prune(&self, ids: &[u32], kind: Kind) -> Result<()> {
        let mut entries = self.entries()?;
        entries.retain(|entry| entry.kind == kind);
        if kind == Kind::Chat {
            // The new snapshot continues these, so it replaces them.
            let (old, rest) = entries
                .into_iter()
                .partition::<Vec<_>, _>(|entry| entry.count < ids.len() && entry.holds(ids));
            for entry in old {
                remove(&entry.path)?;
            }
            entries = rest;
        }
        entries.sort_by_key(|entry| entry.used);
        let excess = entries.len().saturating_sub(kind.retain());
        for entry in entries.into_iter().take(excess) {
            remove(&entry.path)?;
        }
        Ok(())
    }

    #[cfg(test)]
    pub fn forget(&self, ids: &[u32]) -> Result<()> {
        remove(&self.root.join(file_name(ids, Kind::Shared)))
    }

    /// The tokens of the shared prefix used last, unless that was long ago.
    pub fn last_shared(&self, max_age: Duration) -> Result<Option<Vec<u32>>> {
        self.entries()?
            .into_iter()
            .filter(|entry| entry.kind == Kind::Shared)
            .max_by_key(|entry| entry.used)
            .filter(|entry| entry.used.elapsed().is_ok_and(|age| age < max_age))
            .map(|entry| entry.tokens())
            .transpose()
    }
}

/// Marks a snapshot as used. Pruning removes the least recently used first.
fn touch(path: &Path) {
    let marked = File::open(path).and_then(|file| file.set_modified(SystemTime::now()));
    if let Err(err) = marked {
        eprintln!("Could not mark a KV snapshot as used: {err}");
    }
}

fn remove(path: &Path) -> Result<()> {
    match fs::remove_file(path) {
        Err(err) if err.kind() != ErrorKind::NotFound => Err(err).context("Prune native KV cache"),
        _ => Ok(()),
    }
}

struct Region<'a> {
    buffer: &'a metal::Buffer,
    offset: usize,
    len: usize,
}

/// The ring rows that hold the last `keep` tokens, in token order.
fn row_ranges(tokens: usize, keep: usize) -> [Range<usize>; 2] {
    let start = (tokens - keep) % RING_ROWS;
    let end = start + keep;
    [start..end.min(RING_ROWS), 0..end.saturating_sub(RING_ROWS)]
}

fn layer_regions<'a>(
    regions: &mut Vec<Region<'a>>,
    buffers: [&'a metal::Buffer; 2],
    row_bytes: usize,
    ranges: [Range<usize>; 2],
) -> Result<()> {
    for buffer in buffers {
        for rows in ranges.clone() {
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

fn regions(model: &Model, tokens: usize, kind: Kind) -> Result<Vec<Region<'_>>> {
    ensure!(
        tokens > 0 && tokens <= model.cap,
        "Invalid native KV token count"
    );
    let sliding = row_ranges(tokens, kind.rows(tokens));
    let mut regions = Vec::new();
    for (i, layer) in model.layers.iter().enumerate() {
        layer_regions(
            &mut regions,
            [&layer.key, &layer.val],
            KV_ROW_BYTES,
            if i % 4 == 3 {
                [0..tokens, 0..0]
            } else {
                sliding.clone()
            },
        )?;
    }
    if let Some(draft) = &model.draft {
        for layer in &draft.layers {
            layer_regions(
                &mut regions,
                [&layer.key, &layer.val],
                DRAFT_KV_ROW_BYTES,
                sliding.clone(),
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
        store.save(&model, &ids, Kind::Chat)?;
        let path = store.root.join(file_name(&ids, Kind::Chat));
        let reference = work.path().join("serial");
        fs::rename(&path, &reference)?;
        // No outstanding GPU commands. Clear the prefix so a missed KV
        // write in the second pass cannot inherit the reference value.
        for region in regions(&model, END, Kind::Chat)? {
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
        let mut checkpoint = Checkpoint::default();
        checkpoint.add(&store, &ids, Kind::Chat);
        model.verify_draft(&mut batch, END, 7, true, &mut checkpoint)?;
        assert!(checkpoint.pending.is_empty());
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
    fn shared_snapshots_need_every_early_row() {
        // The rings wrap at 4,096 rows, so a floor above 2,048 means that
        // the first rows are gone.
        assert!(can_share(2500, 0) && can_share(2500, 2048));
        assert!(!can_share(2500, 2049));
        assert!(can_share(WHOLE_ROWS + 1, 3000));
    }

    #[test]
    #[ignore = "requires Glimmer weights, 20 GB Metal memory and 200 MB of temporary space"]
    fn partly_reused_system_prompt_matches_fresh_evaluation() -> Result<()> {
        const SHARED: usize = 700;
        let root = Path::new(env!("CARGO_MANIFEST_DIR")).parent().unwrap();
        let mut model = Model::new(
            &root.join(crate::WEIGHTS),
            8192,
            Some(&root.join(crate::DRAFT_PATH)),
        )?;
        let (_work, mut store) = test_store()?;
        store.has_draft = true;
        let ids = |seed: usize, n: usize| (0..n).map(move |i| (i * seed % 10_007) as u32);
        let first: Vec<u32> = ids(467, 1500).collect();
        let second: Vec<u32> = ids(467, SHARED).chain(ids(733, 300)).collect();
        let eval = |model: &Model, ids: &[u32], mut at: usize| -> Result<Vec<u32>> {
            let mut out = Vec::new();
            while at < ids.len() {
                let end = ids.len().min(at + crate::gpu::PREFILL);
                out = model.eval(&ids[at..end], at, 16)?;
                at = end;
            }
            Ok(out)
        };
        let bytes = |model: &Model| -> Result<Vec<u8>> {
            let regions = regions(model, second.len(), Kind::Shared)?;
            Ok(regions
                .iter()
                .flat_map(|region| unsafe {
                    std::slice::from_raw_parts(
                        region.buffer.contents().cast::<u8>().add(region.offset),
                        region.len,
                    )
                })
                .copied()
                .collect())
        };
        let expected = eval(&model, &second, 0)?;
        let reference = bytes(&model)?;
        eval(&model, &first, 0)?;
        store.save(&model, &first, Kind::Shared)?;
        // Leave no usable rows behind.
        eval(&model, &ids(911, 1500).collect::<Vec<_>>(), 0)?;
        let restored = store.restore(&mut model, &second, 0)?;
        assert_eq!(
            restored,
            Restored {
                tokens: SHARED,
                floor: 0
            }
        );
        assert_eq!(eval(&model, &second, SHARED)?, expected);
        assert!(bytes(&model)? == reference, "KV bytes differ");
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
        assert_eq!(row_ranges(1024, 2048.min(1024)), [0..1024, 0..0]);
        assert_eq!(row_ranges(4095, 2048.min(4095)), [2047..4095, 0..0]);
        assert_eq!(row_ranges(4096, 2048.min(4096)), [2048..4096, 0..0]);
        assert_eq!(row_ranges(4097, 2048.min(4097)), [2049..4096, 0..1]);
        assert_eq!(row_ranges(6144, 2048.min(6144)), [0..2048, 0..0]);
        assert_eq!(row_ranges(8191, 2048.min(8191)), [2047..4095, 0..0]);
        assert_eq!(row_ranges(8192, 2048.min(8192)), [2048..4096, 0..0]);
        assert_eq!(row_ranges(8193, 2048.min(8193)), [2049..4096, 0..1]);
        assert_eq!(row_ranges(3000, 3000), [0..3000, 0..0]);
    }

    #[test]
    fn exact_order() {
        let name = |ids: &[u32]| file_name(ids, Kind::Chat);
        assert_ne!(name(&[1, 2, 3]), name(&[2, 1, 3]));
        assert_ne!(name(&[1, 2]), name(&[1, 2, 0]));
    }

    fn test_store() -> Result<(tempfile::TempDir, Store)> {
        let work = tempfile::tempdir()?;
        let root = work.path().to_owned();
        Ok((
            work,
            Store {
                root,
                has_draft: false,
            },
        ))
    }

    /// Snapshots a run of `n` tokens and dates it `age` seconds ago.
    fn add(store: &Store, first: u32, n: usize, kind: Kind, age: u64) -> Result<Vec<u32>> {
        let ids: Vec<u32> = (first..).take(n).collect();
        store.publish(&ids, kind, [])?;
        File::open(store.root.join(file_name(&ids, kind)))?
            .set_modified(SystemTime::now() - Duration::from_secs(age))?;
        Ok(ids)
    }

    #[test]
    fn chats_do_not_evict_system_prompts() -> Result<()> {
        let (_work, store) = test_store()?;
        let system = add(&store, 0, 300, Kind::Shared, 1000)?;
        let mut chats = Vec::new();
        for i in 0..6 {
            chats.push(add(
                &store,
                10_000 * (i + 1),
                400,
                Kind::Chat,
                900 - u64::from(i),
            )?);
        }
        let entries = store.entries()?;
        let kept = |ids: &[u32]| entries.iter().any(|entry| entry.holds(ids));
        assert!(kept(&system));
        assert_eq!(
            chats.iter().map(|ids| kept(ids)).collect::<Vec<_>>(),
            [false, false, true, true, true, true]
        );
        Ok(())
    }

    #[test]
    fn using_a_project_keeps_the_system_prompt_it_extends() -> Result<()> {
        let (_work, store) = test_store()?;
        let system = add(&store, 0, 300, Kind::Shared, 5000)?;
        for i in 1..=2 * Kind::Shared.retain() as u32 {
            let project: Vec<u32> = (0..300).chain(1000 * i..1000 * i + 200).collect();
            store.publish(&project, Kind::Shared, [])?;
        }
        let entries = store.entries()?;
        assert_eq!(entries.len(), Kind::Shared.retain());
        assert!(entries.iter().any(|entry| entry.holds(&system)));
        // The shortest one is the most useful to prepare for the next day.
        assert_eq!(store.last_shared(Duration::from_secs(60))?.unwrap(), system);
        Ok(())
    }

    #[test]
    fn a_chat_replaces_its_earlier_snapshot() -> Result<()> {
        let (_work, store) = test_store()?;
        for (n, kind) in [(300, Kind::Shared), (400, Kind::Chat), (500, Kind::Chat)] {
            add(&store, 0, n, kind, 0)?;
        }
        add(&store, 7000, 350, Kind::Chat, 0)?;
        let mut counts: Vec<_> = store.entries()?.iter().map(|entry| entry.count).collect();
        counts.sort();
        assert_eq!(counts, [300, 350, 500]);
        Ok(())
    }

    #[test]
    fn a_system_prompt_also_covers_its_beginning() -> Result<()> {
        let (_work, store) = test_store()?;
        let long = WHOLE_ROWS + 1;
        add(&store, 0, 2500, Kind::Shared, 0)?;
        add(&store, 0, 2000, Kind::Chat, 0)?;
        add(&store, 100_000, long, Kind::Shared, 0)?;
        let best = |ids: &[u32], cached| -> Result<Vec<usize>> {
            Ok(store
                .candidates(ids, cached)?
                .iter()
                .map(|(n, _)| *n)
                .collect())
        };
        // Another project: the same instructions up to its working directory.
        let mut other: Vec<u32> = (0..900).chain(50_000..51_500).collect();
        assert_eq!(best(&other, 0)?, [900]);
        assert_eq!(best(&other, 900)?, [0; 0]);
        other.truncate(900);
        assert_eq!(best(&other, 0)?, [899]);
        // Only the sliding window of a long prefix is stored.
        let long_ids: Vec<u32> = (100_000..).take(long + 9).collect();
        assert_eq!(best(&long_ids, 0)?, [long]);
        assert_eq!(best(&long_ids[..long - 1], 0)?, [0; 0]);
        Ok(())
    }
}
