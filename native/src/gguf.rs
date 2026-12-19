//! Read the little-endian GGUF v3 files used by Muse Glimmer.
use anyhow::{bail, ensure, Context, Result};
use memmap2::Mmap;
use std::{collections::HashMap, fs::File, path::Path};

#[derive(Debug)]
pub struct Tensor {
    pub offset: usize,
    pub dims: Vec<usize>,
    pub kind: u32,
    pub bytes: usize,
}

#[derive(Debug, PartialEq)]
pub enum Value {
    U64(u64),
    I64(i64),
    F64(f64),
    Bool(bool),
    String(String),
    Array(Vec<Value>),
}

impl Value {
    pub fn as_u64(&self) -> Option<u64> {
        match self {
            Self::U64(value) => Some(*value),
            _ => None,
        }
    }

    pub fn as_f64(&self) -> Option<f64> {
        match self {
            Self::F64(value) => Some(*value),
            _ => None,
        }
    }

    pub fn as_bool(&self) -> Option<bool> {
        match self {
            Self::Bool(value) => Some(*value),
            _ => None,
        }
    }

    pub fn as_str(&self) -> Option<&str> {
        match self {
            Self::String(value) => Some(value),
            _ => None,
        }
    }

    pub fn as_array(&self) -> Option<&[Value]> {
        match self {
            Self::Array(values) => Some(values),
            _ => None,
        }
    }
}

pub struct Gguf {
    pub data: Mmap,
    pub tensors: HashMap<String, Tensor>,
    pub meta: HashMap<String, Value>,
}

impl Gguf {
    pub fn open(path: &Path) -> Result<Self> {
        let file = File::open(path).with_context(|| format!("Open {}", path.display()))?;
        ensure!(file.metadata()?.is_file(), "Expected a regular model file");
        // The model file must remain immutable while the engine holds this mapping.
        let data = unsafe { Mmap::map(&file) }.context("Map GGUF file")?;
        let parser = Reader {
            bytes: &data,
            offset: 0,
        };
        let (meta, tensors) = parser
            .parse()
            .with_context(|| format!("Invalid GGUF file {}", path.display()))?;
        Ok(Self {
            data,
            tensors,
            meta,
        })
    }
}

type Directory = (HashMap<String, Value>, HashMap<String, Tensor>);

struct Reader<'a> {
    bytes: &'a [u8],
    offset: usize,
}

impl<'a> Reader<'a> {
    fn take(&mut self, count: usize) -> Result<&'a [u8]> {
        let end = self
            .offset
            .checked_add(count)
            .context("GGUF offset overflow")?;
        let bytes = self
            .bytes
            .get(self.offset..end)
            .context("Truncated GGUF file")?;
        self.offset = end;
        Ok(bytes)
    }

    fn fixed<const N: usize>(&mut self) -> Result<[u8; N]> {
        let mut value = [0; N];
        value.copy_from_slice(self.take(N)?);
        Ok(value)
    }

    fn u32(&mut self) -> Result<u32> {
        Ok(u32::from_le_bytes(self.fixed()?))
    }

    fn usize(&mut self) -> Result<usize> {
        Ok(u64::from_le_bytes(self.fixed()?).try_into()?)
    }

    fn string(&mut self) -> Result<String> {
        let len = self.usize()?;
        Ok(std::str::from_utf8(self.take(len)?)?.to_owned())
    }

    fn check_count(&self, count: usize, min_bytes: usize) -> Result<()> {
        ensure!(
            count <= (self.bytes.len() - self.offset) / min_bytes,
            "GGUF item count exceeds file size"
        );
        Ok(())
    }

    fn value(&mut self, kind: u32) -> Result<Value> {
        Ok(match kind {
            0 => Value::U64(self.fixed::<1>()?[0].into()),
            1 => Value::I64(i8::from_le_bytes(self.fixed()?).into()),
            2 => Value::U64(u16::from_le_bytes(self.fixed()?).into()),
            3 => Value::I64(i16::from_le_bytes(self.fixed()?).into()),
            4 => Value::U64(self.u32()?.into()),
            5 => Value::I64(i32::from_le_bytes(self.fixed()?).into()),
            6 => Value::F64(f32::from_le_bytes(self.fixed()?).into()),
            7 => Value::Bool(match self.fixed::<1>()?[0] {
                0 => false,
                1 => true,
                _ => bail!("Invalid GGUF bool"),
            }),
            8 => Value::String(self.string()?),
            9 => {
                let element = self.u32()?;
                let count = self.usize()?;
                let min_bytes = match element {
                    0 | 1 | 7 => 1,
                    2 | 3 => 2,
                    4..=6 => 4,
                    8 | 10..=12 => 8,
                    _ => bail!("Unsupported GGUF array element type {element}"),
                };
                self.check_count(count, min_bytes)?;
                // Cap the initial allocation. Grow only as valid elements are read.
                let mut values = Vec::with_capacity(count.min(4096));
                for _ in 0..count {
                    values.push(self.value(element)?);
                }
                Value::Array(values)
            }
            10 => Value::U64(u64::from_le_bytes(self.fixed()?)),
            11 => Value::I64(i64::from_le_bytes(self.fixed()?)),
            12 => Value::F64(f64::from_le_bytes(self.fixed()?)),
            _ => bail!("Unknown GGUF metadata type {kind}"),
        })
    }

    fn parse(mut self) -> Result<Directory> {
        ensure!(self.take(4)? == b"GGUF", "Invalid GGUF signature");
        ensure!(self.u32()? == 3, "Expected little-endian GGUF v3");
        let tensor_count = self.usize()?;
        let pair_count = self.usize()?;
        self.check_count(pair_count, 13)?;
        let mut meta = HashMap::new();
        for _ in 0..pair_count {
            let key = self.string()?;
            let kind = self.u32()?;
            let value = self.value(kind)?;
            ensure!(!key.is_empty(), "Empty GGUF metadata key");
            ensure!(
                meta.insert(key, value).is_none(),
                "Duplicate GGUF metadata key"
            );
        }

        let alignment: usize = match meta.get("general.alignment") {
            Some(value) => value
                .as_u64()
                .context("Invalid GGUF alignment value")?
                .try_into()?,
            None => 32,
        };
        ensure!(
            alignment >= 8 && alignment.is_power_of_two(),
            "Invalid GGUF tensor alignment"
        );

        self.check_count(tensor_count, 32)?;
        let mut tensors = HashMap::new();
        for _ in 0..tensor_count {
            let name = self.string()?;
            ensure!(!name.is_empty(), "Empty GGUF tensor name");
            let rank = self.u32()?;
            ensure!(
                (1..=4).contains(&rank),
                "Invalid GGUF tensor rank for {name}"
            );
            let mut dims = Vec::with_capacity(rank as usize);
            for _ in 0..rank {
                let dim = self.usize()?;
                ensure!(dim > 0, "Invalid GGUF tensor extent for {name}");
                dims.push(dim);
            }
            let kind = self.u32()?;
            let offset = self.usize()?;
            ensure!(offset % alignment == 0, "Unaligned GGUF tensor {name}");
            let (elements, block_bytes) = match kind {
                0 => (1, 4),      // F32
                1 | 30 => (1, 2), // F16 or BF16
                12 => (256, 144), // Q4_K
                _ => bail!("Unsupported GGUF tensor type {kind} for {name}"),
            };
            ensure!(
                dims[0] % elements == 0,
                "Partial quantization block in {name}"
            );
            let bytes = dims.iter().skip(1).try_fold(
                (dims[0] / elements)
                    .checked_mul(block_bytes)
                    .context("GGUF tensor size overflow")?,
                |size, dim| size.checked_mul(*dim).context("GGUF tensor size overflow"),
            )?;
            ensure!(
                tensors
                    .insert(
                        name,
                        Tensor {
                            offset,
                            dims,
                            kind,
                            bytes
                        }
                    )
                    .is_none(),
                "Duplicate GGUF tensor name"
            );
        }

        let start = self
            .offset
            .checked_add(alignment - 1)
            .context("GGUF tensor section offset overflow")?
            & !(alignment - 1);
        let mut ranges = Vec::with_capacity(tensors.len());
        for (name, tensor) in &mut tensors {
            tensor.offset = start
                .checked_add(tensor.offset)
                .context("GGUF tensor offset overflow")?;
            let end = tensor
                .offset
                .checked_add(tensor.bytes)
                .context("GGUF tensor size overflow")?;
            ensure!(
                end <= self.bytes.len(),
                "GGUF tensor {name} exceeds file size"
            );
            ranges.push((tensor.offset, end));
        }
        ranges.sort_unstable();
        ensure!(
            ranges.windows(2).all(|pair| pair[0].1 <= pair[1].0),
            "Overlapping GGUF tensors"
        );
        Ok((meta, tensors))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn string(file: &mut Vec<u8>, value: &str) {
        file.extend((value.len() as u64).to_le_bytes());
        file.extend(value.as_bytes());
    }

    fn fixture(width: u64, offset: u64) -> Vec<u8> {
        let mut file = b"GGUF".to_vec();
        file.extend(3u32.to_le_bytes());
        file.extend(1u64.to_le_bytes());
        file.extend(1u64.to_le_bytes());
        string(&mut file, "swa");
        file.extend(9u32.to_le_bytes());
        file.extend(7u32.to_le_bytes());
        file.extend(2u64.to_le_bytes());
        file.extend([1, 0]);
        string(&mut file, "layer.weight");
        file.extend(2u32.to_le_bytes());
        file.extend(width.to_le_bytes());
        file.extend(2u64.to_le_bytes());
        file.extend(12u32.to_le_bytes());
        file.extend(offset.to_le_bytes());
        file.resize(file.len().next_multiple_of(32) + 288, 0);
        file
    }

    fn parse(bytes: &[u8]) -> Result<Directory> {
        Reader { bytes, offset: 0 }.parse()
    }

    #[test]
    fn reads_tensors_and_arrays() {
        let bytes = fixture(256, 0);
        let (meta, tensors) = parse(&bytes).unwrap();
        assert_eq!(
            meta["swa"],
            Value::Array(vec![Value::Bool(true), Value::Bool(false)])
        );
        let tensor = &tensors["layer.weight"];
        assert_eq!(tensor.offset, bytes.len() - 288);
        assert_eq!(tensor.dims, [256, 2]);
        assert_eq!(tensor.kind, 12);
        assert_eq!(tensor.bytes, 288);
    }

    #[test]
    fn rejects_invalid_tensor_regions() {
        let bytes = fixture(256, 0);
        for truncated in [&bytes[..11], &bytes[..bytes.len() - 1]] {
            assert!(parse(truncated).is_err());
        }
        assert!(parse(&fixture(255, 0)).is_err());
        assert!(parse(&fixture(256, u64::MAX - 31)).is_err());
        assert!(parse(&fixture(256, 1)).is_err());
    }
}
