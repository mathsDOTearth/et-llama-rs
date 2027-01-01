//! Reader for the GGUF model container, versions 2 and 3.
//!
//! A GGUF file consists of a header, a sequence of typed metadata key-value
//! pairs, a table of tensor descriptors and, at the next multiple of the file's
//! alignment, the tensor data. [`GgufFile::read`] parses everything before the
//! tensor data and records where the data begins; the data itself is not read,
//! so that a model of many gigabytes is inspected at negligible cost.
//!
//! All integers are little-endian. Version 3 permits big-endian files; these
//! are recognised and rejected, since the host and the ET-SoC-1 are both
//! little-endian.
//!
//! A large model may be divided over several files, of which the first holds
//! the metadata of the model and each has a tensor table of its own.
//! [`GgufFile::open`] reads every part and presents them as one file.

use std::collections::{BTreeMap, HashSet};
use std::fmt;
use std::fs::File;
use std::io::{self, BufReader, Read};
use std::path::{Path, PathBuf};

/// The four bytes with which every GGUF file begins.
pub const GGUF_MAGIC: [u8; 4] = *b"GGUF";

/// Alignment of the tensor data when `general.alignment` is absent.
pub const DEFAULT_ALIGNMENT: u64 = 32;

/// Greatest number of tensor dimensions (`GGML_MAX_DIMS`).
pub const MAX_TENSOR_DIMENSIONS: u32 = 4;

/// Greatest nesting depth accepted for metadata arrays of arrays.
const MAX_ARRAY_DEPTH: u32 = 8;

/// Upper bound on any capacity reserved in advance from a count read from the
/// file, so that a corrupt count cannot force a large allocation before the
/// data it describes has been read.
const MAX_RESERVED_ELEMENTS: u64 = 1 << 16;

/// Metadata key of the number of files over which a model is divided.
const PART_COUNT_KEY: &str = "split.count";

/// Metadata key of the index, from 0, of a part of a divided model.
const PART_INDEX_KEY: &str = "split.no";

/// Metadata key of the number of tensors in all parts of a divided model.
const PART_TENSOR_COUNT_KEY: &str = "split.tensors.count";

/// Failure to parse a GGUF file.
#[derive(Debug)]
pub enum GgufError {
    /// The underlying read failed, or the file ended prematurely.
    Io(io::Error),
    /// The file does not begin with [`GGUF_MAGIC`].
    BadMagic([u8; 4]),
    /// The file is big-endian.
    BigEndian,
    /// The format version is neither 2 nor 3.
    UnsupportedVersion(u32),
    /// The file is internally inconsistent.
    Malformed(String),
}

impl fmt::Display for GgufError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Io(error) if error.kind() == io::ErrorKind::UnexpectedEof => {
                write!(formatter, "the file ends before its header is complete")
            }
            Self::Io(error) => write!(formatter, "{error}"),
            Self::BadMagic(bytes) => write!(
                formatter,
                "not a GGUF file (it begins with {bytes:02x?}, not \"GGUF\")"
            ),
            Self::BigEndian => write!(formatter, "big-endian GGUF files are not supported"),
            Self::UnsupportedVersion(version) => write!(
                formatter,
                "GGUF version {version} is not supported (versions 2 and 3 are)"
            ),
            Self::Malformed(reason) => write!(formatter, "malformed GGUF file: {reason}"),
        }
    }
}

impl std::error::Error for GgufError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Io(error) => Some(error),
            _ => None,
        }
    }
}

impl From<io::Error> for GgufError {
    fn from(error: io::Error) -> Self {
        Self::Io(error)
    }
}

fn malformed(reason: impl Into<String>) -> GgufError {
    GgufError::Malformed(reason.into())
}

/// Type code of a metadata value, as stored in the file.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ValueType {
    U8,
    I8,
    U16,
    I16,
    U32,
    I32,
    F32,
    Bool,
    String,
    Array,
    U64,
    I64,
    F64,
}

impl ValueType {
    fn from_code(code: u32) -> Result<Self, GgufError> {
        Ok(match code {
            0 => Self::U8,
            1 => Self::I8,
            2 => Self::U16,
            3 => Self::I16,
            4 => Self::U32,
            5 => Self::I32,
            6 => Self::F32,
            7 => Self::Bool,
            8 => Self::String,
            9 => Self::Array,
            10 => Self::U64,
            11 => Self::I64,
            12 => Self::F64,
            _ => return Err(malformed(format!("unknown metadata value type {code}"))),
        })
    }

    /// Name of the type as written in the GGUF specification.
    pub fn name(self) -> &'static str {
        match self {
            Self::U8 => "uint8",
            Self::I8 => "int8",
            Self::U16 => "uint16",
            Self::I16 => "int16",
            Self::U32 => "uint32",
            Self::I32 => "int32",
            Self::F32 => "float32",
            Self::Bool => "bool",
            Self::String => "string",
            Self::Array => "array",
            Self::U64 => "uint64",
            Self::I64 => "int64",
            Self::F64 => "float64",
        }
    }

    /// Least number of bytes a value of this type occupies in the file.
    fn minimum_encoded_size(self) -> u64 {
        match self {
            Self::U8 | Self::I8 | Self::Bool => 1,
            Self::U16 | Self::I16 => 2,
            Self::U32 | Self::I32 | Self::F32 => 4,
            Self::U64 | Self::I64 | Self::F64 | Self::String => 8,
            Self::Array => 12,
        }
    }
}

/// A metadata value.
#[derive(Clone, Debug, PartialEq)]
pub enum MetadataValue {
    U8(u8),
    I8(i8),
    U16(u16),
    I16(i16),
    U32(u32),
    I32(i32),
    U64(u64),
    I64(i64),
    F32(f32),
    F64(f64),
    Bool(bool),
    String(String),
    /// A homogeneous array whose elements are of type `element_type`.
    Array {
        element_type: ValueType,
        values: Vec<MetadataValue>,
    },
}

impl MetadataValue {
    /// The value as an unsigned integer, if it is an integer of any width
    /// that is not negative.
    pub fn as_u64(&self) -> Option<u64> {
        match *self {
            Self::U8(value) => Some(value.into()),
            Self::U16(value) => Some(value.into()),
            Self::U32(value) => Some(value.into()),
            Self::U64(value) => Some(value),
            Self::I8(value) => u64::try_from(value).ok(),
            Self::I16(value) => u64::try_from(value).ok(),
            Self::I32(value) => u64::try_from(value).ok(),
            Self::I64(value) => u64::try_from(value).ok(),
            _ => None,
        }
    }

    /// The value as a single-precision number, if it is a floating-point value.
    pub fn as_f32(&self) -> Option<f32> {
        match *self {
            Self::F32(value) => Some(value),
            Self::F64(value) => Some(value as f32),
            _ => None,
        }
    }

    /// The value as a boolean, if it is a boolean.
    pub fn as_bool(&self) -> Option<bool> {
        match *self {
            Self::Bool(value) => Some(value),
            _ => None,
        }
    }

    /// The value as a string slice, if it is a string.
    pub fn as_str(&self) -> Option<&str> {
        match self {
            Self::String(value) => Some(value),
            _ => None,
        }
    }

    /// The elements of the value, if it is an array.
    pub fn as_array(&self) -> Option<&[MetadataValue]> {
        match self {
            Self::Array { values, .. } => Some(values),
            _ => None,
        }
    }

    /// Type of the value.
    pub fn value_type(&self) -> ValueType {
        match self {
            Self::U8(_) => ValueType::U8,
            Self::I8(_) => ValueType::I8,
            Self::U16(_) => ValueType::U16,
            Self::I16(_) => ValueType::I16,
            Self::U32(_) => ValueType::U32,
            Self::I32(_) => ValueType::I32,
            Self::U64(_) => ValueType::U64,
            Self::I64(_) => ValueType::I64,
            Self::F32(_) => ValueType::F32,
            Self::F64(_) => ValueType::F64,
            Self::Bool(_) => ValueType::Bool,
            Self::String(_) => ValueType::String,
            Self::Array { .. } => ValueType::Array,
        }
    }
}

/// A metadata key whose value is not of the type its meaning requires.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct MetadataTypeError {
    pub key: String,
    /// Description of the values the key admits.
    pub expected: &'static str,
    /// Type of the value stored.
    pub found: ValueType,
}

impl fmt::Display for MetadataTypeError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            formatter,
            "metadata key {} (stored as {}) does not hold {}",
            self.key,
            self.found.name(),
            self.expected
        )
    }
}

impl std::error::Error for MetadataTypeError {}

/// Number of leading elements shown when an array is displayed.
const DISPLAYED_ARRAY_ELEMENTS: usize = 4;

/// Number of characters after which a displayed string is truncated.
const DISPLAYED_STRING_CHARACTERS: usize = 60;

impl fmt::Display for MetadataValue {
    /// Formats the value for a human reader: long strings are truncated and
    /// arrays are summarised by their length, element type and first elements.
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::U8(value) => write!(formatter, "{value}"),
            Self::I8(value) => write!(formatter, "{value}"),
            Self::U16(value) => write!(formatter, "{value}"),
            Self::I16(value) => write!(formatter, "{value}"),
            Self::U32(value) => write!(formatter, "{value}"),
            Self::I32(value) => write!(formatter, "{value}"),
            Self::U64(value) => write!(formatter, "{value}"),
            Self::I64(value) => write!(formatter, "{value}"),
            Self::F32(value) => write!(formatter, "{value}"),
            Self::F64(value) => write!(formatter, "{value}"),
            Self::Bool(value) => write!(formatter, "{value}"),
            Self::String(value) => {
                let mut characters = value.chars();
                let shown: String = characters
                    .by_ref()
                    .take(DISPLAYED_STRING_CHARACTERS)
                    .collect();
                let suffix = if characters.next().is_some() {
                    "[...]"
                } else {
                    ""
                };
                write!(formatter, "{:?}{suffix}", shown)
            }
            Self::Array {
                element_type,
                values,
            } => {
                write!(formatter, "[{} x {}", values.len(), element_type.name())?;
                if !values.is_empty() {
                    write!(formatter, ":")?;
                    for value in values.iter().take(DISPLAYED_ARRAY_ELEMENTS) {
                        write!(formatter, " {value}")?;
                    }
                    if values.len() > DISPLAYED_ARRAY_ELEMENTS {
                        write!(formatter, " [...]")?;
                    }
                }
                write!(formatter, "]")
            }
        }
    }
}

/// A GGML tensor element type, identified by its `ggml_type` code.
///
/// Quantised types store blocks of elements; [`GgmlType::block_layout`] gives
/// the number of elements in a block and the bytes it occupies. Codes that
/// this crate does not recognise are retained, so that a file containing them
/// may still be inspected.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct GgmlType(pub u32);

/// Name, elements per block and bytes per block of each recognised type.
const GGML_TYPES: &[(u32, &str, u64, u64)] = &[
    (0, "F32", 1, 4),
    (1, "F16", 1, 2),
    (2, "Q4_0", 32, 18),
    (3, "Q4_1", 32, 20),
    (6, "Q5_0", 32, 22),
    (7, "Q5_1", 32, 24),
    (8, "Q8_0", 32, 34),
    (9, "Q8_1", 32, 36),
    (10, "Q2_K", 256, 84),
    (11, "Q3_K", 256, 110),
    (12, "Q4_K", 256, 144),
    (13, "Q5_K", 256, 176),
    (14, "Q6_K", 256, 210),
    (15, "Q8_K", 256, 292),
    (16, "IQ2_XXS", 256, 66),
    (17, "IQ2_XS", 256, 74),
    (18, "IQ3_XXS", 256, 98),
    (19, "IQ1_S", 256, 50),
    (20, "IQ4_NL", 32, 18),
    (21, "IQ3_S", 256, 110),
    (22, "IQ2_S", 256, 82),
    (23, "IQ4_XS", 256, 136),
    (24, "I8", 1, 1),
    (25, "I16", 1, 2),
    (26, "I32", 1, 4),
    (27, "I64", 1, 8),
    (28, "F64", 1, 8),
    (29, "IQ1_M", 256, 56),
    (30, "BF16", 1, 2),
    (34, "TQ1_0", 256, 54),
    (35, "TQ2_0", 256, 66),
    (39, "MXFP4", 32, 17),
];

impl GgmlType {
    pub const F32: Self = Self(0);
    pub const F16: Self = Self(1);
    pub const Q4_0: Self = Self(2);
    pub const Q8_0: Self = Self(8);
    pub const Q4_K: Self = Self(12);
    pub const Q6_K: Self = Self(14);
    pub const BF16: Self = Self(30);
    pub const IQ4_NL: Self = Self(20);

    fn entry(self) -> Option<&'static (u32, &'static str, u64, u64)> {
        GGML_TYPES.iter().find(|entry| entry.0 == self.0)
    }

    /// Conventional name of the type, if it is recognised.
    pub fn name(self) -> Option<&'static str> {
        self.entry().map(|entry| entry.1)
    }

    /// Elements per block and bytes per block, if the type is recognised.
    pub fn block_layout(self) -> Option<(u64, u64)> {
        self.entry().map(|entry| (entry.2, entry.3))
    }
}

impl fmt::Display for GgmlType {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self.name() {
            Some(name) => formatter.pad(name),
            None => formatter.pad(&format!("type {}", self.0)),
        }
    }
}

/// Descriptor of one tensor: its name, shape, element type and the offset of
/// its data from the start of the tensor data section.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TensorInfo {
    pub name: String,
    /// Extent of each dimension, innermost (contiguous) first, as in GGML.
    pub dimensions: Vec<u64>,
    pub tensor_type: GgmlType,
    /// Index of the part ([`GgufFile::parts`]) that holds the tensor.
    pub part: usize,
    /// Offset in bytes from the start of the tensor data section of the part.
    pub offset: u64,
}

impl TensorInfo {
    /// Whether the extents are those of `shape`, innermost first. Dimensions
    /// beyond the last one given have extent 1, as in GGML: `llama-quantize`
    /// writes four for every tensor, and the conversion scripts only those
    /// needed.
    pub fn has_shape(&self, shape: &[u64]) -> bool {
        let extent = |extents: &[u64], index: usize| extents.get(index).copied().unwrap_or(1);
        (0..self.dimensions.len().max(shape.len()))
            .all(|index| extent(&self.dimensions, index) == extent(shape, index))
    }

    /// Number of elements, or `None` on overflow.
    pub fn element_count(&self) -> Option<u64> {
        self.dimensions
            .iter()
            .try_fold(1_u64, |product, &extent| product.checked_mul(extent))
    }

    /// Size of the tensor data in bytes, or `None` if the type is not
    /// recognised, the innermost dimension is not a whole number of blocks,
    /// or the size overflows.
    pub fn byte_size(&self) -> Option<u64> {
        let (block_elements, block_bytes) = self.tensor_type.block_layout()?;
        let innermost = *self.dimensions.first()?;
        if !innermost.is_multiple_of(block_elements) {
            return None;
        }
        (self.element_count()? / block_elements).checked_mul(block_bytes)
    }
}

/// The parsed header, metadata and tensor table of a GGUF file.
#[derive(Clone, Debug)]
pub struct GgufFile {
    pub version: u32,
    /// Metadata, ordered by key.
    pub metadata: BTreeMap<String, MetadataValue>,
    /// Tensor descriptors, in file order.
    pub tensors: Vec<TensorInfo>,
    /// The files that hold the tensor data, in order; one unless the model is
    /// divided.
    pub parts: Vec<GgufPart>,
}

/// Extent of one file of a model.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct GgufPart {
    /// Alignment of the tensor data, from `general.alignment` or
    /// [`DEFAULT_ALIGNMENT`].
    pub alignment: u64,
    /// Offset in bytes of the tensor data section from the start of the file.
    pub data_offset: u64,
    /// Length of the file in bytes.
    pub file_length: u64,
}

/// Suffix of the metadata key that states how many of the layers predict
/// further tokens and are not part of the forward pass.
pub(crate) const PREDICTION_LAYER_COUNT_SUFFIX: &str = "nextn_predict_layers";

impl GgufFile {
    /// Opens and parses the file at `path`. If it is the first part of a
    /// divided model, the other parts are read as well and their tensors
    /// appended; the metadata are those of the first part.
    pub fn open(path: impl AsRef<Path>) -> Result<Self, GgufError> {
        let path = path.as_ref();
        let mut model = Self::open_part(path)?;
        for (index, part_path) in model.part_paths(path)?.iter().enumerate().skip(1) {
            let part = Self::open_part(part_path).map_err(|error| match error {
                GgufError::Io(error) => GgufError::Io(io::Error::new(
                    error.kind(),
                    format!("{}: {error}", part_path.display()),
                )),
                other => malformed(format!("{}: {other}", part_path.display())),
            })?;
            model.append_part(index, part)?;
        }
        model.validate_tensor_count()?;
        Ok(model)
    }

    /// Parses one file, whether or not it is a part of a divided model.
    fn open_part(path: &Path) -> Result<Self, GgufError> {
        let file = File::open(path)?;
        let file_length = file.metadata()?.len();
        Self::read(BufReader::new(file), file_length)
    }

    /// The integer stored under `key`, 0 if the key is absent.
    fn part_integer(&self, key: &str) -> Result<u64, GgufError> {
        self.optional_u64(key)
            .map(Option::unwrap_or_default)
            .map_err(|error| malformed(error.to_string()))
    }

    /// Paths of every part of the model whose first part is at `path`, in
    /// order, that part included.
    ///
    /// The parts lie in one directory and bear the names that llama.cpp gives
    /// them, `NAME-00001-of-00003.gguf` and so on.
    pub fn part_paths(&self, path: &Path) -> Result<Vec<PathBuf>, GgufError> {
        let part_count = self.part_integer(PART_COUNT_KEY)?;
        if part_count <= 1 {
            return Ok(vec![path.to_owned()]);
        }
        let index = self.part_integer(PART_INDEX_KEY)?;
        if index != 0 {
            return Err(malformed(format!(
                "the file is part {} of {part_count}; the first part is to be opened",
                index + 1
            )));
        }
        let name = path
            .file_name()
            .and_then(|name| name.to_str())
            .unwrap_or_default();
        let stem = name
            .strip_suffix(&format!("-00001-of-{part_count:05}.gguf"))
            .ok_or_else(|| {
                malformed(format!(
                    "the file is the first of {part_count} parts, but its name does not end in \
                     -00001-of-{part_count:05}.gguf"
                ))
            })?;
        Ok((1..=part_count)
            .map(|number| {
                path.with_file_name(format!("{stem}-{number:05}-of-{part_count:05}.gguf"))
            })
            .collect())
    }

    /// Appends the tensors of `part`, the part of index `index`.
    fn append_part(&mut self, index: usize, part: Self) -> Result<(), GgufError> {
        let expected = (index as u64, self.part_integer(PART_COUNT_KEY)?);
        let found = (
            part.part_integer(PART_INDEX_KEY)?,
            part.part_integer(PART_COUNT_KEY)?,
        );
        if found != expected {
            return Err(malformed(format!(
                "the file named as part {} of {} describes itself as part {} of {}",
                expected.0 + 1,
                expected.1,
                found.0 + 1,
                found.1
            )));
        }
        let part_index = self.parts.len();
        self.parts.extend(part.parts);
        self.tensors
            .extend(part.tensors.into_iter().map(|tensor| TensorInfo {
                part: part_index,
                ..tensor
            }));
        Ok(())
    }

    /// Appends the prediction layers of `source`, a file that describes the
    /// same model with those layers added, as llama.cpp writes them for use
    /// beside a model without them. The result equals the header of a single
    /// file that holds the whole.
    ///
    /// The hyperparameters of the model must equal those that `source` states;
    /// an array of one value per layer may only be longer there. Other tensors
    /// of `source`, such as its copy of the token embedding, are left out.
    pub(crate) fn append_prediction_layers(&mut self, source: Self) -> Result<(), GgufError> {
        let architecture = self.architecture().unwrap_or_default().to_owned();
        if source.architecture() != Some(architecture.as_str()) {
            return Err(malformed(format!(
                "the prediction layers are those of architecture {:?}, the model is of {:?}",
                source.architecture().unwrap_or_default(),
                architecture
            )));
        }
        let count_key = format!("{architecture}.{PREDICTION_LAYER_COUNT_SUFFIX}");
        let block_key = format!("{architecture}.block_count");
        if self.part_integer(&count_key)? != 0 {
            return Err(malformed("the model already holds prediction layers"));
        }
        let added = source.part_integer(&count_key)?;
        let present = self.part_integer(&block_key)?;
        let total = source.part_integer(&block_key)?;
        if added == 0 || present.checked_add(added) != Some(total) {
            return Err(malformed(format!(
                "{total} layers, {added} of them prediction layers, do not extend a model of \
                 {present} layers"
            )));
        }
        let prefix = format!("{architecture}.");
        for (key, value) in self.metadata.range(prefix.clone()..) {
            if !key.starts_with(&prefix) {
                break;
            }
            let Some(stated) = source.metadata(key).filter(|_| *key != block_key) else {
                continue;
            };
            let agrees = match (value.as_array(), stated.as_array()) {
                (Some(own), Some(stated)) if own.len() as u64 == present => stated.starts_with(own),
                _ => value == stated,
            };
            if !agrees {
                return Err(malformed(format!(
                    "the file of the prediction layers states another value of {key}"
                )));
            }
        }
        let part_offset = self.parts.len();
        self.parts.extend(source.parts);
        self.metadata.extend(
            source
                .metadata
                .into_iter()
                .filter(|(key, _)| key.starts_with(&prefix)),
        );
        let layer_prefixes: Vec<String> = (present..total)
            .map(|layer| format!("blk.{layer}."))
            .collect();
        self.tensors.extend(
            source
                .tensors
                .into_iter()
                .filter(|tensor| {
                    layer_prefixes
                        .iter()
                        .any(|prefix| tensor.name.starts_with(prefix))
                })
                .map(|tensor| TensorInfo {
                    part: part_offset + tensor.part,
                    ..tensor
                }),
        );
        Ok(())
    }

    /// Checks that the parts together hold the number of tensors that the
    /// first one states, no two of the same name.
    fn validate_tensor_count(&self) -> Result<(), GgufError> {
        let expected = self.part_integer(PART_TENSOR_COUNT_KEY)?;
        let names: HashSet<&str> = self
            .tensors
            .iter()
            .map(|tensor| tensor.name.as_str())
            .collect();
        if self.parts.len() > 1 && names.len() as u64 != expected {
            return Err(malformed(format!(
                "the parts hold {} distinct tensors; {expected} are expected",
                names.len()
            )));
        }
        Ok(())
    }

    /// Parses a GGUF file from `source`, positioned at its first byte, whose
    /// total length is `file_length` bytes.
    ///
    /// The tensor table is validated: every offset must be a multiple of the
    /// alignment, and every tensor of recognised type must lie within the file
    /// without overlapping its successor.
    pub fn read(source: impl Read, file_length: u64) -> Result<Self, GgufError> {
        let mut reader = ByteReader {
            source,
            position: 0,
            length: file_length,
        };

        let mut magic = [0_u8; 4];
        reader.read_exact(&mut magic)?;
        if magic != GGUF_MAGIC {
            return Err(GgufError::BadMagic(magic));
        }
        let version = reader.u32()?;
        if version != 2 && version != 3 {
            // A big-endian file stores its version byte-reversed.
            if (2..=3).contains(&version.swap_bytes()) {
                return Err(GgufError::BigEndian);
            }
            return Err(GgufError::UnsupportedVersion(version));
        }
        let tensor_count = reader.u64()?;
        let metadata_count = reader.u64()?;

        let mut metadata = BTreeMap::new();
        for _ in 0..metadata_count {
            let key = reader.string()?;
            let value_type = ValueType::from_code(reader.u32()?)?;
            let value = reader.value(value_type, 0)?;
            if metadata.insert(key.clone(), value).is_some() {
                return Err(malformed(format!("duplicate metadata key {key:?}")));
            }
        }

        let mut tensors = Vec::with_capacity(tensor_count.min(MAX_RESERVED_ELEMENTS) as usize);
        for _ in 0..tensor_count {
            let name = reader.string()?;
            let dimension_count = reader.u32()?;
            if dimension_count == 0 || dimension_count > MAX_TENSOR_DIMENSIONS {
                return Err(malformed(format!(
                    "tensor {name:?} has {dimension_count} dimensions"
                )));
            }
            let dimensions = (0..dimension_count)
                .map(|_| reader.u64())
                .collect::<Result<Vec<_>, _>>()?;
            let tensor_type = GgmlType(reader.u32()?);
            let offset = reader.u64()?;
            tensors.push(TensorInfo {
                name,
                dimensions,
                tensor_type,
                part: 0,
                offset,
            });
        }

        let alignment = match metadata.get("general.alignment") {
            None => DEFAULT_ALIGNMENT,
            Some(MetadataValue::U32(value)) if *value != 0 && value.is_multiple_of(8) => {
                u64::from(*value)
            }
            Some(value) => {
                return Err(malformed(format!(
                    "general.alignment is {value}; a non-zero uint32 multiple of 8 is required"
                )));
            }
        };
        let data_offset = reader
            .position
            .checked_next_multiple_of(alignment)
            .filter(|&offset| offset <= file_length)
            .ok_or_else(|| {
                malformed("the tensor data section begins beyond the end of the file")
            })?;

        let file = Self {
            version,
            metadata,
            tensors,
            parts: vec![GgufPart {
                alignment,
                data_offset,
                file_length,
            }],
        };
        file.validate_tensor_extents()?;
        Ok(file)
    }

    /// The value of `key` as `convert` gives it, or `None` if the key is
    /// absent. A value that `convert` refuses is an error, so that it is not
    /// mistaken for an absent one and replaced by a default.
    fn optional<'a, T>(
        &'a self,
        key: &str,
        expected: &'static str,
        convert: impl FnOnce(&'a MetadataValue) -> Option<T>,
    ) -> Result<Option<T>, MetadataTypeError> {
        self.metadata(key)
            .map(|value| {
                convert(value).ok_or_else(|| MetadataTypeError {
                    key: key.to_owned(),
                    expected,
                    found: value.value_type(),
                })
            })
            .transpose()
    }

    /// The non-negative integer, of any width, stored under `key`.
    pub fn optional_u64(&self, key: &str) -> Result<Option<u64>, MetadataTypeError> {
        self.optional(key, "a non-negative integer", MetadataValue::as_u64)
    }

    /// The floating-point number stored under `key`.
    pub fn optional_f32(&self, key: &str) -> Result<Option<f32>, MetadataTypeError> {
        self.optional(key, "a floating-point number", MetadataValue::as_f32)
    }

    /// The boolean stored under `key`.
    pub fn optional_bool(&self, key: &str) -> Result<Option<bool>, MetadataTypeError> {
        self.optional(key, "a boolean", MetadataValue::as_bool)
    }

    /// The array of booleans stored under `key`.
    pub fn optional_bool_array(&self, key: &str) -> Result<Option<Vec<bool>>, MetadataTypeError> {
        self.optional(key, "an array of booleans", |value| {
            value
                .as_array()?
                .iter()
                .map(MetadataValue::as_bool)
                .collect()
        })
    }

    /// The array of non-negative integers, of any width, stored under `key`.
    pub fn optional_u64_array(&self, key: &str) -> Result<Option<Vec<u64>>, MetadataTypeError> {
        self.optional(key, "an array of non-negative integers", |value| {
            value
                .as_array()?
                .iter()
                .map(MetadataValue::as_u64)
                .collect()
        })
    }

    /// The string stored under `key`.
    pub fn optional_str(&self, key: &str) -> Result<Option<&str>, MetadataTypeError> {
        self.optional(key, "a string", MetadataValue::as_str)
    }

    fn validate_tensor_extents(&self) -> Result<(), GgufError> {
        let mut extents = Vec::with_capacity(self.tensors.len());
        for tensor in &self.tensors {
            let part = &self.parts[tensor.part];
            let data_length = part.file_length - part.data_offset;
            if !tensor.offset.is_multiple_of(part.alignment) {
                return Err(malformed(format!(
                    "tensor {:?} begins at offset {}, which is not a multiple of the alignment {}",
                    tensor.name, tensor.offset, part.alignment
                )));
            }
            let size = match tensor.tensor_type.block_layout() {
                Some(_) => tensor.byte_size().ok_or_else(|| {
                    malformed(format!(
                        "tensor {:?} of type {} has shape {:?}, which is not a whole number of blocks",
                        tensor.name, tensor.tensor_type, tensor.dimensions
                    ))
                })?,
                None => 0,
            };
            let end = tensor
                .offset
                .checked_add(size)
                .filter(|&end| end <= data_length)
                .ok_or_else(|| {
                    malformed(format!(
                        "tensor {:?} extends beyond the end of the file",
                        tensor.name
                    ))
                })?;
            extents.push((tensor.offset, end, &tensor.name));
        }
        extents.sort_unstable();
        for pair in extents.windows(2) {
            if pair[0].1 > pair[1].0 {
                return Err(malformed(format!(
                    "tensors {:?} and {:?} overlap",
                    pair[0].2, pair[1].2
                )));
            }
        }
        Ok(())
    }

    /// The metadata value stored under `key`.
    pub fn metadata(&self, key: &str) -> Option<&MetadataValue> {
        self.metadata.get(key)
    }

    /// The model architecture (`general.architecture`), such as `llama`.
    pub fn architecture(&self) -> Option<&str> {
        self.metadata("general.architecture")?.as_str()
    }

    /// The descriptor of the tensor named `name`.
    pub fn tensor(&self, name: &str) -> Option<&TensorInfo> {
        self.tensors.iter().find(|tensor| tensor.name == name)
    }

    /// Size in bytes of every tensor, in file order. The size of a tensor of
    /// unrecognised type is taken as the distance from its offset to the next
    /// tensor's offset (or to the end of its file), which includes any
    /// alignment padding and is therefore an upper bound.
    pub fn tensor_sizes(&self) -> Vec<u64> {
        let mut offsets: Vec<(usize, u64)> = self
            .tensors
            .iter()
            .map(|tensor| (tensor.part, tensor.offset))
            .collect();
        offsets.sort_unstable();
        self.tensors
            .iter()
            .map(|tensor| {
                tensor.byte_size().unwrap_or_else(|| {
                    let part = &self.parts[tensor.part];
                    let next = offsets
                        .iter()
                        .find(|&&(index, offset)| index == tensor.part && offset > tensor.offset)
                        .map_or(part.file_length - part.data_offset, |&(_, offset)| offset);
                    next - tensor.offset
                })
            })
            .collect()
    }

    /// Total length in bytes of the files of the model.
    pub fn file_length(&self) -> u64 {
        self.parts.iter().map(|part| part.file_length).sum()
    }

    /// Total size in bytes of all tensor data.
    pub fn tensor_data_bytes(&self) -> u64 {
        self.tensor_sizes().iter().sum()
    }
}

/// A little-endian reader that tracks its position and refuses lengths that
/// exceed the bytes remaining in the file.
struct ByteReader<R> {
    source: R,
    position: u64,
    length: u64,
}

impl<R: Read> ByteReader<R> {
    fn read_exact(&mut self, buffer: &mut [u8]) -> Result<(), GgufError> {
        self.source.read_exact(buffer)?;
        self.position += buffer.len() as u64;
        Ok(())
    }

    fn array<const N: usize>(&mut self) -> Result<[u8; N], GgufError> {
        let mut bytes = [0_u8; N];
        self.read_exact(&mut bytes)?;
        Ok(bytes)
    }

    fn remaining(&self) -> u64 {
        self.length.saturating_sub(self.position)
    }

    fn u32(&mut self) -> Result<u32, GgufError> {
        Ok(u32::from_le_bytes(self.array()?))
    }

    fn u64(&mut self) -> Result<u64, GgufError> {
        Ok(u64::from_le_bytes(self.array()?))
    }

    fn string(&mut self) -> Result<String, GgufError> {
        let length = self.u64()?;
        if length > self.remaining() {
            return Err(malformed(format!(
                "a string of {length} bytes exceeds the {} bytes remaining",
                self.remaining()
            )));
        }
        let mut bytes = vec![0_u8; length as usize];
        self.read_exact(&mut bytes)?;
        String::from_utf8(bytes).map_err(|_| malformed("a string is not valid UTF-8"))
    }

    fn value(&mut self, value_type: ValueType, depth: u32) -> Result<MetadataValue, GgufError> {
        Ok(match value_type {
            ValueType::U8 => MetadataValue::U8(u8::from_le_bytes(self.array()?)),
            ValueType::I8 => MetadataValue::I8(i8::from_le_bytes(self.array()?)),
            ValueType::U16 => MetadataValue::U16(u16::from_le_bytes(self.array()?)),
            ValueType::I16 => MetadataValue::I16(i16::from_le_bytes(self.array()?)),
            ValueType::U32 => MetadataValue::U32(u32::from_le_bytes(self.array()?)),
            ValueType::I32 => MetadataValue::I32(i32::from_le_bytes(self.array()?)),
            ValueType::U64 => MetadataValue::U64(u64::from_le_bytes(self.array()?)),
            ValueType::I64 => MetadataValue::I64(i64::from_le_bytes(self.array()?)),
            ValueType::F32 => MetadataValue::F32(f32::from_le_bytes(self.array()?)),
            ValueType::F64 => MetadataValue::F64(f64::from_le_bytes(self.array()?)),
            ValueType::Bool => match self.array::<1>()?[0] {
                0 => MetadataValue::Bool(false),
                1 => MetadataValue::Bool(true),
                other => return Err(malformed(format!("boolean value {other}"))),
            },
            ValueType::String => MetadataValue::String(self.string()?),
            ValueType::Array => {
                if depth >= MAX_ARRAY_DEPTH {
                    return Err(malformed("metadata arrays are nested too deeply"));
                }
                let element_type = ValueType::from_code(self.u32()?)?;
                let count = self.u64()?;
                let minimum_bytes = count.saturating_mul(element_type.minimum_encoded_size());
                if minimum_bytes > self.remaining() {
                    return Err(malformed(format!(
                        "an array of {count} {} values exceeds the {} bytes remaining",
                        element_type.name(),
                        self.remaining()
                    )));
                }
                let mut values = Vec::with_capacity(count.min(MAX_RESERVED_ELEMENTS) as usize);
                for _ in 0..count {
                    values.push(self.value(element_type, depth + 1)?);
                }
                MetadataValue::Array {
                    element_type,
                    values,
                }
            }
        })
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use std::io::Cursor;

    /// Builds GGUF files in memory for tests.
    pub(crate) struct GgufBuilder {
        metadata: Vec<(String, u32, Vec<u8>)>,
        tensors: Vec<(String, Vec<u64>, u32, u64)>,
        alignment: u64,
        version: u32,
    }

    pub(crate) fn encode_string(text: &str) -> Vec<u8> {
        let mut bytes = (text.len() as u64).to_le_bytes().to_vec();
        bytes.extend_from_slice(text.as_bytes());
        bytes
    }

    impl GgufBuilder {
        pub(crate) fn new() -> Self {
            Self {
                metadata: Vec::new(),
                tensors: Vec::new(),
                alignment: DEFAULT_ALIGNMENT,
                version: 3,
            }
        }

        pub(crate) fn raw(mut self, key: &str, type_code: u32, payload: Vec<u8>) -> Self {
            self.metadata.push((key.to_owned(), type_code, payload));
            self
        }

        pub(crate) fn string(self, key: &str, value: &str) -> Self {
            self.raw(key, 8, encode_string(value))
        }

        pub(crate) fn u32(self, key: &str, value: u32) -> Self {
            self.raw(key, 4, value.to_le_bytes().to_vec())
        }

        pub(crate) fn f32(self, key: &str, value: f32) -> Self {
            self.raw(key, 6, value.to_le_bytes().to_vec())
        }

        pub(crate) fn bool_array(self, key: &str, values: &[bool]) -> Self {
            let mut payload = 7_u32.to_le_bytes().to_vec();
            payload.extend((values.len() as u64).to_le_bytes());
            payload.extend(values.iter().map(|&value| u8::from(value)));
            self.raw(key, 9, payload)
        }

        pub(crate) fn u64_array(self, key: &str, values: &[u64]) -> Self {
            let mut payload = 10_u32.to_le_bytes().to_vec();
            payload.extend((values.len() as u64).to_le_bytes());
            payload.extend(values.iter().flat_map(|value| value.to_le_bytes()));
            self.raw(key, 9, payload)
        }

        pub(crate) fn i32_array(self, key: &str, values: &[i32]) -> Self {
            let mut payload = 5_u32.to_le_bytes().to_vec();
            payload.extend((values.len() as u64).to_le_bytes());
            payload.extend(values.iter().flat_map(|value| value.to_le_bytes()));
            self.raw(key, 9, payload)
        }

        /// Removes every tensor.
        pub(crate) fn without_tensors(mut self) -> Self {
            self.tensors.clear();
            self
        }

        /// Removes the metadata key `key`.
        pub(crate) fn without(mut self, key: &str) -> Self {
            self.metadata.retain(|(present, ..)| present != key);
            self
        }

        pub(crate) fn string_array(self, key: &str, values: &[&str]) -> Self {
            let mut payload = 8_u32.to_le_bytes().to_vec();
            payload.extend_from_slice(&(values.len() as u64).to_le_bytes());
            for value in values {
                payload.extend_from_slice(&encode_string(value));
            }
            self.raw(key, 9, payload)
        }

        /// Appends a tensor, placed after the previous one at the next
        /// multiple of the alignment.
        pub(crate) fn tensor(
            mut self,
            name: &str,
            dimensions: &[u64],
            tensor_type: GgmlType,
        ) -> Self {
            let offset = self.next_offset();
            self.tensors
                .push((name.to_owned(), dimensions.to_vec(), tensor_type.0, offset));
            self
        }

        pub(crate) fn tensor_at(
            mut self,
            name: &str,
            dimensions: &[u64],
            tensor_type: GgmlType,
            offset: u64,
        ) -> Self {
            self.tensors
                .push((name.to_owned(), dimensions.to_vec(), tensor_type.0, offset));
            self
        }

        fn next_offset(&self) -> u64 {
            self.tensors
                .last()
                .map(|(name, dimensions, type_code, offset)| {
                    let info = TensorInfo {
                        name: name.clone(),
                        dimensions: dimensions.clone(),
                        tensor_type: GgmlType(*type_code),
                        part: 0,
                        offset: *offset,
                    };
                    (offset + info.byte_size().unwrap_or(0)).next_multiple_of(self.alignment)
                })
                .unwrap_or(0)
        }

        pub(crate) fn version(mut self, version: u32) -> Self {
            self.version = version;
            self
        }

        /// Serialises the file, with zeroed tensor data.
        pub(crate) fn build(&self) -> Vec<u8> {
            let mut bytes = GGUF_MAGIC.to_vec();
            bytes.extend_from_slice(&self.version.to_le_bytes());
            bytes.extend_from_slice(&(self.tensors.len() as u64).to_le_bytes());
            bytes.extend_from_slice(&(self.metadata.len() as u64).to_le_bytes());
            for (key, type_code, payload) in &self.metadata {
                bytes.extend_from_slice(&encode_string(key));
                bytes.extend_from_slice(&type_code.to_le_bytes());
                bytes.extend_from_slice(payload);
            }
            for (name, dimensions, type_code, offset) in &self.tensors {
                bytes.extend_from_slice(&encode_string(name));
                bytes.extend_from_slice(&(dimensions.len() as u32).to_le_bytes());
                for extent in dimensions {
                    bytes.extend_from_slice(&extent.to_le_bytes());
                }
                bytes.extend_from_slice(&type_code.to_le_bytes());
                bytes.extend_from_slice(&offset.to_le_bytes());
            }
            bytes.resize(
                (bytes.len() as u64).next_multiple_of(self.alignment) as usize,
                0,
            );
            bytes.resize(bytes.len() + self.next_offset() as usize, 0);
            bytes
        }
    }

    pub(crate) fn parse(bytes: &[u8]) -> Result<GgufFile, GgufError> {
        GgufFile::read(Cursor::new(bytes), bytes.len() as u64)
    }

    #[test]
    fn parses_metadata_and_tensors() {
        let bytes = GgufBuilder::new()
            .string("general.architecture", "llama")
            .u32("llama.block_count", 2)
            .f32("llama.rope.freq_base", 10000.0)
            .string_array("tokenizer.ggml.tokens", &["<s>", "</s>", "a"])
            .tensor("token_embd.weight", &[64, 3], GgmlType::F16)
            .tensor("blk.0.attn_q.weight", &[64, 64], GgmlType::Q8_0)
            .tensor("output_norm.weight", &[64], GgmlType::F32)
            .build();
        let file = parse(&bytes).unwrap();

        assert_eq!(file.version, 3);
        assert_eq!(file.architecture(), Some("llama"));
        assert_eq!(
            file.metadata("llama.block_count").unwrap().as_u64(),
            Some(2)
        );
        assert_eq!(
            file.metadata("llama.rope.freq_base").unwrap().as_f32(),
            Some(10000.0)
        );
        let tokens = file.metadata("tokenizer.ggml.tokens").unwrap();
        assert_eq!(tokens.as_array().unwrap()[2].as_str(), Some("a"));
        assert_eq!(tokens.to_string(), "[3 x string: \"<s>\" \"</s>\" \"a\"]");

        assert_eq!(file.tensors.len(), 3);
        assert_eq!(file.parts[0].data_offset % DEFAULT_ALIGNMENT, 0);
        // F16 64 x 3 = 384 bytes; Q8_0 64 x 64 = 128 blocks of 34 bytes.
        assert_eq!(file.tensor_sizes(), vec![384, 128 * 34, 256]);
        assert_eq!(file.tensor("blk.0.attn_q.weight").unwrap().offset, 384);
        assert_eq!(file.tensor_data_bytes(), 384 + 128 * 34 + 256);
    }

    #[test]
    fn recognises_block_layouts() {
        let tensor = |dimensions: &[u64], tensor_type| TensorInfo {
            name: String::new(),
            dimensions: dimensions.to_vec(),
            tensor_type,
            part: 0,
            offset: 0,
        };
        assert_eq!(
            tensor(&[4096, 4096], GgmlType::Q4_K).byte_size(),
            Some(4096 * 16 * 144)
        );
        assert_eq!(
            tensor(&[4096, 2], GgmlType::Q6_K).byte_size(),
            Some(2 * 16 * 210)
        );
        assert_eq!(tensor(&[100, 2], GgmlType::Q8_0).byte_size(), None);
        assert_eq!(tensor(&[8], GgmlType(1000)).byte_size(), None);
        assert_eq!(GgmlType::BF16.to_string(), "BF16");
        assert_eq!(GgmlType(1000).to_string(), "type 1000");
    }

    #[test]
    fn absent_dimensions_have_extent_one() {
        let has_shape = |dimensions: &[u64], shape: &[u64]| {
            TensorInfo {
                name: String::new(),
                dimensions: dimensions.to_vec(),
                tensor_type: GgmlType::F32,
                part: 0,
                offset: 0,
            }
            .has_shape(shape)
        };
        assert!(has_shape(&[64, 16], &[64, 16]));
        assert!(has_shape(&[64, 16, 1, 1], &[64, 16]));
        assert!(has_shape(&[64], &[64, 1]));
        assert!(!has_shape(&[64, 16, 2, 1], &[64, 16]));
        assert!(!has_shape(&[64, 16], &[64]));
        assert!(!has_shape(&[16, 64], &[64, 16]));
        assert!(!has_shape(&[64], &[64, 16]));
    }

    #[test]
    fn rejects_bad_headers() {
        let mut bytes = GgufBuilder::new().build();
        bytes[0] = b'X';
        assert!(matches!(parse(&bytes), Err(GgufError::BadMagic(_))));

        let bytes = GgufBuilder::new().version(3_u32.swap_bytes()).build();
        assert!(matches!(parse(&bytes), Err(GgufError::BigEndian)));

        let bytes = GgufBuilder::new().version(1).build();
        assert!(matches!(
            parse(&bytes),
            Err(GgufError::UnsupportedVersion(1))
        ));

        let bytes = GgufBuilder::new().string("general.name", "model").build();
        assert!(matches!(parse(&bytes[..30]), Err(GgufError::Io(_))));
    }

    #[test]
    fn rejects_inconsistent_tables() {
        let duplicate = GgufBuilder::new().u32("a", 1).u32("a", 2).build();
        assert!(matches!(parse(&duplicate), Err(GgufError::Malformed(_))));

        let misaligned = GgufBuilder::new()
            .tensor_at("t", &[32], GgmlType::F32, 4)
            .build();
        assert!(matches!(parse(&misaligned), Err(GgufError::Malformed(_))));

        let overlapping = GgufBuilder::new()
            .tensor_at("a", &[64], GgmlType::F32, 0)
            .tensor_at("b", &[64], GgmlType::F32, 128)
            .tensor_at("c", &[8], GgmlType::F32, 256)
            .build();
        assert!(matches!(parse(&overlapping), Err(GgufError::Malformed(_))));

        let mut truncated = GgufBuilder::new().tensor("t", &[64], GgmlType::F32).build();
        truncated.truncate(truncated.len() - 4);
        assert!(matches!(parse(&truncated), Err(GgufError::Malformed(_))));

        let mut huge_string = GgufBuilder::new().string("k", "v").build();
        let length_position = 4 + 4 + 8 + 8 + 8 + 1 + 4;
        huge_string[length_position..length_position + 8].copy_from_slice(&u64::MAX.to_le_bytes());
        assert!(matches!(parse(&huge_string), Err(GgufError::Malformed(_))));

        let bad_alignment = GgufBuilder::new().u32("general.alignment", 12).build();
        assert!(matches!(
            parse(&bad_alignment),
            Err(GgufError::Malformed(_))
        ));
    }

    #[test]
    fn sizes_unrecognised_types_by_offset() {
        let bytes = GgufBuilder::new()
            .tensor_at("unknown", &[10], GgmlType(1000), 0)
            .tensor_at("known", &[8], GgmlType::F32, 64)
            .build();
        let file = parse(&bytes).unwrap();
        assert_eq!(file.tensor_sizes(), vec![64, 32]);
    }

    /// Writes a model of three parts, of which the first holds no tensor, to
    /// a new directory and returns the path of the first part.
    fn write_parts(directory: &str, tensor_count: u32, third_index: u32) -> PathBuf {
        let directory = std::env::temp_dir().join(format!("{directory}-{}", std::process::id()));
        std::fs::create_dir_all(&directory).unwrap();
        let part = |index: u32| {
            GgufBuilder::new()
                .u32(PART_INDEX_KEY, index)
                .u32(PART_COUNT_KEY, 3)
                .u32(PART_TENSOR_COUNT_KEY, tensor_count)
        };
        let parts = [
            part(0).string("general.architecture", "llama"),
            part(1)
                .tensor("a", &[8], GgmlType::F32)
                .tensor("b", &[16], GgmlType(1000)),
            part(third_index).tensor("c", &[64], GgmlType::F32),
        ];
        for (index, part) in parts.iter().enumerate() {
            let name = format!("model-{:05}-of-00003.gguf", index + 1);
            std::fs::write(directory.join(name), part.build()).unwrap();
        }
        directory.join("model-00001-of-00003.gguf")
    }

    #[test]
    fn joins_the_parts_of_a_model() {
        let path = write_parts("et-llama-parts", 3, 2);
        let file = GgufFile::open(&path).unwrap();
        assert_eq!(file.architecture(), Some("llama"));
        let located: Vec<_> = file
            .tensors
            .iter()
            .map(|tensor| (tensor.name.as_str(), tensor.part, tensor.offset))
            .collect();
        assert_eq!(located, [("a", 1, 0), ("b", 1, 32), ("c", 2, 0)]);
        // The size of the unrecognised type extends to the end of its part.
        assert_eq!(file.tensor_sizes(), [32, 0, 256]);
        assert_eq!(file.parts.len(), 3);

        let second = path.with_file_name("model-00002-of-00003.gguf");
        let error = GgufFile::open(&second).unwrap_err().to_string();
        assert!(error.contains("part 2 of 3"), "{error}");
        std::fs::remove_file(&second).unwrap();
        let error = GgufFile::open(&path).unwrap_err().to_string();
        assert!(error.contains("model-00002-of-00003"), "{error}");
        std::fs::remove_dir_all(path.parent().unwrap()).unwrap();
    }

    #[test]
    fn rejects_inconsistent_parts() {
        for (directory, tensor_count, third_index, expected) in [
            ("et-llama-count", 4, 2, "4 are expected"),
            ("et-llama-index", 3, 1, "describes itself as part 2 of 3"),
        ] {
            let path = write_parts(directory, tensor_count, third_index);
            let error = GgufFile::open(&path).unwrap_err().to_string();
            assert!(error.contains(expected), "{error}");
            std::fs::remove_dir_all(path.parent().unwrap()).unwrap();
        }
    }
}
