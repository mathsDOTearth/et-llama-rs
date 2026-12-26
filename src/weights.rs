//! Memory-mapped access to the tensor data of a GGUF file.
//!
//! The file is mapped read-only; tensor data is read in place, so opening a
//! model costs the parse of its header and no copy of its weights. Pages are
//! brought in by the operating system as the forward pass touches them.

use std::fmt;
use std::fs::File;
use std::path::Path;

use memmap2::Mmap;

use crate::gguf::{GgufError, GgufFile, TensorInfo};
use crate::quantisation::{self, HostFormat};

/// Failure to open a model or to interpret one of its tensors.
#[derive(Debug)]
pub enum WeightsError {
    /// The file could not be read or parsed.
    Gguf(GgufError),
    /// A required tensor is absent.
    MissingTensor(String),
    /// A tensor is in a format the host cannot convert.
    UnsupportedFormat { tensor: String, format: String },
    /// A tensor does not have the expected shape.
    Shape {
        tensor: String,
        expected: String,
        found: Vec<u64>,
    },
}

impl fmt::Display for WeightsError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Gguf(error) => write!(formatter, "{error}"),
            Self::MissingTensor(name) => write!(formatter, "tensor {name} is absent"),
            Self::UnsupportedFormat { tensor, format } => write!(
                formatter,
                "tensor {tensor} is stored as {format}, which the host reference does not read"
            ),
            Self::Shape {
                tensor,
                expected,
                found,
            } => write!(
                formatter,
                "tensor {tensor} has dimensions {found:?}; expected {expected}"
            ),
        }
    }
}

impl std::error::Error for WeightsError {}

impl From<GgufError> for WeightsError {
    fn from(error: GgufError) -> Self {
        Self::Gguf(error)
    }
}

impl From<std::io::Error> for WeightsError {
    fn from(error: std::io::Error) -> Self {
        Self::Gguf(GgufError::Io(error))
    }
}

/// A parsed GGUF file together with a read-only mapping of its contents.
pub struct ModelWeights {
    gguf: GgufFile,
    mapping: Mmap,
}

impl ModelWeights {
    /// Opens, parses and maps the file at `path`.
    pub fn open(path: impl AsRef<Path>) -> Result<Self, WeightsError> {
        let gguf = GgufFile::open(&path)?;
        let file = File::open(&path)?;
        // SAFETY: the mapping is read-only. Its contents are undefined if
        // another process truncates or rewrites the file while it is mapped,
        // as for any memory-mapped model loader; model files are not modified
        // in place.
        let mapping = unsafe { Mmap::map(&file)? };
        if (mapping.len() as u64) < gguf.file_length {
            return Err(WeightsError::Gguf(GgufError::Malformed(
                "the file was truncated after its header was read".to_owned(),
            )));
        }
        Ok(Self { gguf, mapping })
    }

    /// A model held in memory, parsed from the bytes of a GGUF file.
    #[cfg(test)]
    pub(crate) fn from_bytes(bytes: &[u8]) -> Self {
        let gguf = crate::gguf::tests::parse(bytes).expect("file parses");
        let mut mapping = memmap2::MmapMut::map_anon(bytes.len()).expect("mapping succeeds");
        mapping.copy_from_slice(bytes);
        let mapping = mapping.make_read_only().expect("mapping becomes read-only");
        Self { gguf, mapping }
    }

    /// The parsed header.
    pub fn gguf(&self) -> &GgufFile {
        &self.gguf
    }

    /// Descriptor of the tensor `name`.
    pub fn tensor_info(&self, name: &str) -> Result<&TensorInfo, WeightsError> {
        self.gguf
            .tensor(name)
            .ok_or_else(|| WeightsError::MissingTensor(name.to_owned()))
    }

    /// Host format of the tensor `info`.
    fn host_format(info: &TensorInfo) -> Result<HostFormat, WeightsError> {
        HostFormat::from_ggml(info.tensor_type).ok_or_else(|| WeightsError::UnsupportedFormat {
            tensor: info.name.clone(),
            format: info.tensor_type.to_string(),
        })
    }

    /// Locates the two-dimensional tensor `name` with `input_length` columns
    /// (its innermost dimension) and `output_length` rows.
    pub fn matrix(
        &self,
        name: &str,
        input_length: usize,
        output_length: usize,
    ) -> Result<Matrix, WeightsError> {
        let info = self.tensor_info(name)?;
        if info.dimensions != [input_length as u64, output_length as u64] {
            return Err(WeightsError::Shape {
                tensor: name.to_owned(),
                expected: format!("[{input_length}, {output_length}]"),
                found: info.dimensions.clone(),
            });
        }
        self.matrix_of_rows(info, input_length, output_length)
    }

    /// Locates the `count` matrices stored as the three-dimensional tensor
    /// `name`, whose outermost dimension selects the matrix. Each has
    /// `input_length` columns and `output_length` rows.
    pub fn matrices(
        &self,
        name: &str,
        input_length: usize,
        output_length: usize,
        count: usize,
    ) -> Result<Vec<Matrix>, WeightsError> {
        let info = self.tensor_info(name)?;
        if info.dimensions != [input_length as u64, output_length as u64, count as u64] {
            return Err(WeightsError::Shape {
                tensor: name.to_owned(),
                expected: format!("[{input_length}, {output_length}, {count}]"),
                found: info.dimensions.clone(),
            });
        }
        let first = self.matrix_of_rows(info, input_length, output_length)?;
        Ok((0..count)
            .map(|index| Matrix {
                data_offset: first.data_offset + index * first.byte_size(),
                ..first
            })
            .collect())
    }

    /// Locates the one-dimensional tensor `name` as a matrix of one row of
    /// `input_length` elements.
    pub fn row_matrix(&self, name: &str, input_length: usize) -> Result<Matrix, WeightsError> {
        let info = self.tensor_info(name)?;
        if info.dimensions != [input_length as u64] {
            return Err(WeightsError::Shape {
                tensor: name.to_owned(),
                expected: format!("[{input_length}]"),
                found: info.dimensions.clone(),
            });
        }
        self.matrix_of_rows(info, input_length, 1)
    }

    /// Reads the one-dimensional tensor `name` of `length` elements as f32.
    pub fn vector(&self, name: &str, length: usize) -> Result<Vec<f32>, WeightsError> {
        let matrix = self.row_matrix(name, length)?;
        let mut values = vec![0.0; length];
        matrix.dequantise_row(self, 0, &mut values);
        Ok(values)
    }

    /// Reads the one-dimensional tensor `name` as f32 if it is present.
    pub fn optional_vector(
        &self,
        name: &str,
        length: usize,
    ) -> Result<Option<Vec<f32>>, WeightsError> {
        if self.gguf.tensor(name).is_none() {
            return Ok(None);
        }
        self.vector(name, length).map(Some)
    }

    fn matrix_of_rows(
        &self,
        info: &TensorInfo,
        input_length: usize,
        output_length: usize,
    ) -> Result<Matrix, WeightsError> {
        let format = Self::host_format(info)?;
        let row_bytes = format
            .row_bytes(input_length)
            .ok_or_else(|| WeightsError::Shape {
                tensor: info.name.clone(),
                expected: format!("whole {format:?} blocks"),
                found: info.dimensions.clone(),
            })?;
        Ok(Matrix {
            format,
            data_offset: (self.gguf.data_offset + info.offset) as usize,
            row_bytes,
            input_length,
            output_length,
        })
    }

    fn bytes(&self, offset: usize, length: usize) -> &[u8] {
        &self.mapping[offset..offset + length]
    }
}

/// Location and layout of a weight matrix within a [`ModelWeights`].
///
/// Row `r` holds the weights of output `r` and is contiguous, so a
/// matrix-vector product is one inner product per row.
#[derive(Clone, Copy, Debug)]
pub struct Matrix {
    pub format: HostFormat,
    data_offset: usize,
    row_bytes: usize,
    /// Elements per row (the innermost GGUF dimension).
    pub input_length: usize,
    /// Number of rows.
    pub output_length: usize,
}

/// The quantised format shared by every one of `matrices` (Q8_0, Q4_K or
/// Q6_K), whose product the device then evaluates with the weights as
/// stored; `None` when the formats differ or are not quantised, the
/// product then being evaluated in f16. The block length of a format
/// divides the rows of every matrix in it.
pub fn shared_quantised_format(matrices: &[&Matrix]) -> Option<HostFormat> {
    let format = matrices.first()?.format;
    let quantised = matches!(
        format,
        HostFormat::Q8_0 | HostFormat::Q4_K | HostFormat::Q6_K
    );
    (quantised && matrices.iter().all(|matrix| matrix.format == format)).then_some(format)
}

impl Matrix {
    /// Encoded bytes of row `row`.
    pub fn row<'a>(&self, weights: &'a ModelWeights, row: usize) -> &'a [u8] {
        assert!(row < self.output_length, "row {row} out of range");
        weights.bytes(self.data_offset + row * self.row_bytes, self.row_bytes)
    }

    /// Converts row `row` to f32.
    pub fn dequantise_row(&self, weights: &ModelWeights, row: usize, output: &mut [f32]) {
        quantisation::dequantise_row(self.format, self.row(weights, row), output);
    }

    /// Inner product of row `row` with `input`.
    pub fn dot_row(&self, weights: &ModelWeights, row: usize, input: &[f32]) -> f32 {
        quantisation::dot_row(self.format, self.row(weights, row), input)
    }

    /// Total bytes of the matrix.
    pub fn byte_size(&self) -> usize {
        self.row_bytes * self.output_length
    }
}
