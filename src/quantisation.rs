//! Weight formats that the host reference implementation reads, and their
//! conversion to f32.
//!
//! A GGML tensor is stored row by row; each row holds `ne0` elements (the
//! innermost dimension) as a whole number of blocks. The formats supported
//! here are:
//!
//! - F32 and F16, one element per block;
//! - BF16, the upper half of an IEEE 754 single-precision number;
//! - Q8_0, blocks of 32 elements stored as an f16 scale `d` followed by 32
//!   signed bytes `q`, each element being `d * q`.
//!
//! The k-quantised formats (Q4_K, Q6_K) are added with the first model that
//! uses them.

use crate::gguf::GgmlType;

/// Number of elements in a Q8_0 block.
pub const Q8_0_BLOCK_ELEMENTS: usize = 32;

/// Bytes of a Q8_0 block: an f16 scale and 32 signed bytes.
pub const Q8_0_BLOCK_BYTES: usize = 2 + Q8_0_BLOCK_ELEMENTS;

/// A weight format that the host can convert to f32.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum HostFormat {
    F32,
    F16,
    Bf16,
    Q8_0,
}

impl HostFormat {
    /// The host format of a GGML type, if the type is supported.
    pub fn from_ggml(tensor_type: GgmlType) -> Option<Self> {
        match tensor_type {
            GgmlType::F32 => Some(Self::F32),
            GgmlType::F16 => Some(Self::F16),
            GgmlType::BF16 => Some(Self::Bf16),
            GgmlType::Q8_0 => Some(Self::Q8_0),
            _ => None,
        }
    }

    /// Number of elements in one block.
    pub fn block_elements(self) -> usize {
        match self {
            Self::F32 | Self::F16 | Self::Bf16 => 1,
            Self::Q8_0 => Q8_0_BLOCK_ELEMENTS,
        }
    }

    /// Bytes of one block.
    pub fn block_bytes(self) -> usize {
        match self {
            Self::F32 => 4,
            Self::F16 | Self::Bf16 => 2,
            Self::Q8_0 => Q8_0_BLOCK_BYTES,
        }
    }

    /// Bytes of a row of `elements` elements, or `None` if `elements` is not
    /// a whole number of blocks.
    pub fn row_bytes(self, elements: usize) -> Option<usize> {
        elements
            .is_multiple_of(self.block_elements())
            .then(|| elements / self.block_elements() * self.block_bytes())
    }
}

/// Converts an IEEE 754 half-precision number, given by its bits, to f32.
///
/// The conversion is exact: every f16 value, subnormals included, is
/// representable in f32. Infinities and NaNs are preserved, the NaN payload
/// being shifted into the upper bits of the f32 significand.
pub fn f16_to_f32(bits: u16) -> f32 {
    let sign = u32::from(bits & 0x8000) << 16;
    let exponent = u32::from(bits >> 10) & 0x1f;
    let significand = u32::from(bits) & 0x3ff;
    match exponent {
        0 => {
            // Zero or subnormal: significand * 2^-24, which f32 holds exactly.
            let magnitude = significand as f32 * f32::from_bits(0x3380_0000);
            f32::from_bits(sign | magnitude.to_bits())
        }
        0x1f => f32::from_bits(sign | 0x7f80_0000 | (significand << 13)),
        // Rebias the exponent from 15 to 127.
        _ => f32::from_bits(sign | ((exponent + 112) << 23) | (significand << 13)),
    }
}

/// Converts a bfloat16 number, given by its bits, to f32.
pub fn bf16_to_f32(bits: u16) -> f32 {
    f32::from_bits(u32::from(bits) << 16)
}

fn read_u16(bytes: &[u8], index: usize) -> u16 {
    u16::from_le_bytes([bytes[2 * index], bytes[2 * index + 1]])
}

/// Converts one row in `format` to f32, writing `output.len()` elements.
///
/// # Panics
///
/// Panics if `row` is not exactly the size of `output.len()` elements in
/// `format`.
pub fn dequantise_row(format: HostFormat, row: &[u8], output: &mut [f32]) {
    assert_eq!(
        format.row_bytes(output.len()),
        Some(row.len()),
        "row of {} bytes does not hold {} {format:?} elements",
        row.len(),
        output.len()
    );
    match format {
        HostFormat::F32 => {
            for (element, bytes) in output.iter_mut().zip(row.as_chunks::<4>().0) {
                *element = f32::from_le_bytes(*bytes);
            }
        }
        HostFormat::F16 => {
            for (index, element) in output.iter_mut().enumerate() {
                *element = f16_to_f32(read_u16(row, index));
            }
        }
        HostFormat::Bf16 => {
            for (index, element) in output.iter_mut().enumerate() {
                *element = bf16_to_f32(read_u16(row, index));
            }
        }
        HostFormat::Q8_0 => {
            for (elements, block) in output
                .as_chunks_mut::<Q8_0_BLOCK_ELEMENTS>()
                .0
                .iter_mut()
                .zip(row.as_chunks::<Q8_0_BLOCK_BYTES>().0)
            {
                let scale = f16_to_f32(read_u16(block, 0));
                for (element, &quantised) in elements.iter_mut().zip(&block[2..]) {
                    *element = scale * f32::from(quantised as i8);
                }
            }
        }
    }
}

/// Inner product of one row in `format` with the f32 vector `input`.
///
/// The row is converted to f32 element by element and accumulated in f32, so
/// the result does not depend on any quantisation of `input`.
///
/// # Panics
///
/// Panics if `row` is not exactly the size of `input.len()` elements in
/// `format`.
pub fn dot_row(format: HostFormat, row: &[u8], input: &[f32]) -> f32 {
    assert_eq!(
        format.row_bytes(input.len()),
        Some(row.len()),
        "row of {} bytes does not hold {} {format:?} elements",
        row.len(),
        input.len()
    );
    match format {
        HostFormat::F32 => row
            .as_chunks::<4>()
            .0
            .iter()
            .zip(input)
            .map(|(bytes, x)| f32::from_le_bytes(*bytes) * x)
            .sum(),
        HostFormat::F16 => input
            .iter()
            .enumerate()
            .map(|(index, x)| f16_to_f32(read_u16(row, index)) * x)
            .sum(),
        HostFormat::Bf16 => input
            .iter()
            .enumerate()
            .map(|(index, x)| bf16_to_f32(read_u16(row, index)) * x)
            .sum(),
        HostFormat::Q8_0 => input
            .as_chunks::<Q8_0_BLOCK_ELEMENTS>()
            .0
            .iter()
            .zip(row.as_chunks::<Q8_0_BLOCK_BYTES>().0)
            .map(|(inputs, block)| {
                let scale = f16_to_f32(read_u16(block, 0));
                let mut partial = [0.0_f32; 8];
                for (lane, (x, &quantised)) in inputs.iter().zip(&block[2..]).enumerate() {
                    partial[lane % 8] += f32::from(quantised as i8) * x;
                }
                scale * partial.iter().sum::<f32>()
            })
            .sum(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn converts_half_precision() {
        assert_eq!(f16_to_f32(0x0000), 0.0);
        assert!(f16_to_f32(0x8000).is_sign_negative());
        assert_eq!(f16_to_f32(0x3c00), 1.0);
        assert_eq!(f16_to_f32(0xc000), -2.0);
        assert_eq!(f16_to_f32(0x3555), 0.333_251_95);
        assert_eq!(f16_to_f32(0x7bff), 65504.0);
        // Smallest subnormal and largest subnormal.
        assert_eq!(f16_to_f32(0x0001), 2.0_f32.powi(-24));
        assert_eq!(f16_to_f32(0x03ff), 1023.0 * 2.0_f32.powi(-24));
        assert_eq!(f16_to_f32(0x7c00), f32::INFINITY);
        assert_eq!(f16_to_f32(0xfc00), f32::NEG_INFINITY);
        assert!(f16_to_f32(0x7e00).is_nan());
    }

    #[test]
    fn converts_bfloat16() {
        assert_eq!(bf16_to_f32(0x3f80), 1.0);
        assert_eq!(bf16_to_f32(0xc040), -3.0);
    }

    #[test]
    fn sizes_rows() {
        assert_eq!(HostFormat::Q8_0.row_bytes(64), Some(68));
        assert_eq!(HostFormat::Q8_0.row_bytes(48), None);
        assert_eq!(HostFormat::F16.row_bytes(7), Some(14));
        assert_eq!(HostFormat::from_ggml(GgmlType::Q4_K), None);
    }

    /// Encodes a Q8_0 row from scales and quantised values.
    fn q8_0_row(blocks: &[(u16, [i8; 32])]) -> Vec<u8> {
        let mut row = Vec::new();
        for (scale, values) in blocks {
            row.extend_from_slice(&scale.to_le_bytes());
            row.extend(values.iter().map(|&value| value as u8));
        }
        row
    }

    #[test]
    fn dequantises_and_multiplies_q8_0() {
        let mut first = [0_i8; 32];
        let mut second = [0_i8; 32];
        for index in 0..32 {
            first[index] = index as i8 - 16;
            second[index] = if index % 2 == 0 { 127 } else { -128 };
        }
        // Scales 0.5 (0x3800) and 0.25 (0x3400).
        let row = q8_0_row(&[(0x3800, first), (0x3400, second)]);
        let mut values = [0.0_f32; 64];
        dequantise_row(HostFormat::Q8_0, &row, &mut values);
        assert_eq!(values[0], -8.0);
        assert_eq!(values[31], 7.5);
        assert_eq!(values[32], 31.75);
        assert_eq!(values[33], -32.0);

        let input: Vec<f32> = (0..64).map(|index| (index % 5) as f32 - 2.0).collect();
        let expected: f32 = values.iter().zip(&input).map(|(w, x)| w * x).sum();
        assert_eq!(dot_row(HostFormat::Q8_0, &row, &input), expected);
    }

    #[test]
    fn multiplies_plain_formats() {
        let input = [1.0_f32, -2.0, 0.5];
        let f32_row: Vec<u8> = [2.0_f32, 1.0, 4.0]
            .iter()
            .flat_map(|value| value.to_le_bytes())
            .collect();
        assert_eq!(dot_row(HostFormat::F32, &f32_row, &input), 2.0);
        // 2.0, 1.0 and 4.0 in f16 and in bf16.
        let f16_row: Vec<u8> = [0x4000_u16, 0x3c00, 0x4400]
            .iter()
            .flat_map(|value| value.to_le_bytes())
            .collect();
        assert_eq!(dot_row(HostFormat::F16, &f16_row, &input), 2.0);
        let bf16_row: Vec<u8> = [0x4000_u16, 0x3f80, 0x4080]
            .iter()
            .flat_map(|value| value.to_le_bytes())
            .collect();
        assert_eq!(dot_row(HostFormat::Bf16, &bf16_row, &input), 2.0);
    }
}
