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
//!   signed bytes `q`, each element being `d * q`;
//! - Q4_K, super-blocks of 256 elements in 144 bytes: f16 factors `d` and
//!   `dmin`, twelve bytes of 6-bit scales `sc` and minima `m` for eight
//!   sub-blocks of 32, and 4-bit values `q`, each element being `d sc q -
//!   dmin m`;
//! - Q6_K, super-blocks of 256 elements in 210 bytes: 6-bit values `q` (low
//!   nibbles, then high bit pairs), sixteen signed 8-bit scales `sc` for
//!   groups of 16 and an f16 factor `d`, each element being `d sc (q - 32)`;
//! - IQ4_NL, blocks of 32 elements stored as an f16 scale `d` followed by 16
//!   bytes, of which the low nibbles index the first 16 elements and the high
//!   nibbles the others, each element being `d * table[q]` for a fixed table
//!   of 16 signed bytes ([`IQ4_NL_VALUES`]).
//!
//! The k-quantised elements are evaluated in f32 in the order of llama.cpp
//! (`dequantize_row_q4_K`, `dequantize_row_q6_K`).

use crate::gguf::GgmlType;
use et_llm::decode::q4_k_scale_min;

/// Number of elements in a Q8_0 block.
pub const Q8_0_BLOCK_ELEMENTS: usize = 32;

/// Bytes of a Q8_0 block: an f16 scale and 32 signed bytes.
pub const Q8_0_BLOCK_BYTES: usize = 2 + Q8_0_BLOCK_ELEMENTS;

/// Number of elements in a Q4_K or Q6_K super-block.
pub const K_QUANT_BLOCK_ELEMENTS: usize = 256;

/// Bytes of a Q4_K super-block.
pub const Q4_K_BLOCK_BYTES: usize = 144;

/// Bytes of a Q6_K super-block.
pub const Q6_K_BLOCK_BYTES: usize = 210;

/// Number of elements in an IQ4_NL block.
pub const IQ4_NL_BLOCK_ELEMENTS: usize = 32;

/// Bytes of an IQ4_NL block: an f16 scale and 32 indices of 4 bits.
pub const IQ4_NL_BLOCK_BYTES: usize = 2 + IQ4_NL_BLOCK_ELEMENTS / 2;

/// Values, before scaling, that the indices of IQ4_NL denote (llama.cpp
/// `kvalues_iq4nl`).
pub const IQ4_NL_VALUES: [i8; 16] = [
    -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113,
];

/// A weight format that the host can convert to f32.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum HostFormat {
    F32,
    F16,
    Bf16,
    Q8_0,
    #[allow(non_camel_case_types)]
    Q4_K,
    #[allow(non_camel_case_types)]
    Q6_K,
    Iq4Nl,
}

impl HostFormat {
    /// The host format of a GGML type, if the type is supported.
    pub fn from_ggml(tensor_type: GgmlType) -> Option<Self> {
        match tensor_type {
            GgmlType::F32 => Some(Self::F32),
            GgmlType::F16 => Some(Self::F16),
            GgmlType::BF16 => Some(Self::Bf16),
            GgmlType::Q8_0 => Some(Self::Q8_0),
            GgmlType::Q4_K => Some(Self::Q4_K),
            GgmlType::Q6_K => Some(Self::Q6_K),
            GgmlType::IQ4_NL => Some(Self::Iq4Nl),
            _ => None,
        }
    }

    /// Number of elements in one block.
    pub fn block_elements(self) -> usize {
        match self {
            Self::F32 | Self::F16 | Self::Bf16 => 1,
            Self::Q8_0 => Q8_0_BLOCK_ELEMENTS,
            Self::Q4_K | Self::Q6_K => K_QUANT_BLOCK_ELEMENTS,
            Self::Iq4Nl => IQ4_NL_BLOCK_ELEMENTS,
        }
    }

    /// Bytes of one block.
    pub fn block_bytes(self) -> usize {
        match self {
            Self::F32 => 4,
            Self::F16 | Self::Bf16 => 2,
            Self::Q8_0 => Q8_0_BLOCK_BYTES,
            Self::Q4_K => Q4_K_BLOCK_BYTES,
            Self::Q6_K => Q6_K_BLOCK_BYTES,
            Self::Iq4Nl => IQ4_NL_BLOCK_BYTES,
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

/// Converts the Q4_K super-block `block` to `output` (llama.cpp
/// `dequantize_row_q4_K`).
fn dequantise_q4_k_block(
    block: &[u8; Q4_K_BLOCK_BYTES],
    output: &mut [f32; K_QUANT_BLOCK_ELEMENTS],
) {
    let d = f16_to_f32(read_u16(block, 0));
    let dmin = f16_to_f32(read_u16(block, 1));
    let scales = &block[4..16];
    for chunk in 0..4 {
        let quants = &block[16 + 32 * chunk..48 + 32 * chunk];
        for half in 0..2 {
            let (scale, minimum) = q4_k_scale_min(scales, 2 * chunk + half);
            let (factor, offset) = (d * f32::from(scale), dmin * f32::from(minimum));
            for (lane, &byte) in quants.iter().enumerate() {
                let quant = if half == 0 { byte & 0xf } else { byte >> 4 };
                output[64 * chunk + 32 * half + lane] = factor * f32::from(quant) - offset;
            }
        }
    }
}

/// Converts the Q6_K super-block `block` to `output` (llama.cpp
/// `dequantize_row_q6_K`).
fn dequantise_q6_k_block(
    block: &[u8; Q6_K_BLOCK_BYTES],
    output: &mut [f32; K_QUANT_BLOCK_ELEMENTS],
) {
    let d = f16_to_f32(read_u16(block, 104));
    for half in 0..2 {
        let low = &block[64 * half..64 * half + 64];
        let high = &block[128 + 32 * half..160 + 32 * half];
        let scales = &block[192 + 8 * half..200 + 8 * half];
        for lane in 0..32 {
            let bits = high[lane];
            let quants = [
                (low[lane] & 0xf) | (bits & 3) << 4,
                (low[lane + 32] & 0xf) | (bits >> 2 & 3) << 4,
                (low[lane] >> 4) | (bits >> 4 & 3) << 4,
                (low[lane + 32] >> 4) | (bits >> 6 & 3) << 4,
            ];
            for (quarter, &quant) in quants.iter().enumerate() {
                let scale = f32::from(scales[lane / 16 + 2 * quarter] as i8);
                let value = (i32::from(quant) - 32) as f32;
                output[128 * half + 32 * quarter + lane] = d * scale * value;
            }
        }
    }
}

/// Converts the IQ4_NL block `block` to `output` (llama.cpp
/// `dequantize_row_iq4_nl`).
fn dequantise_iq4_nl_block(
    block: &[u8; IQ4_NL_BLOCK_BYTES],
    output: &mut [f32; IQ4_NL_BLOCK_ELEMENTS],
) {
    let scale = f16_to_f32(read_u16(block, 0));
    let (low, high) = output.split_at_mut(IQ4_NL_BLOCK_ELEMENTS / 2);
    for ((low, high), &indices) in low.iter_mut().zip(high).zip(&block[2..]) {
        *low = scale * f32::from(IQ4_NL_VALUES[usize::from(indices & 0xf)]);
        *high = scale * f32::from(IQ4_NL_VALUES[usize::from(indices >> 4)]);
    }
}

/// Converts super-block `block` of the k-quantised `row` to `output`.
fn dequantise_k_quant_block(
    format: HostFormat,
    row: &[u8],
    block: usize,
    output: &mut [f32; K_QUANT_BLOCK_ELEMENTS],
) {
    match format {
        HostFormat::Q4_K => {
            let bytes = &row.as_chunks::<Q4_K_BLOCK_BYTES>().0[block];
            dequantise_q4_k_block(bytes, output);
        }
        HostFormat::Q6_K => {
            let bytes = &row.as_chunks::<Q6_K_BLOCK_BYTES>().0[block];
            dequantise_q6_k_block(bytes, output);
        }
        other => unreachable!("{other:?} is not k-quantised"),
    }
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
        HostFormat::Iq4Nl => {
            for (elements, block) in output
                .as_chunks_mut::<IQ4_NL_BLOCK_ELEMENTS>()
                .0
                .iter_mut()
                .zip(row.as_chunks::<IQ4_NL_BLOCK_BYTES>().0)
            {
                dequantise_iq4_nl_block(block, elements);
            }
        }
        HostFormat::Q4_K | HostFormat::Q6_K => {
            let blocks = output.as_chunks_mut::<K_QUANT_BLOCK_ELEMENTS>().0;
            for (block, elements) in blocks.iter_mut().enumerate() {
                dequantise_k_quant_block(format, row, block, elements);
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
        HostFormat::Iq4Nl => {
            let mut weights = [0.0_f32; IQ4_NL_BLOCK_ELEMENTS];
            input
                .as_chunks::<IQ4_NL_BLOCK_ELEMENTS>()
                .0
                .iter()
                .zip(row.as_chunks::<IQ4_NL_BLOCK_BYTES>().0)
                .map(|(inputs, block)| {
                    dequantise_iq4_nl_block(block, &mut weights);
                    weights.iter().zip(inputs).map(|(w, x)| w * x).sum::<f32>()
                })
                .sum()
        }
        HostFormat::Q4_K | HostFormat::Q6_K => {
            let mut weights = [0.0_f32; K_QUANT_BLOCK_ELEMENTS];
            let mut partial = [0.0_f32; 8];
            let blocks = input.as_chunks::<K_QUANT_BLOCK_ELEMENTS>().0;
            for (block, inputs) in blocks.iter().enumerate() {
                dequantise_k_quant_block(format, row, block, &mut weights);
                for (lane, (weight, x)) in weights.iter().zip(inputs).enumerate() {
                    partial[lane % 8] += weight * x;
                }
            }
            partial.iter().sum()
        }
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
        assert_eq!(
            HostFormat::from_ggml(GgmlType::Q4_K),
            Some(HostFormat::Q4_K)
        );
        assert_eq!(HostFormat::Q4_K.row_bytes(512), Some(288));
        assert_eq!(HostFormat::Q6_K.row_bytes(512), Some(420));
        assert_eq!(HostFormat::Q6_K.row_bytes(128), None);
        assert_eq!(HostFormat::from_ggml(GgmlType(13)), None);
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

    /// Fills `bytes` from a linear congruential generator seeded with `seed`.
    fn pseudo_random_bytes(seed: u64, bytes: &mut [u8]) {
        let mut state = seed;
        for byte in bytes {
            state = state
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            *byte = (state >> 56) as u8;
        }
    }

    #[test]
    fn dequantises_and_multiplies_k_quants() {
        let input: Vec<f32> = (0..512).map(|index| (index % 7) as f32 - 3.0).collect();
        for (format, block_bytes) in [
            (HostFormat::Q4_K, Q4_K_BLOCK_BYTES),
            (HostFormat::Q6_K, Q6_K_BLOCK_BYTES),
        ] {
            let mut row = vec![0_u8; 2 * block_bytes];
            pseudo_random_bytes(block_bytes as u64, &mut row);
            // Finite factors: d = 0.125 (0x3000) and, for Q4_K, dmin = 0.25
            // (0x3400) in the first super-block; d = -0.5 (0xb800) and dmin =
            // -1 (0xbc00) in the second.
            for (block, factor) in [0x3000_u16, 0xb800].into_iter().enumerate() {
                let start = block * block_bytes;
                let factor_offset = if format == HostFormat::Q4_K { 0 } else { 208 };
                row[start + factor_offset..start + factor_offset + 2]
                    .copy_from_slice(&factor.to_le_bytes());
                if format == HostFormat::Q4_K {
                    row[start + 2..start + 4].copy_from_slice(&(factor ^ 0x0400).to_le_bytes());
                }
            }
            let mut values = [0.0_f32; 512];
            dequantise_row(format, &row, &mut values);
            for (index, &value) in values.iter().enumerate() {
                let block = &row[index / 256 * block_bytes..][..block_bytes];
                let expected = match format {
                    HostFormat::Q4_K => {
                        et_llm::decode::q4_k_block_value(block.try_into().unwrap(), index % 256)
                    }
                    _ => et_llm::decode::q6_k_block_value(block.try_into().unwrap(), index % 256),
                };
                assert_eq!(value, expected, "{format:?} element {index}");
            }
            let mut partial = [0.0_f32; 8];
            for (lane, (weight, x)) in values.iter().zip(&input).enumerate() {
                partial[lane % 8] += weight * x;
            }
            assert_eq!(dot_row(format, &row, &input), partial.iter().sum::<f32>());
        }
    }

    #[test]
    fn dequantises_and_multiplies_iq4_nl() {
        // Scale 0.5; element i has index i % 16 in the first half and
        // 15 - i % 16 in the second.
        let mut row = 0x3800_u16.to_le_bytes().to_vec();
        row.extend((0..16_u8).map(|index| index | (15 - index) << 4));
        assert_eq!(HostFormat::Iq4Nl.row_bytes(32), Some(row.len()));
        let mut elements = [0.0; 32];
        dequantise_row(HostFormat::Iq4Nl, &row, &mut elements);
        for index in 0..16 {
            let expected = 0.5 * f32::from(IQ4_NL_VALUES[index]);
            assert_eq!(elements[index], expected);
            assert_eq!(elements[31 - index], expected);
        }
        let input: [f32; 32] = std::array::from_fn(|index| index as f32 - 7.0);
        let expected: f32 = elements.iter().zip(&input).map(|(w, x)| w * x).sum();
        assert_eq!(dot_row(HostFormat::Iq4Nl, &row, &input), expected);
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
