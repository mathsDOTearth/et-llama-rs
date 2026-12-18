//! Memory capacity and bandwidth of the ET-SoC-1 on which a model is to run.

use et_soc1::Device;

/// DRAM available to user allocations on the aifoundry3 ET-SoC-1 card, in
/// bytes, as reported by `ETSOC1_IOCTL_GET_USER_DRAM_INFO`.
pub const NOMINAL_DRAM_BYTES: u64 = 34_265_366_528;

/// DDR bandwidth of the ET-SoC-1, in bytes per second (128,000 MB/s as
/// reported by the device configuration).
pub const NOMINAL_BANDWIDTH_BYTES_PER_SECOND: f64 = 128.0e9;

/// Capacity and bandwidth against which a model is assessed.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DeviceBudget {
    /// Device DRAM available for weights, cache and scratch space, in bytes.
    pub dram_bytes: u64,
    /// Peak DRAM bandwidth, in bytes per second.
    pub bandwidth_bytes_per_second: f64,
    /// Number of compute shires, when queried from a device.
    pub shire_count: Option<u32>,
    /// Minion clock in MHz, when the device reports it.
    pub minion_frequency_mhz: Option<u32>,
}

impl DeviceBudget {
    /// Figures for the ET-SoC-1 PCIe card, for use without a device.
    pub fn nominal() -> Self {
        Self {
            dram_bytes: NOMINAL_DRAM_BYTES,
            bandwidth_bytes_per_second: NOMINAL_BANDWIDTH_BYTES_PER_SECOND,
            shire_count: None,
            minion_frequency_mhz: None,
        }
    }

    /// Figures reported by device `index` (`/dev/et{index}_ops`).
    pub fn query(index: u32) -> et_soc1::Result<Self> {
        let device = Device::open(index)?;
        let properties = device.properties()?;
        Ok(Self {
            dram_bytes: device.dram_available(),
            bandwidth_bytes_per_second: f64::from(properties.ddr_bandwidth) * 1.0e6,
            shire_count: Some(properties.shire_mask.count_ones()),
            minion_frequency_mhz: properties.minion_boot_freq,
        })
    }
}
