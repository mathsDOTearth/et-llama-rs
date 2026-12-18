//! Local large-language-model inference on the Esperanto ET-SoC-1.
//!
//! The crate is at its first stage: it reads GGUF model files and assesses
//! whether, and how fast, a model can run on the device. The inference engine
//! is planned in `ROADMAP.md`; its device operators are to come from the
//! `et-llm-rs` and `et-llm-k-rs` crates, and the device driver is `et-rs`.
//!
//! - [`gguf`] parses the GGUF container: metadata and tensor descriptors.
//! - [`model`] derives transformer hyperparameters and the memory traffic of
//!   token generation.
//! - [`device_budget`] gives the capacity and bandwidth of the device.

pub mod device_budget;
pub mod gguf;
pub mod model;
