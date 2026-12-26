//! Local large-language-model inference on the Esperanto ET-SoC-1.
//!
//! The crate reads GGUF model files, assesses whether and how fast a model
//! can run on the device, evaluates models on the host as the reference, and
//! evaluates them on the device (see `ROADMAP.md`). Device operators come
//! from the `et-llm-rs` and `et-llm-k-rs` crates, and the device driver is
//! `et-rs`.
//!
//! - [`gguf`] parses the GGUF container: metadata and tensor descriptors.
//! - [`model`] derives transformer hyperparameters and the memory traffic of
//!   token generation.
//! - [`device_budget`] gives the capacity and bandwidth of the device.
//! - [`weights`] maps the tensor data of a model into memory.
//! - [`quantisation`] converts the stored weight formats to f32.
//! - [`tokeniser`] encodes and decodes text with the model's vocabulary.
//! - [`delta_net`] holds the recurrence of the Gated DeltaNet layers.
//! - [`ngram`] selects the rows of the hashed n-gram embedding of Qwen 4.
//! - [`reference`](mod@reference) evaluates the model on the host in f32.
//! - [`device`] evaluates the model on the device, with quantised or f16
//!   weights.

pub mod delta_net;
pub mod device;
pub mod device_budget;
pub mod gguf;
pub mod model;
pub mod ngram;
pub mod quantisation;
pub mod reference;
pub mod tokeniser;
pub mod weights;
