# et-llama-rs

Local large-language-model inference on the Esperanto ET-SoC-1, in Rust.

The aim is a programme in the manner of Ollama: load a GGUF model, hold a
conversation from the command line, and serve an Ollama-compatible HTTP API,
with the model running on the ET-SoC-1. The plan, and what bounds its
performance, are set out in [ROADMAP.md](ROADMAP.md).

The project builds on:

- [`et-rs`](https://crates.io/crates/et-rs) (library `et_soc1`), the host
  driver for the ET-SoC-1;
- [`et-llm-rs`](https://crates.io/crates/et-llm-rs) and
  [`et-llm-k-rs`](https://crates.io/crates/et-llm-k-rs), the transformer
  operators (from milestone 2).

## Status

Milestone 0: the `et-llama info` command reads a GGUF model and assesses it
against the device. Inference is not yet implemented.

## Building

Rust 1.98 or later:

```bash
cargo build --release
```

## `et-llama info`

```text
et-llama info <model.gguf> [--context <tokens>] [--device <index>]
                           [--metadata] [--tensors]
```

The command reads the header and tensor table of a GGUF model (the tensor data
is not read, so a model of many gigabytes takes milliseconds), then reports:

- the weight formats and their sizes;
- the hyperparameters, including grouped-query attention;
- whether the weights and an f16 key/value cache fit in device DRAM;
- the bandwidth-bound ceiling on the generation rate, with an empty cache and
  with a full one.

Without `--device` the nominal figures of the ET-SoC-1 PCIe card are used
(34.27 GB of user DRAM, 128 GB/s); with `--device 0` they are queried from
`/dev/et0_ops`. `--metadata` and `--tensors` list the metadata keys and the
tensors.

Example (Llama 3.1 8B Instruct, Q4_K_M):

```text
Weight formats
  F32         66 tensors     1.07 MB    0.0%
  Q4_K       193 tensors     3.66 GB   74.4%
  Q6_K        33 tensors     1.26 GB   25.6%
  total      292 tensors     4.91 GB

Model
  architecture llama
  32 layers, width 4096, feed-forward 14336
  32 query heads over 8 key/value heads (4 per group), head dimension 128
  context 131072, vocabulary 128256
```

## Licence

Apache-2.0; see [LICENSE](LICENSE).
