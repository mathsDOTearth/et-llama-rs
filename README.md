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
  operators (the `decode-rs` kernel image). Qwen3.5 requires the
  operators of et-llm 0.10.0, and Qwen3.6 those of et-llm 0.11.0. Qwen 4
  requires those of et-llm 0.12.0, which is not yet published: until then
  `Cargo.toml` refers to an et-rs checkout beside this repository.

## Status

Milestones 0 to 6 are complete: a token is one program on the device, its
phases separated by a device-wide barrier, and Q8_0, Q4_K and Q6_K matrices
are used as stored. On aifoundry3, with 32 shires, generation runs at 82.9
tokens/s for Qwen2.5 0.5B Q8_0, 45.9 for Qwen2.5 1.5B Q4_K_M and 12.1 for
Llama 3.1 8B Q4_K_M. The next major goal is Qwen 4 (Qwen4-35B-A3B),
approached through Qwen3.5 and Qwen3.6. Qwen3.5 0.8B Q8_0, with its
recurrent and gated-attention layers, runs on the device at 59.5 tokens/s, in
agreement with the host reference and through it with llama.cpp. So does
Qwen3.6 35B-A3B Q4_K_M, a mixture of 256 experts whose weights occupy 20.2 GB
of device memory, at 17.4 tokens/s. Qwen4-35B-A3B Q4_K_M, with
four residual streams and an n-gram embedding read from the host, runs at
13.2 tokens/s in agreement with the host reference within 2048 tokens of
context. The indexer of its sparse attention, which longer contexts require,
is implemented but not yet verified on the device.

`et-llama info` assesses a GGUF model against the device; `et-llama tokenise`
runs the tokeniser; `et-llama generate` runs the model on the device, with its
Q8_0, Q4_K and Q6_K matrices used as stored and its other weights converted to
f16 at load time, or with `--cpu` an f32 forward pass on the host. Both accept
models of the Llama, Qwen2, Qwen3.5 (`qwen35`), Qwen3.6 mixture-of-experts
(`qwen35moe`) and Qwen 4 (`qwen4exp`) architectures stored as F32, F16, BF16,
Q8_0, Q4_K or Q6_K. The device path requires every model dimension (width,
head dimension, feed-forward length, that of an expert included, vocabulary,
the value heads of recurrent layers, and the rank of the stream mixers) to be
a multiple of 16, as must the key length of the indexer of sparse attention.
That indexer is evaluated only for a `--context` in which attention does not
read every earlier token, more than 2051 tokens for Qwen 4. A model stored in several
files is named by the first, `NAME-00001-of-0000M.gguf`; the others are read
from the same directory.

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

## `et-llama generate`

```text
et-llama generate <model.gguf> [--prompt <text>] [--tokens <count>]
                               [--context <tokens>] [--parse-special]
                               [--show-tokens]
                               [--kernel <path>] [--device <index>]
                               [--shires <count>] [--compare]
                               [--launches] [--prefetch-lead <bytes>]
                               [--attention-prefetch-lead <bytes>]
                               [--kv-cache <f16|f32>] [--f16-weights]
                               [--cpu [--f16-weights]]
```

Continues the prompt by greedy decoding, streaming the text to standard output
and the timings to standard error. The prompt appears once it has been
evaluated; an evaluation longer than 10 s reports its progress on standard
error every 10 s (tokens evaluated, rate and estimated time remaining).
Generation stops at an end-of-generation
token, after `--tokens` tokens (default 128; 0 evaluates the prompt only), or
when the context is full.
`--parse-special` recognises control tokens in the prompt, so that a chat
prompt can be written by hand.

On the device the command needs the `decode-rs` image of et-llm-k-rs, given by
`--kernel` or by the environment variable `ET_LLAMA_DECODE_KERNEL`. It is
built from an et-rs checkout:

```bash
(cd ../et-rs/et-llm-k-rs && cargo build --release)
export ET_LLAMA_DECODE_KERNEL=../et-rs/et-llm-k-rs/target/riscv64imac-unknown-none-elf/release/decode-rs
et-llama generate qwen2.5-0.5b-instruct-q8_0.gguf --parse-special --prompt \
  $'<|im_start|>user\nWrite a haiku about memory bandwidth.<|im_end|>\n<|im_start|>assistant\n'
```

The weights are uploaded once: the matrices of a product whose matrices
share one quantised format in the file are kept in it (Q8_0 at 1.0625 bytes
per weight, Q4_K at 0.5625 and Q6_K at 0.8203, used exactly by the
`MATVEC_Q8_0`, `MATVEC_Q4_K` and `MATVEC_Q6_K` operators), and every other
matrix, including those of a gate and up product of differing formats, is
converted to f16 on the host. The query, key and value matrices each keep
their own format: in a Q4_K_M file whose value matrix is Q6_K in some
layers, those layers run their projection as a Q4_K product and a Q6_K
one. `--f16-weights` converts every matrix to f16, as before milestone
4. The device cycles of each operator per token are reported at the end, with
the lower bound on the mean Minion clock that they imply: the firmware varies
the clock, so cycles do not convert to time at the boot frequency.
`--compare` evaluates the host reference in lock-step, its weights held as
the device holds them (quantised products exactly, the others rounded to
f16), and reports
how many greedy choices agree and the largest difference between the
logits. For a mixture of experts it also reports the smallest margin by which
an expert was chosen before another: where the margin is comparable with the
rounding of the router logits, which an f16 cache raises, the two may choose
different experts and their logits then differ by more than rounding
(`--kv-cache f32` makes this less likely). Each token is decoded by one launch of the
`PROGRAM` operator, which runs every operator of the step with a device-wide
barrier between them; `--launches` launches each operator separately
instead, for comparison. `--prefetch-lead` has each matrix-vector
product request its weights into L2 by PrefetchVA that many bytes ahead
of its loads (default 512; 0 disables it). On aifoundry3, with Qwen2.5
1.5B Q4_K_M, the default takes 0.986 of the cycles per token without
prefetch (12.56M against 12.74M). `--attention-prefetch-lead` has each
attention request its keys and values into L2 that many bytes ahead of
its key loads (default 512; 0 disables it). With Qwen2.5 1.5B Q4_K_M the
default reduces attention from 1.56M to 0.82M cycles per token, and the
token from 12.46M to 11.71M cycles (45.9 tokens/s against 43.0).
`--kv-cache` sets the element format of the key/value cache, f16 by
default (as in llama.cpp) or f32; the host reference of `--compare` and
`--cpu` rounds each key and value to f16 as the device does. With Llama 3.1
8B Q4_K_M and a prompt of 4121 tokens the f16 cache takes 545 MB against
1090 MB, and 51.23M cycles per token against 54.82M (attention 5.82M
against 9.55M), with the same output. `--cpu` runs the host reference
alone, with exact weights or, with `--f16-weights`, with f16-rounded
weights.

## `et-llama tokenise`

```text
et-llama tokenise <model.gguf> <text> [--no-special] [--parse-special]
```

Prints each token of the text: its identifier and the text it stands for.

## Tests

`cargo test` runs the unit tests. The tests in `tests/models.rs` also check
the tokeniser and forward pass against real models, when their paths are
given:

```bash
ET_LLAMA_STORIES=~/models/stories260K.gguf \
ET_LLAMA_QWEN2=~/models/qwen2.5-0.5b-instruct-q8_0.gguf \
ET_LLAMA_QWEN35=~/models/Qwen3.5-0.8B-Q8_0.gguf \
ET_LLAMA_QWEN35_4B=~/models/Qwen3.5-4B-Q8_0.gguf \
ET_LLAMA_QWEN36=~/models/Qwen3.6-35B-A3B-Q4_K_M.gguf \
ET_LLAMA_QWEN4=~/models/Qwen4-35B-A3B-Q4_K_M/Qwen4-35B-A3B-Q4_K_M-00001-of-00003.gguf \
ET_LLAMA_LLAMA31_8B=~/models/Meta-Llama-3.1-8B-Instruct-Q4_K_M.gguf \
    cargo test --release --test models
```

The tests in `tests/device.rs` compare the device with the host reference on
Qwen2.5 0.5B, Qwen3.5 0.8B and 4B, Qwen3.6 35B-A3B and Qwen4 35B-A3B, given
the models and the `decode-rs` image. Each test is skipped when its model
is not given:

```bash
ET_LLAMA_QWEN2=~/models/qwen2.5-0.5b-instruct-q8_0.gguf \
ET_LLAMA_QWEN35=~/models/Qwen3.5-0.8B-Q8_0.gguf \
ET_LLAMA_QWEN35_4B=~/models/Qwen3.5-4B-Q8_0.gguf \
ET_LLAMA_QWEN36=~/models/Qwen3.6-35B-A3B-Q4_K_M.gguf \
ET_LLAMA_QWEN4=~/models/Qwen4-35B-A3B-Q4_K_M/Qwen4-35B-A3B-Q4_K_M-00001-of-00003.gguf \
ET_LLAMA_DECODE_KERNEL=../et-rs/et-llm-k-rs/target/riscv64imac-unknown-none-elf/release/decode-rs \
    cargo test --release --test device -- --nocapture --test-threads 1
```

## Licence

Apache-2.0; see [LICENSE](LICENSE).
