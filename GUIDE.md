# User guide

This guide leads from a computer with an ET-SoC-1 card to a conversation with a
language model and to a server that programmes written for Ollama can use. The
options of each command are described in [README.md](README.md) and printed by
`et-llama <command> --help`.

## 1. Requirements

- An ET-SoC-1 PCIe card with its `et` kernel driver loaded, and permission to
  open `/dev/et0_ops`. Without a card, `--cpu` runs a model on the host, far
  more slowly; it needs no kernel image.
- Rust 1.98 or later, installed with `rustup`, and the target of the device:

  ```bash
  rustup target add riscv64imac-unknown-none-elf
  ```

- Memory of the host for the file of the model, which is read by memory mapping.
  Qwen 4 reads its n-gram embedding (11.5 GB) from the host during generation,
  so that a disk slower than an SSD delays it unless the file remains in memory.

## 2. Installation

Two repositories are cloned beside each other: et-rs, which holds the driver and
the device kernels, and et-llama-rs. Each is cloned at the tag of its release:
et-llama-rs 1.0.0 requires the kernel image of et-llm 0.13.0.

```bash
mkdir -p ~/Rust && cd ~/Rust
git clone --branch et-llm-v0.13.0 https://github.com/mathsDOTearth/et-rs
git clone --branch v1.0.0 https://github.com/mathsDOTearth/et-llama-rs

(cd et-rs/et-llm-k-rs && cargo build --release)
(cd et-llama-rs && cargo build --release)
```

The device commands need the kernel image that the first build produces. An
environment variable names it, for example in `~/.bashrc`:

```bash
export ET_LLAMA_DECODE_KERNEL=~/Rust/et-rs/et-llm-k-rs/target/riscv64imac-unknown-none-elf/release/decode-rs
export PATH=$PATH:~/Rust/et-llama-rs/target/release
```

The image and the programme must be built from matching versions: after an update
of either repository, both builds are repeated.

## 3. Choosing a model

Models are read from GGUF files, such as those published on Hugging Face by
ggml-org and Unsloth. The architectures supported are Llama, Qwen2, Qwen3.5,
Qwen3.6 mixture-of-experts and Qwen 4, with weights in F32, F16, BF16, Q8_0,
Q4_K or Q6_K. Among the files of a model, `Q8_0` and `Q4_K_M` are suitable.
Rates measured on one card with 32 shires:

| Model                        | Memory of the card | Tokens/s | Tools |
|------------------------------|--------------------|----------|-------|
| Qwen2.5 0.5B Instruct Q8_0   | 0.5 GB             | 73 to 83 | no    |
| Qwen3.5 0.8B Q8_0            | 0.8 GB             | 53 to 60 | yes   |
| Llama 3.1 8B Instruct Q4_K_M | 4.9 GB             | 12       | no    |
| Qwen3.6 35B-A3B Q4_K_M       | 20.2 GB            | 17       | yes   |
| Qwen4 35B-A3B Q4_K_M         | 20.8 GB            | 13       | yes   |

The memory is that of the weights, to which the context adds its cache. The
clock of the card varies with power and temperature, and the rates with it. With
its prediction layer (section 6) Qwen 4 generates 14 to 19 tokens/s, depending
on the text.

`et-llama info` reports whether a model and its context fit the card:

```bash
et-llama info ~/models/Qwen3.5-0.8B-Q8_0.gguf --device 0 --context 8192
```

A model stored in several files is named by the first of them,
`NAME-00001-of-0000M.gguf`, with the others in the same directory.

## 4. A first answer, and a conversation

```bash
et-llama generate ~/models/Qwen3.5-0.8B-Q8_0.gguf --chat \
  --prompt "Why is the sky blue?"
et-llama run ~/models/Qwen3.5-0.8B-Q8_0.gguf
```

`run` reads a message from each line and streams the answer. `/clear` begins a
new conversation and `/bye` ends the programme. Options of frequent use, which
`generate`, `run` and `serve` share:

| Option | Effect |
|---|---|
| `--system "<text>"` | instructions that precede the conversation (`generate`: with `--chat`) |
| `--reasoning off` | answer without the reasoning that Qwen models otherwise write first |
| `--context 16384` | room for a longer conversation (`run` and `serve`: 4096 tokens by default) |
| `--temperature 0.7 --top-p 0.95` | vary the answers, which by default are the most probable text |
| `--tokens 500` | limit the length of an answer |

## 5. The server

```bash
et-llama serve ~/models/Qwen3.5-0.8B-Q8_0.gguf --context 16384
```

The server answers by the API of Ollama at its usual address,
`127.0.0.1:11434`, so that clients of Ollama find it without configuration. An
Ollama server on the same computer must first be stopped, or another address
chosen with `--listen`. The name of the model is that of its file without
`.gguf`. From Python:

```python
import ollama

answer = ollama.chat(
    model="Qwen3.5-0.8B-Q8_0",
    messages=[{"role": "user", "content": "Name three rivers of Norway."}],
    think=False,
)
print(answer.message.content)
```

Tools, structured output (`format`), reasoning and streaming are supported;
embeddings, images and the `/v1` API of OpenAI are not. The context is set by
`--context` when the server starts, and a `num_ctx` in a request is disregarded.

Requests are answered one after another. The state of four conversations is
retained (`--conversations`), so that only the new part of each is evaluated, as
is that of a system prompt that several of them share.

There is no authentication. `--listen 0.0.0.0:11434` lets every computer that
can reach the address use the model, and is suitable for a trusted network only.

## 6. Qwen 4 at full speed

The prediction layer of Qwen 4 is published in a file of its own. It proposes
tokens that the model then verifies several at a time, which raises the rate. The
text can differ from that without the layer where two tokens are nearly equally
probable, since several tokens evaluated together are rounded differently:

```bash
et-llama serve ~/models/Qwen4-35B-A3B-Q4_K_M/Qwen4-35B-A3B-Q4_K_M-00001-of-00003.gguf \
  --prediction-layer ~/models/Qwen4-35B-A3B-MTP/mtp-Qwen4-35B-A3B-Q4_K.gguf \
  --context 16384 --temperature 1.0 --top-k 20 --top-p 0.95
```

The sampling options are those that the model card recommends. The gain is
greatest for source code and other predictable text, and small for prose in
languages other than English.

## 7. Two cards

`--device 0,1` divides the layers of a model between two cards, for a model or a
context that one cannot hold. The division follows from the free memory of each,
or is given by `--layers 21,19`. The cards work in turn, so that the rate is
slightly below that of one card.

## 8. Difficulties

| Symptom | Cause and remedy |
|---|---|
| `/dev/et0_ops` is absent or cannot be opened | The driver is not loaded, or the user lacks permission to open the node. |
| The programme asks for a kernel image | `ET_LLAMA_DECODE_KERNEL` is not set in this shell, or `--kernel` is missing. |
| A launch fails after an update | The kernel image is of another version than the programme: both builds of section 2 are repeated. |
| The model does not fit | `et-llama info` with a smaller `--context`, a smaller quantisation, or a second card. |
| The address is in use | Another server, commonly Ollama, listens on port 11434: it is stopped, or `--listen 127.0.0.1:11435` given. |
| The answer stops in the middle | The context is full, or `--tokens` or the `num_predict` of the request reached: a larger value is given. |
| A client reports that the model is not found | The name in the request differs from that which `GET /api/tags` lists. |
| Transfers time out, in every programme | The card is reset, which discards its memory, once every programme that uses it has ended: `cd ~/Rust/et-rs && cargo run --release -p et-rs --example reset_device`. |

To verify an installation, `--compare` evaluates each token on the card and on
the host and reports how far the two agree:

```bash
et-llama generate ~/models/Qwen3.5-0.8B-Q8_0.gguf --prompt "The capital of France is" \
  --tokens 16 --compare
```
