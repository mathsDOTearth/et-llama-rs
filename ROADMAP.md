# et-llama-rs roadmap

The goal is a local inference programme for large language models, in the
manner of Ollama, running on the Esperanto ET-SoC-1: it should load a GGUF
model, hold a conversation from the command line, and serve an
Ollama-compatible HTTP API.

This document records the plan as of 2027-01-01, with et-rs 0.7.1 and
et-llm 0.13.0. Milestones 0 to 6 are complete. The next
major goal is Qwen 4 (Qwen4-35B-A3B) on the ET-SoC-1, which milestone 7
addresses: it runs at 13.2 tokens/s after a short prompt and 12.5 after one of
2328 tokens, which uses its sparse attention. The plans of the SDK and of the
et-llm crates are in the `ROADMAP.md` of the et-rs repository.

## Version 1

Version 1 is a programme that serves the models already supported to an
ordinary Ollama client, on one card or two, from published crates. The models,
the quantisations, the command line, the server, batches of prompt tokens and
speculative decoding are complete. The last items, with the milestone that
describes each:

- [x] Speculative decoding: proposals withheld when the prediction layer is
      uncertain, and the choice of the default number (milestone 8);
      up to 3 proposals and a threshold of 0.5 measured on aifoundry3 for four
      prompts (2026-12-29).
- [x] A cache and a recurrent state for each conversation (milestone 9);
      verified on aifoundry3 with Qwen3.5 0.8B and Qwen 4 (2026-12-29).
- [x] Tools in the chat template and in the answers (milestone 9).
- [x] A trial with clients written for Ollama, and the corrections they called
      for, of which structured output is the largest (milestone 9, 2026-12-29).
- [x] The corrections of SDK 0.7.1 (roadmap of et-rs), which concern the
      recovery of a long-running server from errors and timeouts. Verified on
      aifoundry3 and published (2026-12-29).
- [x] The comparison with llama.cpp on the same files, Qwen 4 included
      (2027-01-01, with the combined kernel of llama.cpp off).
- [x] A model divided by layers between two cards (milestone 10): verified on
      aifoundry1 with Qwen3.5 0.8B and Qwen 4 (2026-12-29).
- [x] A user guide ([GUIDE.md](GUIDE.md), 2026-12-29).
- [x] et-llm 0.13.0 published (2027-01-01, tag et-llm-v0.13.0), and
      et-llama built against it from crates.io (`et-llm-rs = "0.13"`, the
      `[patch.crates-io]` entries commented out).
- [x] The release of et-llama-rs 1.0.0 (2027-01-01, tag v1.0.0). The guide
      names the tag of et-rs, et-llm-v0.13.0, from which the kernel image is
      built.

Deferred until after version 1: the division of each product between two
cards, P2P DMA, the models and formats under "Not scheduled", tokens per second
per watt, and further reduction of the cycles per token (next section).

## After version 1: faster generation with Qwen 4

The order of work, from the measurements of this project and a survey of
publications (2027-01-01). Gains described as expected are estimates from the
cycles measured in milestones 7 and 8.

- [x] Weight rows spread over the channels and banks of the DRAM. Bits 6 to 9 of
      an address select the channel and bits 10 to 12 the bank, so that row
      groups at a stride of 8 KB begin in the same bank. Measured on aifoundry3
      on 2027-01-01 with the Q4_K_M file of Qwen 4, three interleaved rounds of
      128 tokens, launch cycles per token at a clock of about 782 MHz:

      | Distance between row groups  | Cycles per token  | Weights on the card |
      |------------------------------|-------------------|---------------------|
      | No padding                   | 54.49 M           | 20.75 GB            |
      | Odd number of lines          | 52.73 M (-3.2 %)  | +0.13 GB (0.6 %)    |
      | 16 lines modulo 32           | 53.44 M (-1.9 %)  | +1.44 GB (6.9 %)    |
      | 17 lines modulo 32           | 52.51 M (-3.6 %)  | +1.57 GB (7.6 %)    |

      (The memory is calculated.) All twelve texts are identical. The odd
      number of lines is used: 17 lines modulo 32 gain a further 0.4 % for
      twelve times the additional memory. Between no padding and 17 lines, the
      f16 products gain 16 %, the Q8_0 products 2.3 % and the routed Q4_K
      products 0.9 %. Requires the version of et-llm after 0.13.0.
- [x] Proposals copied from repeated text (`--copy`). Where the latest 12 tokens
      have occurred before in the prompt or the answer, the tokens that
      followed them are proposed, and otherwise those of the prediction layer.
      Measured on aifoundry3 on 2027-01-01 with Qwen 4, one run of each
      setting: a field renamed in a Rust module, prompt of 833 tokens, answer
      of 793 tokens, the same in all six runs.

      | `--copy` | Without the prediction layer | With the prediction layer |
      |----------|------------------------------|---------------------------|
      | 0        | 14.0 tokens/s                | 27.9 tokens/s             |
      | 7        | 36.7 tokens/s                | 41.5 tokens/s             |
      | 15       | 43.4 tokens/s                | 51.1 tokens/s             |

      With 15, 95 to 96 % of the tokens copied are right. This text repeats
      most of its prompt, which favours the method; prose and reasoning are
      expected to gain hardly anything. Published:
      [SAM-Decoding](https://arxiv.org/html/2411.10666v1), and in combination
      with a prediction layer
      [Baseten](https://www.baseten.co/blog/boosting-mtp-acceptance-rates-in-tensorrt-llm/).
- [x] The default of `--copy`, 15 (2027-01-02). Measured on aifoundry3 on
      2027-01-01, one run of each setting, in tokens/s without and with the
      prediction layer; the accepted share is that of the tokens copied:

      | `--copy` | Story         | JSON, one value changed in each record | Source code   |
      |----------|---------------|----------------------------------------|---------------|
      | 0        | 13.6 and 16.2 | 14.0 and 28.1                          | 14.0 and 27.9 |
      | 15       | 14.2 and 16.9 | 22.0 and 32.1 (66 and 65 %)            | 43.4 and 51.1 |
      | 31       | 14.2 and 17.0 | 21.2 and 30.2 (49 and 48 %)            | 48.2 and 58.5 |

      Nothing was copied in the story, whose rates differ by the clock. The texts
      of JSON and source code are the same in every run. The story is the same
      for every `--copy`, but not with and without the prediction layer (492 and
      384 tokens; 476 on the host reference).
- [ ] The cause of this difference. The texts first differ at the 302nd
      generated token, "paper" without the prediction layer and "letter" with
      it (2027-01-02). On the host reference these are the two most probable
      tokens, with a margin of 0.28. That is more than rounding causes
      directly, but less than the differences that follow an exchange of nearly
      tied experts (milestone 7). Such an exchange, caused by the rounding of
      several tokens evaluated together, is consistent with the observation but
      not demonstrated, since the choices of the device are not recorded.
- [x] The loss of accuracy with smaller weight formats, measured on the host on
      2027-01-01 with `llama-perplexity --kl-divergence` of llama.cpp, against
      the Q4_K_M file in use, over 16 passages of 512 tokens each of prose
      (WikiText-2) and of Rust source. Changes of perplexity below about 1 %
      are within the error of the measurement.

      | Matrices converted                              | Bytes saved per token | Prose  | Code   | Same first token |
      |-------------------------------------------------|-----------------------|--------|--------|------------------|
      | Stream mixers, BF16 to Q8_0                     | 0.16 GB               | +0.1 % | -0.2 % | 93 to 95 %       |
      | Output matrix, Q8_0 to Q6_K                     | 0.12 GB               | -0.6 % | +0.3 % | 94 to 95 %       |
      | Both of these                                   | 0.28 GB               | -0.2 % | -0.1 % | 93 to 95 %       |
      | Projections of attention and DeltaNet to Q4_K   | 0.64 GB               | +0.5 % | +1.2 % | 89 to 92 %       |
      | Both of these and the projections               | 0.9 GB                | +0.4 % | +1.1 % | 89 to 92 %       |
      | Shared experts to Q4_K                          | 0.06 GB               | +1.1 % | +0.5 % | 92 to 94 %       |
      | Stream mixers to Q4_K                           | 0.33 GB               | +0.5 % | +2.9 % | 89 %             |
      | All to Q4_K, the output matrix to Q6_K          | 1.15 GB               | +1.7 % | +3.4 % | 86 to 88 %       |

      The stream mixers in Q8_0 and the output matrix in Q6_K cause no
      measurable loss, and require a converted model file but no change to
      the operators.
- [x] The rate of Qwen 4 on the device with these two conversions (2.99 GB per
      token in place of 3.27 GB), from a file converted by the rules in
      `scripts/qwen4-q8_0-mixers.types` (aifoundry3, 2027-01-02, 128 tokens):
      49.7 M cycles per token in place of 52.4 M, and 14.4 tokens/s in place of
      13.7 to 13.8, in the two rounds at a similar clock. The revision of source
      code with the prediction layer and copied text did not gain: 50.9 against
      50.6 tokens/s, as its slightly different text took 80 steps in place of
      76.
- [ ] The rate with the projections in Q4_K as well
      (`scripts/qwen4-q4_k-projections.types`), which costs about 1 % of
      perplexity.

Of less value, and to be considered after these:

- The output matrix read in part for proposals: the rows are grouped, and only
  those of the likely groups are evaluated
  ([FlashHead](https://arxiv.org/html/2603.14591v1), without training). About
  4 % beyond `--draft-vocabulary`, with the text unchanged.
- The number of proposals chosen from the cost of a step
  ([EVICT](https://arxiv.org/html/2605.00342v2),
  [HybridSpec](https://arxiv.org/html/2611.04055)). The step costs of
  milestone 8 place the best threshold between about 0.3 and 0.65, depending on
  the number of proposals, so that the fixed 0.5 leaves little to gain.
- Six experts in place of eight. Two thirds of the experts retain 98.8 % of the
  performance in benchmarks, as a mean of nine models without Qwen 4
  ([2609.25809](https://arxiv.org/pdf/2609.25809); likewise
  [2610.28369](https://arxiv.org/pdf/2610.28369)). The experts take about 17 %
  of the cycles, so that at most about 4 % would be saved, and the text would
  change.

Not to be pursued: proposals from the Gated DeltaNet layers alone, of which 4 %
were accepted with Qwen3.5 0.8B
([2605.01106](https://arxiv.org/html/2605.01106)), and methods that require the
training of a draft model or of its output matrix
([SlimSpec](https://arxiv.org/html/2605.10453v1),
[DynaSpec](https://arxiv.org/html/2510.13847v1)).

## What bounds performance

Generating a token reads every weight once (a sequence of matrix-vector
products), so token generation is bound by DRAM bandwidth, not by compute.
The ET-SoC-1 card provides 128 GB/s nominally and about 34 GB of user DRAM.
The `et-llama info` command computes the resulting nominal ceilings. The rate
measured on aifoundry3 is lower: streaming reads from every Minion saturate at
about 100 bytes per cycle (the et-llm stream probe, and the quantised products
of Qwen2.5 1.5B, which read their weights at 99 bytes per cycle), about
60 GB/s at 600 MHz. The clock is not constant: 600 MHz is the boot frequency,
and the firmware of the card raises and lowers it with power and temperature.
Three runs on Qwen3.5 4B averaged at least 766 to 791 MHz, with fewer bytes per
cycle but about the same bytes per second, so rates in bytes per second are the
ones to compare between runs. For an empty key/value cache:

| Model (GGUF)                  | Weights read per token | Nominal ceiling  | At 60 GB/s       |
|-------------------------------|------------------------|------------------|------------------|
| Qwen2.5 0.5B Instruct Q8_0    | 525 MB                 | 244 tokens/s     | 114 tokens/s     |
| Llama 3.2 1B Instruct Q4_K_M  | 800 MB                 | 160 tokens/s     | 75 tokens/s      |
| Qwen2.5 1.5B Instruct Q4_K_M  | 980 MB                 | 131 tokens/s     | 61 tokens/s      |
| Llama 3.1 8B Instruct Q4_K_M  | 4.62 GB                | 27.7 tokens/s    | 13 tokens/s      |
| Qwen3.5 0.8B Q8_0             | 0.84 GB                | 153 tokens/s     | 72 tokens/s      |
| Qwen3.6 35B-A3B Q4_K_M        | 2.78 GB                | 46 tokens/s      | 22 tokens/s      |
| Qwen4 35B-A3B Q4_K_M          | 3.36 GB                | 38 tokens/s      | 18 tokens/s      |
| Llama 3.1 8B, F16             | about 16 GB            | about 8 tokens/s | about 3.8 tokens/s |
| Llama 3.1 8B, F32             | about 32 GB            | about 4 tokens/s | about 1.9 tokens/s |

At F32 about 2 GB of DRAM would remain for the cache. The figures of the
Qwen3.5, 3.6 and 4 models are computed from the tensor tables of published
GGUF files (2026-12-23: Unsloth for the first, ggml-org for the others) and
have not been measured. They count 8 of 256 experts, the router in f16, and
one read and one write of the recurrent state (126 MB per token in the 35B
models, 38 MB in the 0.8B).

Two consequences follow:

1. Quantised weights, dequantised inside the matrix-vector kernels, are the
   core of the engine rather than a later optimisation.
2. Kernel launch overhead competes with the whole bandwidth budget. A
   synchronous launch on 32 shires costs about 115 us (measured on
   aifoundry3). Unfused, a Llama 3.1 8B forward pass needs about 9 launches
   per layer, or about 290 per token: about 33 ms, against 36 ms for the
   weight traffic at Q4_K_M. Milestone 3 removed this cost: a token is one
   launch, whose phases are separated by a barrier of about 1.5 k cycles.
   What remains is the latency of short phases: a product takes at least
   about 20 k cycles on 1024 workers whatever its size (milestone 4), which
   matters for the hybrid models, whose layers hold more and smaller
   products.

## Performance target: the ET backend of llama.cpp

llama.cpp has a backend for the ET-SoC-1 (`ggml/src/ggml-et`, pull request
[24179](https://github.com/ggml-org/llama.cpp/pull/24179), merged
2026-07-10). This project is to exceed it in both generation and prompt
processing. The figures published in the pull request, in tokens/s, with its
combined kernel (`GGML_ET_UBERKERNEL`, off by default) off and on for
generation, and off for prompts:

| llama.cpp ET backend | Generation, off / on | Prompt, off |
|----------------------|----------------------|-------------|
| Qwen3 0.6B Q8_0      | 11.7 / 20.9          | 68.4        |
| Qwen3.5 0.8B Q8_0    | 10 / 13              | 43.7        |
| Llama 3.2 1B Q8_0    | 17.7 / 27            | 74.1        |
| Qwen3.5 2B Q8_0      | 8.5 / 10.3           | 32.1        |
| Llama 3.2 3B Q8_0    | 8.1 / 11.2           | 27.9        |
| Llama 3 8B Q8_0      | 4.7 / 6.2            | 8           |

| et-llama on aifoundry3 | Generation | Prompt         |
|------------------------|------------|----------------|
| Qwen2.5 0.5B Q8_0      | 82.9       | not batched    |
| Qwen2.5 1.5B Q4_K_M    | 45.9       | not batched    |
| Llama 3.1 8B Q4_K_M    | 12.1       | 12.0 (4121 tokens) |

The two tables share no model and format, and the pull request does not state
the clock of its device. Both programmes were therefore measured on
aifoundry3 (32 shires, boot clock 600 MHz; the clock during each run was not
recorded) with the same GGUF files on 2026-12-23:
llama.cpp b8cf501 by `llama-bench` with a prompt of 128 tokens, 64 generated
tokens and 3 repetitions; et-llama with 64 generated tokens, on Qwen2.5 at
edee223 with a prompt of 4 tokens and on Qwen3.5 at bff18c2 with one of 22.
The prompt rates of et-llama are those of milestone 8 (b258aab), over prompts
of 514 and 529 tokens in batches of 64.
Rates in tokens/s:

| Same file, same device | Generation | Prompt |
|------------------------|------------|--------|
| Qwen2.5 0.5B Q8_0, llama.cpp, combined kernel off | 16.43 | 139.33 |
| Qwen2.5 0.5B Q8_0, et-llama                       | 83.0  | 578.6 |
| Qwen3.5 0.8B Q8_0, llama.cpp, combined kernel off | 9.42  | 98.03  |
| Qwen3.5 0.8B Q8_0, llama.cpp, combined kernel on  | no result | 81.43 |
| Qwen3.5 0.8B Q8_0, et-llama                       | 59.5  | 487.1 |

1. Generation is 5.1 times (Qwen2.5 0.5B) and 6.3 times (Qwen3.5 0.8B) as
   fast as that of llama.cpp with its combined kernel off.
2. Prompt processing is 4.2 times (Qwen2.5 0.5B) and 5.0 times (Qwen3.5
   0.8B) as fast, since the batches of milestone 8; the prompts differ in
   text and length. One token at a time it was slower than that of llama.cpp
   for both models.
3. The prompt rate of llama.cpp on Qwen3.5 0.8B is more than twice the
   published 43.7.
4. A repetition of the llama.cpp measurements on 2026-12-29, with the same
   build, gives 18.49 (generation) and 168.85 (prompt) for Qwen2.5 0.5B, and
   10.58 and 119.91 for Qwen3.5 0.8B, with the combined kernel off; 101.77
   for the prompt of the latter with it on. The clock was not recorded and
   may account for the difference from the first measurements.
5. With the combined kernel on, `llama-bench` printed the prompt rate of
   Qwen3.5 0.8B and then no generation rate, on 2026-12-23 and again on
   2026-12-29. That it hangs there is probable; the cause is unknown.

Qwen 4 (Qwen4-35B-A3B Q4_K_M), measured on 2027-01-01 with the same build of
llama.cpp, a prompt of 128 tokens, 32 generated tokens and one repetition. The
figures of et-llama are those of milestone 7 (generation, without proposals)
and milestone 8 (prompt, in batches of 128); the clock was not recorded for
llama.cpp. Rates in tokens/s:

| Same file, same machine | Generation | Prompt |
|-------------------------|------------|--------|
| llama.cpp, host processor alone (16 hardware threads) | 5.39 | 47.70 |
| llama.cpp, card and host, combined kernel off         | 1.00 | 15.80 |
| et-llama, card                                        | 13.2 | 126.4 |

1. Generation with et-llama is 13 times as fast as that of llama.cpp with the
   card and 2.4 times as fast as that of llama.cpp on the host alone. The
   prompt is evaluated 8.0 and 2.6 times as fast; the prompts differ.
2. The second row does not measure the card alone. At b8cf501 the backend
   multiplies matrices in F32, F16, Q8_0 and Q4_0 only, by its source, and the
   log of the run places 2.2 GiB of the weights on the card and the remainder,
   among them the Q4_K matrices of the experts (16.9 GiB), on the host. Each
   layer therefore passes between the two, which probably explains why this
   configuration is slower than the host alone; the time was not analysed.
3. The host has 31 GiB of memory, of which 26 were available, for a file of
   30.6 GiB. Reading from disk may have slowed either run of llama.cpp; this
   was not observed.
4. A Q8_0 file of the model, whose products the backend would compute on the
   card, exceeds the memory of the card.

- [x] Both programmes measured on aifoundry3 with the same GGUF files, with
      the revision of llama.cpp recorded (2027-01-01), with the combined kernel
      of llama.cpp off. With it on, generation by Qwen3.5 0.8B gives no result
      and the other models were not measured; in the published figures it is
      1.2 to 1.8 times as fast in generation as without.

## Where the code lives

The SDK crates (et-abi, et-rs, et-k-rs) remain independent of all LLM code,
and dependencies run one way only.

| Component | Crate |
|-----------|-------|
| Generic transformer operators: matrix-vector products with quantised weights, RMSNorm, RoPE, SwiGLU, residual addition, key/value-cache append, decode and prefill attention; the decoding step, and programs that run it in one launch | et-llm-rs (host launchers and ABI), et-llm-k-rs (kernels) |
| Operators of the hybrid models (delta-rule recurrence, gated attention, expert routing, hyper-connections) | et-llm-rs and et-llm-k-rs, since several model families share them |
| GGUF loading, tokeniser, host reference, model runtime, sampler, chat templates, generation loop | et-llama-rs, library `et_llama` |
| Command line, HTTP server | et-llama-rs, binary `et-llama` |

A separate inference crate between et-llm-rs and et-llama-rs (considered as
`et-inference-rs`, 2026-12-23) is not planned at present. Its contents would
be the library `et_llama`, which has one consumer, and whose interface
milestones 5 to 7 will change repeatedly; a published crate would turn each
change into a release. The library must therefore remain usable without the
binary, so that it can be split off unchanged once a second programme needs
it or the interface has settled after Qwen 4.

While an operator is developed, the `[patch.crates-io]` section of
`Cargo.toml` points this project at a sibling checkout of et-rs, so that
unpublished et-llm changes can be used before they are released. The same
arrangement works on aifoundry3 when both repositories are cloned side by
side.

f16 data crosses the host/device boundary as `u16` bit patterns, and
quantised blocks as `u8`; both are `DevicePod` already, so no SDK change is
needed for the data types.

## Milestones

### 0. Project and model inspection (done)

- [x] Repository, licence and crate layout.
- [x] GGUF reader (`et_llama::gguf`): versions 2 and 3, all metadata types,
      tensor table, block layouts of the GGML types, validation of offsets
      and extents.
- [x] Hyperparameters (`et_llama::model`), including grouped-query attention
      and tied embeddings; memory footprint and bandwidth ceilings.
- [x] `et-llama info`: model summary and assessment against the device,
      nominal or queried with `--device`.

### 1. Host reference implementation

A forward pass on the CPU in f32 is the test oracle for everything that
follows, and completes the host side before any device work.

- [x] Memory-mapped tensor access (`et_llama::weights`) and conversion of
      F32, F16, BF16 and Q8_0 to f32 (`et_llama::quantisation`). Q4_K and
      Q6_K followed in milestone 4.
- [x] Tokeniser from GGUF metadata (`et_llama::tokeniser`): SentencePiece-style
      (`tokenizer.ggml.model = llama`) and byte-level BPE (`gpt2`, with the
      `qwen2`, `llama-bpe` and `gpt2` pre-tokenisers), special tokens split
      out of the text, end-of-generation tokens.
- [x] Llama-family forward pass (`et_llama::reference`): embedding, RMSNorm,
      RoPE (interleaved for `llama`, halves for `qwen2`; `rope_freqs` factors
      and linear scaling), grouped-query attention, Qwen2 attention biases,
      SwiGLU, tied or separate output projection.
- [x] Greedy decoding; `et-llama generate --cpu` and `et-llama tokenise`.
- [x] Checks against the real models (`tests/models.rs`): known token
      identifiers, exact round trips through byte-level BPE, and coherent
      greedy continuations of TinyStories 260K and Qwen2.5 0.5B. On a 32-core
      host Qwen2.5 0.5B generates about 50 tokens/s.
- [x] Agreement with llama.cpp's greedy output and token sequences on the
      TinyStories model and on Qwen2.5 0.5B, by direct comparison with
      `llama-tokenize` and `llama-simple` (2026-12-18). Token identifiers
      agree on 14 texts (whitespace, digits, contractions, accented and CJK
      text, emoji, special tokens, the empty string) for TinyStories,
      Qwen2.5 0.5B, Llama 3.2 1B and Llama 3.1 8B. Greedy output for
      TinyStories (F32) is identical over 250 tokens. For Qwen2.5 0.5B the
      first 13 tokens agree and the outputs then part at a near tie (logit
      margin 0.05), since llama.cpp's CPU path quantises activations to
      Q8_0; from a shared prefix the next 40 tokens agree again, including
      steps with margins below 0.07.

### 2. First device inference: small model, f16, greedy

Target: Qwen2.5 0.5B or Llama 3.2 1B, with weights converted to f16 at load
time, token-for-token agreement with the host reference. The prompt is first
processed one token at a time through the generation path, which needs no
prefill kernels.

Operators, published in et-llm 0.3.0 (2026-12-18) as one kernel image,
`decode-rs`, whose operator is selected by a code in its arguments:

- [x] f16 matrix-vector product, f32 accumulation, rows distributed over all
      shires in groups of 16; an optional addend gives the residual addition
      and the attention biases without a separate operator.
- [x] RMSNorm and SwiGLU.
- [x] RoPE fused with the key/value-cache append (`ROPE_APPEND`): the query
      is rotated in place, the key rotated into the cache and the value
      copied. The cache is held in f32; an f16 cache was deferred until the
      cache, rather than the weights, dominates the traffic.
- [x] Decode attention: one query position against the cache, with
      grouped-query attention, the query heads of a group sharing each
      key/value block. Splitting a long cache over Minions (the
      publish/combine protocol of et-llm 0.2.0) followed in milestone 4
      (attention split over positions, 2026-12-21).

First measurements on aifoundry3 (32 shires, from the et-llm `decode`
example): a 9728 x 896 product reads its weights at 50 GB/s, but the 896-row
products of Qwen2.5 0.5B occupy only 56 of the 1024 Minions and reach about
7 to 9 GB/s, and the minimum launch costs about 69 us. The estimate for
Qwen2.5 0.5B is about 1.5 M cycles per layer, about 15 tokens/s, with launch
overhead about a quarter of each layer.

The model on the device (`et_llama::device`):

- [x] Weights converted to f16 on the host and uploaded into one region,
      evicted from the device caches once; Q, K and V rows concatenated into
      one product, gate and up likewise; the cache and activations in f32.
- [x] `et-llama generate` on the device, with a per-operator account of device
      cycles; `--compare` evaluates the host reference in lock-step, its
      weights rounded to f16 as on the device
      (`WeightRounding::F16`), and reports the agreement of the logits.
- [x] `tests/device.rs`: Qwen2.5 0.5B on the device against the host
      reference.
- [x] Token-for-token agreement with the f16-rounded reference on
      aifoundry3 (2026-12-18): 48 of 48 greedy choices agree, largest logit
      difference 1e-4 against logits of magnitude up to 25.6. The host
      reference with f16-rounded weights produces the same 48 tokens as with
      exact Q8_0 weights.
- [x] Split-K matrix-vector products (et-llm 0.4.0), so that products with
      too few row groups to occupy the Minions or saturate the DRAM
      bandwidth divide their columns: on aifoundry3 (2026-12-19) 20.3
      tokens/s against 13.8, with 15 of 15 greedy choices in agreement and
      a largest logit difference of 1e-4 (3.3e-5 in `tests/device.rs`).

Measured on aifoundry3 (Qwen2.5 0.5B Q8_0 as f16, 32 shires, short
context): 13.8 tokens/s, 217 launches and 39.1 M device cycles (65 ms) per
token. The device executes operators for 93% of the wall-clock time; the
host round trip between launches is therefore minor, but each launch's
execution includes a fixed cost of roughly 40 k cycles (SWIGLU, the lightest
operator, takes 38 k per launch), about 8 to 9 M cycles (21 to 23%) per
token in all.

| Operator    | Launches per token | Cycles per token | Share | Cycles per launch |
|-------------|--------------------|------------------|-------|-------------------|
| MATVEC_F16  | 96                 | 28.8 M           | 73.9% | 300 k             |
| RMS_NORM    | 48                 | 4.43 M           | 11.3% | 92 k              |
| ROPE_APPEND | 24                 | 2.96 M           | 7.6%  | 123 k             |
| ATTENTION   | 24                 | 1.90 M           | 4.9%  | 79 k              |
| SWIGLU      | 24                 | 0.92 M           | 2.4%  | 38 k              |

The matrix-vector products read 988 MB per token at an average of 20.6 GB/s,
16% of the DDR bandwidth. The down projection (896 x 4864, about 565 k
cycles) alone takes about 35% of the token, and the three products with
896 or 1152 rows together about 52%; split-K is the largest single gain. At
50 GB/s throughout the products would take about 12 M cycles, giving about
22 M cycles (27 tokens/s) per token before any fusion.

With split-K (et-llm 0.4.0, aifoundry3, 2026-12-19): 20.3 tokens/s in
generation and 21.6 in the prompt, 217 launches and 22.5 M device cycles
(37.5 ms) per token. The down projection runs in 16 splits of 304 columns,
the output and QKV projections in 7 splits of 128, and the gate and up
product, which already draws close to the bandwidth, unsplit.

| Operator    | Launches per token | Cycles per token | Share | Cycles per launch |
|-------------|--------------------|------------------|-------|-------------------|
| MATVEC_F16  | 96                 | 12.6 M           | 56.1% | 131 k             |
| RMS_NORM    | 48                 | 4.26 M           | 18.9% | 89 k              |
| ROPE_APPEND | 24                 | 2.84 M           | 12.6% | 118 k             |
| ATTENTION   | 24                 | 1.89 M           | 8.4%  | 79 k              |
| SWIGLU      | 24                 | 0.90 M           | 4.0%  | 38 k              |

The products now average 47 GB/s, close to the 50 GB/s estimate. Launch
cost is the largest remaining loss: the fixed cost of about 40 k cycles per
launch is about 8.7 M cycles (39%) of the device time, and the operators
execute for only 79% of the wall-clock time, leaving about 10 ms per token
of host work and launch round trips (about 7.5 ms before split-K). The
normalisation alone, 896 elements per launch, costs 89 k cycles per launch.
Milestone 3 is therefore the next gain.

### 3. Launch cost and fusion

- [x] Measure the cost of a queued `launch_async` launch as opposed to a
      synchronous one (et-rs `launch_cost` example, aifoundry3, 2026-12-19;
      see below).
- [x] Move the decoding step (the per-layer launch sequence) and the launch
      profile to et-llm-rs, as `et_llm::decoder` and
      `et_llm::decode::LaunchProfile` (et-llm 0.5.0), so that separate
      launches and a persistent kernel share one definition of the sequence.
- [x] A persistent kernel: one launch per token, logits included, its phases
      separated by a device-wide barrier (et-llm 0.5.0, `PROGRAM`, operator
      9, through `Decoder::step` with `DecodeSchedule::Program`; the default
      of `et-llama generate`, with `--launches` for one launch per operator).
      The barrier is in et-llm-k-rs rather than et-k-rs, and is built from
      the shire synchronisation hardware rather than memory: a fast local
      barrier in each shire, credits to collectors on shire 0, a second
      local barrier among the collectors, and credits to release. The
      counter and epoch in L3 first planned timed out intermittently on
      hardware. Verified on aifoundry3, 2026-12-19; see below.
- [x] `RMS_NORM` and `ROPE_APPEND` distributed over every worker rather than
      worker 0 alone, with unchanged results (et-llm 0.5.0, verified on
      aifoundry3, 2026-12-20).
- [ ] ~~Fuse operators: RMSNorm into the following matrix-vector product,
      RoPE and the cache append into the QKV product, SwiGLU into the
      gate/up product.~~ Not pursued: with a phase costing about 1.5 k
      cycles rather than a launch's 58 k or more, fusion would save about 96
      phases, about 0.14 M of 11.4 M cycles per token (about 1%). Fusing
      RMSNorm would not remove its reduction, which every worker of the
      product would still compute; with the halves rotation of Qwen2, the
      two elements of a rotated pair fall in row groups of different
      workers; and SwiGLU is under 1% of the step. The residual addition is
      already fused into the output and down products (milestone 2).

The measurement decided between fusion alone and a persistent kernel, so it
preceded the kernel work.

Measured with the empty `null-rs` kernel on aifoundry3 (2026-12-19, 64-byte
arguments, dependent launches with `BARRIER`):

| Launch | Wall time per launch | Device execution | Remainder |
|--------|----------------------|------------------|-----------|
| Synchronous, 1 shire | 108.3 us | 34.0 k cycles (56.6 us) | 51.8 us |
| Synchronous, 32 shires | 116.5 us | 35.9 k cycles (59.8 us) | 56.7 us |
| Queued, 32 shires, 2 to 32 in flight | 96.5 to 96.8 us | 35.7 k cycles (59.6 us) | 37 us |

- The device's execution of an empty kernel, from dispatch until the
  firmware has gathered every shire's completion, costs 34 k to 36 k cycles
  almost independently of the number of shires: it is firmware messaging,
  not per-shire work.
- Of the synchronous remainder, about 22 k cycles (37 us) is firmware time
  between fetching the command and dispatching it, the `BARRIER` wait
  included, and about 19 us is the host and PCIe round trip.
- Queuing hides only the host round trip, and fully from a depth of 2: about
  20 us of 116.5 us per launch. The firmware turnaround of about 37 us
  between the completion of one kernel and the dispatch of the next remains,
  so a separate launch costs at least about 58 k cycles (97 us). Measured
  directly on the device clock (dispatch at `start_ts + wait_dur`), this gap
  is 22.0 k to 22.4 k cycles at every depth from 2 to 32 over three runs,
  close to the fetch-to-dispatch wait of a synchronous launch on 32 shires
  (22.4 k to 22.9 k cycles).

For Qwen2.5 0.5B the 217 launches per token cost 217 x 116.5 us = 25 ms of
the 49 ms per token, and the operators' own work is about 14.8 M cycles
(24.6 ms). Queued launches would save about 4 ms (about 22 tokens/s); fusing
to about 5 launches per layer about 9 ms more. Only a persistent kernel, one
launch per token whose phases are separated by device-wide barriers,
approaches the 24.6 ms of work: about 26 to 27 ms, or 37 to 38 tokens/s,
if each barrier costs a few thousand cycles. The persistent kernel is
therefore the course for milestone 3, with queued launches as a fallback
only.

Measured with the persistent kernel on aifoundry3 (et-llm 0.5.0, 32 shires,
Qwen2.5 0.5B, f16 weights):

- The barrier costs about 800 cycles (512 on one shire; about 2.6 k when
  values pass through memory between barriers), and a program phase about
  1.3 k to 1.7 k cycles, against at least 58 k cycles for a separate launch.
- One program per token (2026-12-19): 38.6 tokens/s in generation and 45.4
  in the prompt, 16.2 M device cycles per token, against 21.3 and 21.7
  tokens/s and 24.2 M cycles with one launch per operator. The difference
  of 8.0 M cycles is 217 launches at about 37 k cycles each. Both schedules
  give identical logits, and greedy decoding agrees with the host reference
  on 15 of 15 choices.
- With `RMS_NORM` and `ROPE_APPEND` on every worker (2026-12-20): 45.0
  tokens/s in generation and 57.9 in the prompt, 11.4 M cycles per token;
  `RMS_NORM` 22.8 k cycles per phase (from 53 k) and `ROPE_APPEND` 11.9 k
  (from 86 k). The device executes for 97% of the wall-clock time, against
  79% with launches.

| Operator    | Phases per token | Cycles per token | Share | Cycles per phase |
|-------------|------------------|------------------|-------|------------------|
| MATVEC_F16  | 96               | 8.87 M           | 78.5% | 92 k             |
| RMS_NORM    | 48               | 1.09 M           | 9.7%  | 22.8 k           |
| ATTENTION   | 24               | 0.97 M           | 8.6%  | 40 k             |
| ROPE_APPEND | 24               | 0.29 M           | 2.5%  | 11.9 k           |
| SWIGLU      | 24               | 0.08 M           | 0.7%  | 3.4 k            |

Each phase includes the barrier that follows it. The profile averages over
every token evaluated, prompt tokens included, which apply no output
projection.

The matrix-vector products read about 988 MB of f16 weights per token at
close to the measured DRAM ceiling, so the next substantial gain is fewer
bytes per weight (milestone 4). Of the remainder, `RMS_NORM` still costs
about 360 cycles per input line on each worker, probably because every
worker evicts and refetches the same input lines from DRAM; invalidating
device-written activations only as far as L3, or a two-level reduction,
may recover part of it.

### 4. Quantised weights and an 8B model

- [x] Q8_0 matrix-vector product, dequantising in the kernel (et-llm
      0.6.0, published 2026-12-20: `MATVEC_Q8_0`, `pack_q8_0_matrix`; `et-llama
      generate` keeps Q8_0 matrices, with `--f16-weights` for the former
      conversion). On aifoundry3 (2026-12-20, 64 tokens): 55.3 tokens/s
      against 42.4 with f16 weights, 10.20 M against 13.40 M cycles per
      token; 525.1 MB of weights uploaded in 0.30 s against 988.2 MB in
      0.57 s. With `--compare`, 64 of 64 greedy choices agree with the
      host reference; `tests/device.rs` gives a largest logit difference of
      4.0e-5 under both schedules.
- [x] Faster Q8_0 products (et-llm 0.6.0). Before: `MATVEC_Q8_0` took
      6.89 M cycles per token, each worker about 440 cycles per 64-byte
      line against about 335 for f16, since every miss was serialised with
      about 44 instructions of dequantisation. The kernel now loads the
      next four columns, and at the end of a block the next block's scales
      and inputs, into a second register bank before the arithmetic of the
      current ones; 896 x 4864 unsplit takes 340.7 k cycles against
      548.9 k. The split policy now estimates the combining cost of a
      partial sum as 16 columns in either format rather than one column
      block, which divides 896 x 896 and 1152 x 896 Q8_0 into 7 splits of
      128 columns rather than 4 of 224 (52.8 k against 59.2 k, 55.0 k
      against 58.2 k cycles). On aifoundry3 (2026-12-20): 67.8 tokens/s in
      generation and 87.3 in the prompt, 7.45 M cycles per token (from
      10.20 M), of which `MATVEC_Q8_0` 4.92 M (from 6.89 M); 15 of 15
      greedy choices agree with the host reference. `MatrixFormat` and
      `DecodeOperator` are `#[non_exhaustive]` from the same release, so
      that Q4_K, Q6_K and later operators can be added in minor releases.
      The profile now gives `RMS_NORM` 1.07 M cycles per token (14.6%,
      22.3 k per phase) and `ATTENTION` 0.96 M (13.1%), the largest costs
      after the products.
- [x] Q4_K and Q6_K (the formats of Q4_K_M files), in et-llm 0.7.0
      (published 2026-12-22): `MATVEC_Q4_K` and `MATVEC_Q6_K` use the GGUF
      super-blocks as stored, rearranged by `pack_q4_k_matrix` and
      `pack_q6_k_matrix`; on aifoundry3 (2026-12-20) both run at the DRAM
      ceiling (4096 x 4096 in 145 k and 177 k cycles, about 89 and 104
      bytes per cycle net of the launch). In et-llama: host conversion of
      both formats, cross-checked against et-llm's element functions; a
      product whose matrices share one quantised format keeps it on the
      device, and a mixed product (in Q4_K_M files often the QKV product,
      whose value matrix is Q6_K in about a third of the layers) is
      converted to f16, the host reference under `--compare` rounding
      exactly those products. On aifoundry3 (2026-12-20, Qwen2.5 1.5B
      Instruct Q4_K_M, 32 shires): 31.0 tokens/s in generation and 37.1 in
      the prompt, 17.43 M cycles per token, against 15.0 tokens/s and
      36.86 M cycles with every matrix converted to f16 (`--f16-weights`);
      1042.0 MB of weights uploaded in 0.65 s (953.3 MB quantised) against
      3087.8 MB in 1.80 s. With `--compare`, 17 of 17 greedy choices agree
      with the host reference (largest logit difference 2e-4);
      `tests/device.rs` gives 3.2e-5 under both schedules.

      | Operator    | Phases per token | Cycles per token | Share | Bytes per cycle |
      |-------------|------------------|------------------|-------|-----------------|
      | MATVEC_Q4_K | 84               | 8.98 M           | 52.0% | 82              |
      | MATVEC_Q6_K | 15               | 2.47 M           | 14.3% | 141             |
      | RMS_NORM    | 57               | 2.24 M           | 13.0% |                 |
      | ATTENTION   | 28               | 2.13 M           | 12.3% |                 |
      | MATVEC_F16  | 14               | 1.01 M           | 5.8%  | 88              |
      | ROPE_APPEND | 28               | 0.35 M           | 2.0%  |                 |
      | SWIGLU      | 28               | 0.10 M           | 0.6%  |                 |

      The bytes per cycle are those of the weights each product reads. The
      14 `MATVEC_F16` phases are the QKV products of the layers whose value
      matrix is Q6_K (layers 0 to 3, 5, 8, ..., 23 and 25 to 27): 89 MB of
      f16 where Q4_K and Q6_K would hold 26 MB. Separate quantised products,
      or one phase over row ranges of differing formats, would save at most
      about 0.7 M cycles per token (4%). `MATVEC_Q6_K` is dominated by the
      tied output matrix (151936 x 1536, 191 MB in one phase), which streams
      at 141 bytes per cycle (an overestimate, the output matrix being
      counted on every step: the per-phase record of 2026-12-22 gives 114
      for the output matrix and 95 for the Q6_K products); the smaller `MATVEC_Q4_K` phases (1.3 to
      15.5 MB) reach 82. In the decode example, too, Q4_K moves fewer bytes
      per cycle than Q6_K of the same shape (8960 x 1536: about 81 against
      96 net of the launch) while evaluating more weights per cycle, which
      suggests that `MATVEC_Q4_K` is limited by its instructions rather
      than by DRAM. `RMS_NORM` costs 39 k cycles per phase against 22.8 k at
      width 896, in proportion to the width (about 400 cycles per input
      line), consistent with every worker reading the whole residual stream
      for its sum of squares, one miss at a time; a two-level reduction
      would bound it by a few lines per worker and one further barrier.
      Later measurements qualified the inference about `MATVEC_Q4_K`: the
      instruction count mattered (the shorter value step below), but the
      et-llm stream probe (2026-12-22) showed that each Minion's misses are
      serialised, about 0.3 bytes per cycle per stream, and that an L2
      prefetch doubles the rate of one stream; hence the rolling prefetch
      below.

      Subsequent changes on aifoundry3 (2026-12-21, same model and prompt,
      16 tokens): whole row groups in et-llm (the last, partial round of a
      product split, the others whole) gave 34.1 tokens/s and 15.67 M
      cycles per token; the cooperative RMS normalisation 38.1 tokens/s and
      13.82 M; attention split over positions 40.4 tokens/s and 13.39 M.
      Keeping the query, key and value matrices in their own formats (the
      mixed layers run a Q4_K product for Q and K and a Q6_K one for V in
      place of one f16 product) gave 41.5 tokens/s and 12.97 M cycles per
      token, with 980.1 MB of weights uploaded (979.5 MB quantised) against
      1042.0 MB; `tests/device.rs` gives 2.4e-5 under both schedules
      (2.6e-5 before), with the same continuation. The mixed layers' two
      phases cost 23.1 k (Q4_K, 1792 x 1536, 1.55 MB) and 22.7 k cycles
      (Q6_K, 256 x 1536, 0.32 MB) against 73.4 k for the f16 product: the
      small value product costs as much as the larger one, its time being
      the latency of a phase rather than its bytes.

      | Operator    | Phases per token | Cycles per token | Share |
      |-------------|------------------|------------------|-------|
      | MATVEC_Q4_K | 98               | 7.56 M           | 59.0% |
      | MATVEC_Q6_K | 29               | 2.77 M           | 21.6% |
      | ATTENTION   | 28               | 1.57 M           | 12.2% |
      | RMS_NORM    | 57               | 0.46 M           | 3.6%  |
      | ROPE_APPEND | 28               | 0.37 M           | 2.8%  |
      | SWIGLU      | 28               | 0.09 M           | 0.7%  |

      A shorter Q4_K value step in et-llm (72 instructions per 64-byte
      entry against 80: one shift per byte for both nibbles, isolated by
      FANDI.PI) gave 42.3 tokens/s and 12.73 M cycles per token;
      `MATVEC_Q4_K` 7.33 M (58.3%) against 7.56 M, the other operators
      within 1% of the previous run. `tests/device.rs` gives the same
      continuation and 2.4e-5, its 28 positions under the program schedule
      costing 371.8 M cycles against 378.5 M.

      A rolling L2 prefetch of the weights in the matrix-vector products
      (et-llm 0.7.0: each worker requests its lines by PrefetchVA a set lead
      ahead of its loads; `--prefetch-lead`, default 512 bytes) gave 42.8
      tokens/s and 12.56 M cycles per token against 12.74 M without it
      (2026-12-22); leads of 256 and 1024 bytes were within 0.1%, and 2048
      bytes slower (12.89 M). The same prefetch of the keys and values in
      attention (`--attention-prefetch-lead`, default 512 bytes, also the
      launcher's default) reduced `ATTENTION` from 1.56 M to 0.82 M cycles
      per token, and gave 45.9 tokens/s and 11.72 M cycles per token against
      43.0 tokens/s and 12.46 M without it in the same session. The
      continuation is the same at every lead.

      | Operator    | Phases per token | Cycles per token | Share |
      |-------------|------------------|------------------|-------|
      | MATVEC_Q4_K | 98               | 7.11 M           | 61.5% |
      | MATVEC_Q6_K | 29               | 2.77 M           | 23.9% |
      | ATTENTION   | 28               | 0.82 M           | 7.1%  |
      | RMS_NORM    | 57               | 0.46 M           | 3.9%  |
      | ROPE_APPEND | 28               | 0.32 M           | 2.8%  |
      | SWIGLU      | 28               | 0.09 M           | 0.8%  |

      The two quantised products read 979.5 MB per token in 9.88 M cycles,
      about 99 bytes per cycle: the measured streaming ceiling. The other
      operators and the barriers take about 1.84 M cycles; were they free,
      a token would take about 9.9 M cycles, about 61 tokens/s at 600 MHz,
      so this model runs at about 75% of the practical bound of the device.
      Further gains on it are of a few per cent each, and the remaining
      items of this milestone take precedence.
- [x] et-llm 0.7.0 published (2026-12-22, tag et-llm-v0.7.0), and
      et-llama built against it from crates.io (`et-llm-rs = "0.7"`, the
      `[patch.crates-io]` entries commented out).
- [x] Qwen2.5 0.5B Q8_0 measured again, since 67.8 tokens/s was measured
      before the cooperative RMS normalisation, the attention split and the
      prefetches. On aifoundry3 (2026-12-22, et-llm 0.7.0 sources, the
      haiku prompt, 32 shires, default leads of 512 bytes): 82.9 tokens/s
      in generation and 104.0 in the prompt, 6.13 M cycles per token,
      against 67.8, 87.3 and 7.45 M with et-llm 0.6.0. With `--compare`,
      15 of 15 greedy choices agree with the host reference (largest logit
      difference 1e-4); `tests/device.rs` gives 2.9e-5 under both
      schedules, and 4.0e-5 with f16 weights.

      | Operator    | Phases per token | Cycles per token | Share | et-llm 0.6.0 |
      |-------------|------------------|------------------|-------|--------------|
      | MATVEC_Q8_0 | 96               | 4.86 M           | 81.0% | 4.92 M       |
      | ATTENTION   | 24               | 0.42 M           | 7.0%  | 0.96 M       |
      | RMS_NORM    | 48               | 0.36 M           | 6.1%  | 1.07 M       |
      | ROPE_APPEND | 24               | 0.28 M           | 4.7%  |              |
      | SWIGLU      | 24               | 0.07 M           | 1.2%  |              |

      The leads chosen on Qwen2.5 1.5B suit this model too. For the
      weights, leads of 0, 256, 512 and 1024 bytes give 6.32 M, 6.17 M,
      6.13 M and 6.16 M cycles per token (`MATVEC_Q8_0` 5.05 M without
      prefetch, 4.86 M at 512); for the keys and values, 0, 512 and 1024
      bytes give 6.44 M, 6.13 M and 6.13 M (`ATTENTION` 0.74 M without
      prefetch, 0.42 M at 512). The products read 524.8 MB per token in
      4.86 M cycles, about 108 bytes per cycle: above the 99 of the Q4_K_M
      products of Qwen2.5 1.5B and the 103 at which the stream probe
      peaked. Bytes per cycle at the Minion clock depend on that clock,
      which appears to vary between runs, so the difference may be partly
      one of clock rather than of memory traffic. The other operators and
      the barriers take about 1.27 M cycles; were they free, a token would
      take 4.86 M cycles, about 123 tokens/s at 600 MHz.
- [x] Llama 3.1 8B Q4_K_M, measured against its ceiling: 27.7 tokens/s
      nominally, about 13 tokens/s at the measured streaming rate. No
      change was needed: the model runs as downloaded (bartowski's
      Meta-Llama-3.1-8B-Instruct-Q4_K_M.gguf), with the frequency factors
      of `rope_freqs.weight` and the untied Q6_K output matrix. On
      aifoundry3 (2026-12-22, et-llm 0.7.0, the haiku prompt in the Llama 3
      chat template, 32 shires, default leads of 512 bytes): 12.1 tokens/s
      in generation and 13.2 in the prompt, 47.36 M cycles per token (12.7
      tokens/s at 600 MHz); 4617.5 MB of weights uploaded in 2.99 s. With
      `--compare`, 27 of 27 greedy choices agree with the host reference
      (largest logit difference below 5e-5), and the 26 generated tokens
      are those of llama.cpp's `llama-simple` (CPU, 12.6 tokens/s in its
      evaluation on the development host).

      | Operator    | Phases per token | Cycles per token | Share | Weights | Bytes per cycle |
      |-------------|------------------|------------------|-------|---------|-----------------|
      | MATVEC_Q4_K | 112              | 34.71 M          | 73.6% | 3360 MB | 97              |
      | MATVEC_Q6_K | 33               | 10.06 M          | 21.3% | 1090 MB | 108             |
      | ATTENTION   | 32               | 1.02 M           | 2.2%  |         |                 |
      | RMS_NORM    | 65               | 0.74 M           | 1.6%  |         |                 |
      | ROPE_APPEND | 32               | 0.49 M           | 1.0%  |         |                 |
      | SWIGLU      | 32               | 0.14 M           | 0.3%  |         |                 |

      The products take 94.9% of the cycles, so the model runs at about
      93% of the bound of 13 tokens/s by wall-clock time. The profile
      averages over the 44 evaluated tokens, of which only 27 (the last of
      the prompt and the 26 generated) compute logits, so the 431 MB output
      projection counts 0.61 times per token: the products read 4450 MB per
      evaluated token at 99.6 bytes per cycle, and the Q6_K products (the
      output matrix, and the down and value matrices of 16 layers) 1090 MB
      at 108. (First recorded here as 1257 MB at 125 bytes per cycle, with
      the output projection counted in every step; corrected with the
      per-phase record below.) The weight prefetch makes little difference at these sizes:
      leads of 0, 512, 1024 and 2048 bytes give 46.67 M, 46.79 M, 46.07 M
      and 46.41 M cycles per token (single runs of 15 evaluated tokens,
      12.2-12.3 tokens/s in each), Q4_K being fastest at 1024 (33.79 M
      against 34.67 M without prefetch) and Q6_K without prefetch (9.46 M
      against 9.58-9.75 M).
- [x] Q4_K product rate, measured in isolation (2026-12-22). In Llama 3.1
      8B the Q4_K products read 97 bytes per cycle against 125 for Q6_K
      (corrected to 108 by the per-phase record below).
      The decode example timed the 8B shapes in both formats, each a
      single launch with its weights evicted (median of three, lead 0,
      launcher split policy):

      | Shape         | Q4_K cycles | B/cycle | Q6_K cycles | B/cycle |
      |---------------|-------------|---------|-------------|---------|
      | 4096 x 4096   | 127.9k      | 73.8    | 173.6k      | 79.3    |
      | 1024 x 4096   | 72.4k       | 32.6    | 81.6k       | 42.1    |
      | 28672 x 4096  | 765.9k      | 86.2    | 1053.6k     | 91.4    |
      | 4096 x 14336  | 461.1k      | 71.6    | 561.8k      | 85.7    |

      Shape for shape, Q6_K moves 6 to 20% more bytes per cycle on the
      large products (not the 29% of the profile), and Q4_K completes the
      same weights in 0.73 to 0.89 of the Q6_K cycles, so the Q4_K kernel
      is close to the bandwidth bound except on the down projection
      (14336 columns), where it is 14 to 17% below Q6_K. The profile's gap
      is not reproduced by any one shape; the remainder lies in the mix of
      shapes (the 431 MB output projection, one phase of 8016 row groups,
      is not timed here) or in effects within the program. Single launches
      carry a floor of about 60k cycles (256 x 1536 Q4_K: 63.8k cycles for
      0.22 MB), which dominates the smaller shapes and prevents a
      comparison of absolute rates with the profile.

      The split policy is within 3.3% of the best swept width on every
      8B shape (4096 x 14336 Q4_K: 4 splits of 3584, 460.2k cycles,
      against 7 of 2048, 445.5k; about 0.24M cycles per token over 16
      phases). A prefetch lead per format is not warranted: at the 8B
      shapes a lead costs 1 to 13% (1 to 9% at 512 bytes) in seven of
      the eight products, and only the Q4_K down projection gains (0.974
      at 512 bytes); the et-llama sweep agrees (leads 0 to 2048 within
      1.6%). The default of 512 bytes stays, for the gains of the 0.5B and
      1.5B shapes.
- [x] Per-phase cycles of the program (2026-12-22). The program keeps a
      second record, one entry per phase index (et-llm `ProgramArgs::
      phase_record`), and `--phase-profile` reports it by operator and
      matrix shape. The record costs nothing measurable: the barrier probe
      finds one phase per entry, the entries summing to the operator
      record, and programs of 1, 16 and 256 phases within -1960 to +1627
      cycles of their time without it. Llama 3.1 8B Q4_K_M on aifoundry3
      (the haiku prompt, default leads of 512 bytes, 47.28 M cycles per
      token, 12.2 tokens/s in generation):

      | Product          | Format | Shape          | Phases per token | Cycles per phase | Cycles per token | Share | B/cycle |
      |------------------|--------|----------------|------------------|------------------|------------------|-------|---------|
      | q, k             | Q4_K   | 5120 x 4096    | 16               | 135.3k           | 2.16 M           | 4.6%  | 87.2    |
      | v                | Q6_K   | 1024 x 4096    | 16               | 43.8k            | 0.70 M           | 1.5%  | 78.5    |
      | q, k, v          | Q4_K   | 6144 x 4096    | 16               | 156.0k           | 2.50 M           | 5.3%  | 90.7    |
      | o                | Q4_K   | 4096 x 4096    | 32               | 99.0k            | 3.17 M           | 6.7%  | 95.3    |
      | gate, up         | Q4_K   | 28672 x 4096   | 32               | 677.6k           | 21.68 M          | 46.1% | 97.5    |
      | down             | Q4_K   | 4096 x 14336   | 16               | 315.4k           | 5.05 M           | 10.7% | 104.7   |
      | down             | Q6_K   | 4096 x 14336   | 16               | 445.7k           | 7.13 M           | 15.2% | 108.1   |
      | output           | Q6_K   | 128256 x 4096  | 0.61             | 3709.2k          | 2.28 M           | 4.8%  | 116.2   |

      The gap between the formats was largely an artefact of accounting:
      with the output projection counted on the 27 of 44 steps that run
      it, Q6_K reads 108 bytes per cycle against 97.2 for Q4_K (11%, not
      29%). The remainder is the mix of shapes. The one shape that both
      formats run in the program, the down projection, reads 104.7 (Q4_K)
      and 108.1 (Q6_K) bytes per cycle, 3% apart. Q6_K also holds the
      largest product (the output projection, 116.2), and Q4_K the
      smaller ones (QKV and o, 87 to 95). The Q4_K kernel therefore needs
      no format-specific work. A generated token takes 47.28 - 2.28 +
      3.71 = 48.72 M cycles, 12.3 tokens/s at 600 MHz, in agreement with
      the 12.2 measured.

      Every product runs faster in the program than in the decode example
      (gate and up 677.6k against 765.9k cycles, o 99.0k against 127.9k,
      down 315.4k against 461.1k in Q4_K and 445.7k against 561.8k in
      Q6_K). The launch floor (about 38-42k cycles in the barrier probe)
      accounts for part of the difference. The rest, 50 to 105k cycles on
      the down projections, is not explained by the lead of 512 bytes,
      which gains 2.6% on the Q4_K down projection in isolation. For
      absolute rates the phase record is the reference, not the decode
      example.

      The remaining product cycles lie mostly in the gate and up
      projection (46% of the token at 97.5 bytes per cycle). At the 116.2
      bytes per cycle of the output projection it would take 18.2 M
      rather than 21.7 M cycles per token. The smaller products (QKV, v
      and o: 772 MB in 8.5 M cycles) would take 6.6 M. Whether the larger
      phase reaches the higher rate because of its length, its 8016 row
      groups or its split is not yet known.

      Qwen2.5 1.5B Instruct Q4_K_M, under the same conditions (11.81 M
      cycles per token, 45.6 tokens/s in generation):

      | Product          | Format | Shape          | Phases per token | Cycles per phase | Cycles per token | Share | B/cycle |
      |------------------|--------|----------------|------------------|------------------|------------------|-------|---------|
      | q, k             | Q4_K   | 1792 x 1536    | 14               | 23.9k            | 0.33 M           | 2.9%  | 64.8    |
      | v                | Q6_K   | 256 x 1536     | 14               | 21.1k            | 0.30 M           | 2.5%  | 15.3    |
      | q, k, v          | Q4_K   | 2048 x 1536    | 14               | 23.7k            | 0.33 M           | 2.9%  | 74.5    |
      | o                | Q4_K   | 1536 x 1536    | 28               | 20.4k            | 0.57 M           | 4.9%  | 65.0    |
      | gate, up         | Q4_K   | 17920 x 1536   | 28               | 169.2k           | 4.74 M           | 40.8% | 91.5    |
      | down             | Q4_K   | 1536 x 8960    | 14               | 83.0k            | 1.16 M           | 10.0% | 93.3    |
      | down             | Q6_K   | 1536 x 8960    | 14               | 114.2k           | 1.60 M           | 13.8% | 98.8    |
      | output           | Q6_K   | 151936 x 1536  | 0.53             | 1683.4k          | 0.89 M           | 7.7%  | 113.7   |

      The figure of 141 bytes per cycle for the Q6_K products of this model
      (above) is confirmed as an overestimate of the same kind: the output
      projection runs on 17 of 32 steps, and the Q6_K products read 264 MB
      per evaluated token at 94.8 bytes per cycle, against 625.6 MB at 87.6
      for Q4_K. The down projection, again the one shape common to both
      formats, reads 93.3 (Q4_K) and 98.8 (Q6_K), 6% apart. A generated
      token takes 11.81 - 0.89 + 1.68 = 12.60 M cycles (47.6 tokens/s at
      600 MHz).

      Two patterns hold in both models. First, the gate and up projection
      is the largest cost (41 to 46%) and reads well below the output
      projection (91.5 against 113.7, 97.5 against 116.2) although both are
      long phases. A difference of distribution is the likely cause: at 16
      rows per row group the gate and up projection has 1120 (1.5B) or 1792
      (8B) row groups, 1.1 or 1.75 per worker, against 9.3 and 7.8 per
      worker for the output projection, so its last, partial round of
      split row groups weighs far more. This is a hypothesis for a split
      sweep of that phase to test. Second, the phases of the attention
      products in 1.5B take 20 to 24k cycles whatever their size (the 0.32
      MB value product 21.1k, the 1.3 MB o product 20.4k, the 1.8 MB QKV
      product 23.7k), a floor of a phase on 1024 workers; together they take 1.53 M cycles per token
      (13%) for 88 MB. Merging the value product into the QKV phase (one
      phase over row ranges of differing formats) would remove 14 phases,
      at most about 0.25 M cycles per token (2%) in 1.5B and less in 8B,
      where the value phase is 43.8k cycles.
- [x] Split width of the gate and up projection in the program
      (2026-12-22). et-llm gained `MatvecSplitPolicy::LastRound` (the full
      rounds of row groups whole, those of the last round split at a given
      width, in as many rounds of items as they need) and split policies
      per shape, and et-llama `--matvec-split <rows>x<cols>=<split>`. The
      decode example checks the new layout (28672 x 1024 in Q4_K and Q6_K,
      1024 whole row groups and 768 in 4 splits: pass). Single runs on
      aifoundry3 with `--phase-profile` and the haiku prompt, each
      generating the same 26 (8B) or 16 (1.5B) tokens:

      | Model | Shape         | Split               | Cycles per phase | B/cycle | Cycles per token |
      |-------|---------------|---------------------|------------------|---------|------------------|
      | 8B    | 28672 x 4096  | auto (unsplit)      | 677.9k           | 97.4    | 47.28 M          |
      | 8B    | 28672 x 4096  | last:1024           | 670.9k           | 98.5    | 47.29 M          |
      | 8B    | 28672 x 4096  | last:2048           | 676.2k           | 97.7    | 47.32 M          |
      | 8B    | 28672 x 4096  | 2 splits of 2048    | 663.9k           | 99.5    | 46.96 M          |
      | 1.5B  | 17920 x 1536  | auto (last:256)     | 169.3k           | 91.5    | 11.81 M          |
      | 1.5B  | 17920 x 1536  | unsplit             | 220.0k           | 70.4    | 13.23 M          |
      | 1.5B  | 17920 x 1536  | last:512            | 181.0k           | 85.5    | 12.14 M          |
      | 1.5B  | 17920 x 1536  | last:768            | 189.8k           | 81.6    | 12.39 M          |

      The hypothesis of the per-phase item is refuted for 8B. Balancing
      the 1792 row groups exactly (one whole and three quarters per
      worker, `last:1024`) gains 1.0%, not the 14% that the imbalance of
      the unsplit product (two row groups on 768 workers, one on the other
      256) would cost were each worker's time its own. The 768 streams of
      the second round already draw close to the saturated DRAM rate, as
      `MATVEC_SATURATION_GROUPS` assumes, so the idle workers cost little.
      The best split, two of 2048 columns over every row group, gains 2.1%
      on the phase (0.33 M cycles, 0.7%, per token), against an 11% loss
      in the decode example (869.4k against 782.0k), so the default is not
      changed on a single run. The gate and up projection of 8B thus runs
      at the rate of about 1024 streams of its layout, and the 116 bytes
      per cycle of the output projection come from another property of
      that phase (its format, or its 7.8 row groups per worker), still to
      be identified.

      In 1.5B the 96 row groups of the second round are far from
      saturating the DRAM, and the finest split is best: the policy's
      choice (6 splits of 256 columns, the Q4_K granularity) beats 3 and 2
      splits and is 1.42 M cycles per token faster than unsplit. The
      remaining loss is the imbalance at that granularity: 576 workers
      take 1 + 1/6 row groups against a mean of 1.094, about 6.6% (11k
      cycles) of the phase, which matches the 13k cycles by which the
      phase exceeds 20k cycles plus its bytes at 113.7 bytes per cycle.
      Splits below one Q4_K super-block of 256 columns would be needed to
      recover it, at most about 0.3 M cycles per token (2.5%).
- [x] Rotary frequency factors checked at long context (2026-12-22).
      Agreement with llama.cpp at 44 positions did not test the factors of
      `rope_freqs.weight`, which scale only the low-frequency pairs, whose
      angles remain small at such positions. The factors of Llama 3.1 8B
      agree with the Llama 3 formula (factor 8, low 1, high 4, original
      context 8192) to within 1.9e-7; 35 of the 64 pairs (29 to 63) are
      scaled. The test `llama31_rotary_frequency_factors` (with
      `ET_LLAMA_LLAMA31_8B`) checks each inverse frequency against the
      formula, and against the unscaled values under
      `ReferenceModel::with_rope_frequency_factors(false)`. The largest
      change of angle that the factors make is 0.039 rad at position 44,
      0.889 rad at 1000 (7 pairs above 0.5 rad), 3.557 rad at 4000 (15
      pairs) and 7.115 rad at 8000 (18 pairs).

      `scripts/long_context_prompt.py` writes a retrieval prompt in the
      Llama 3 chat template: 480 lockers, each holding an object of a
      colour drawn by a fixed linear congruential generator, and a question
      about lockers 3, 241 and 478. Its 4095 tokens are identical in
      et-llama and `llama-tokenize`. Greedy decoding of Llama 3.1 8B
      Q4_K_M:

      | Run                                  | Prompt (4095 tokens)      | Generation         | Output                    |
      |--------------------------------------|---------------------------|--------------------|---------------------------|
      | `llama-simple` (cray, CPU)           | 45.85 s (89.3 tokens/s)   | 9.46 tokens/s      | reference, 26 tokens      |
      | et-llama `--cpu` (cray)              | 1125.60 s (3.6 tokens/s)  | 3.1 tokens/s       | identical                 |
      | et-llama, device (aifoundry3)        | 371.81 s (11.0 tokens/s)  | 8.8 tokens/s       | identical                 |
      | device, `--ignore-rope-factors`      | 371.8 s (11.0 tokens/s)   | 8.8 tokens/s       | differs (token 198)       |

      The reference output, "Locker 3: one white fishing rod.", "Locker
      241: one green notebook." and "Locker 478: one purple padlock.",
      separated by blank lines (token 271) and followed by the end of turn,
      is correct. Without the factors the three answers remain correct but
      the greedy choice of the separators becomes a single newline (token
      198), so the comparison is sensitive to the factors at this length
      and the factors of et-llama (host and device, whose RoPE table is
      derived from the same inverse frequencies) are those of llama.cpp.
      The new option `--ignore-rope-factors` of `generate` performs the
      ablation.

      The device run gives the first long-context profile (54.28 M cycles
      per token over the 4121 steps, against 47.36 M with the haiku
      prompt; 4619.5 MB of weights, 1086.3 MB of f32 key/value cache):

      | Phase          | Cycles per token | Share |
      |----------------|------------------|-------|
      | MATVEC_Q4_K    | 35.40 M          | 65.5% |
      | ATTENTION      | 9.44 M           | 17.5% |
      | MATVEC_Q6_K    | 7.86 M           | 14.5% |
      | RMS_NORM       | 0.74 M           | 1.4%  |
      | ROPE_APPEND    | 0.49 M           | 0.9%  |
      | SWIGLU         | 0.14 M           | 0.3%  |

      With the haiku prompt attention takes 1.02 M cycles and the Q6_K
      products 10.06 M; the Q6_K total is lower here because the output
      projection runs on 27 of the 4121 steps. Attention becomes the second cost: at a mean position
      of about 2060 it reads 2060 x 262,144 = 540 MB of key/value cache per
      token, about 57 bytes per cycle against about 100 for the
      matrix-vector products, and its cost grows linearly with position
      (about 19 M cycles per token at 4100 positions at the same rate).
- [x] Long-context attention. At 4095 positions attention takes 17.5% of
      the cycles of a token at about 57 bytes per cycle (above). Two
      independent gains: an f16 key/value cache (the default of llama.cpp)
      halves the bytes read and the 262,144 bytes per position of 8B,
      requiring f16 loads in the attention operator of et-llm and an f16
      append in `ROPE_APPEND`; and a rate closer to that of the
      matrix-vector products, for which the split over positions and the
      prefetch lead would be re-measured at long context. A prompt-progress
      report on standard error would make long prompt evaluations visible.
      The f16 cache is implemented (et-llm 0.9.0:
      `KvCacheFormat::F16`; `--kv-cache f16`, the reference rounding each
      key after RoPE and each value as the device does, with subnormal
      results flushed) and verified on hardware (2026-12-22). Llama 3.1 8B
      Q4_K_M, the retrieval prompt of 4121 tokens, 26 generated, lead 512:

      | cache | cache MB | cycles/token | attention    | prompt tok/s | generation tok/s |
      |-------|----------|--------------|--------------|--------------|------------------|
      | f32   | 1090.5   | 54.82 M      | 9.55 M 17.5% | 10.9         | 8.8              |
      | f16   | 545.3    | 51.23 M      | 5.82 M 11.4% | 11.7         | 9.8              |
      | f16, value tiles and value prefetch with the output | 545.3 | 49.71 M | 4.40 M 8.9% | 12.0 | 10.5 |

      Both give the same correct answer. Attention takes 0.61 of its f32
      cycles (the decode example's 32:8 d128, 4000 of 4096: 0.62), but its
      rate falls from about 57 to about 47 bytes per cycle (averaged over
      the 2074 positions of a mean token), so the f16 operator is no longer
      bound by DRAM alone; lead 512 remains the best of 0, 512, 1024 and
      2048 in the decode example. With `--compare` the 8B agrees in 24 of
      24 greedy choices (largest logit difference 0.0020), and the device
      test (Qwen2.5 0.5B Q8_0) passes with a tolerance of 0.03 (1.2e-2
      measured against 2.9e-5 with f32: host and device round values near
      an f16 rounding boundary differently). f16 is the default of
      `et-llama generate` (as in llama.cpp); `--kv-cache f32` keeps the
      f32 cache.

      The rate of the f16 operator was then raised in et-llm (0.9.0,
      2026-12-22). The value loop accumulates four output
      lines per pass over the positions, so each value line is loaded once
      per item rather than once per output line it holds (twice for an
      f16 line); only the first query head of each group issues the L2
      prefetch (`AttentionPrefetchScope::FirstHead`); and the value rows
      are prefetched ahead of the value loop rather than during the scores
      (`AttentionValuePrefetch::WithOutput`), so that a long context does
      not request every value line of a shire before the first is used.
      In the decode example (32:8 d128, 4000 of 4096, f16, lead 512) the
      attention takes 324.6 k cycles against 437.5 k with the settings of
      0.8.0 (0.74). In et-llama (third row above) it takes 0.76 of its
      former cycles, about 62 bytes per cycle against about 47, with the
      same answer. Measuring the split over positions again at long context
      is deferred, since the attention of Qwen 4 reads at most about 2048
      positions per token; the prompt-progress report moves to milestone 5.
- [x] et-llm 0.9.0 published (2026-12-23, tag et-llm-v0.9.0), and
      et-llama built against it from crates.io (`et-llm-rs = "0.9"`, the
      `[patch.crates-io]` entries commented out).
### 5. Hybrid layers on a small dense model: Qwen3.5

Qwen3.5 0.8B and 4B have the layer pattern of Qwen 4 (three Gated DeltaNet
layers, then one gated-attention layer) with a dense feed-forward network
and an ordinary residual stream. They therefore prove the new layer types
apart from expert routing, on files that download and compare quickly. This
replaces the former plan of proving conventional attention first on dense
Qwen3 and Qwen3-30B-A3B, neither of which has a layer type of Qwen 4 beyond
the query and key norms and the routing. Operators: et-llm 0.10.0.

- [x] Host: architecture `qwen35`; layer kinds per layer rather than one
      kind per model (`ssm.*`, `full_attention_interval`,
      `rope.dimension_count`); the `qwen35` pre-tokeniser, whose words
      include combining marks (`\p{M}`). The interleaved three-section RoPE
      of these models reduces to ordinary RoPE for text, where the
      three positions are equal. Image input is out of scope.
- [x] Host reference of the Gated DeltaNet layer: one product for the
      queries, keys, values and output gate; a causal depthwise convolution
      of kernel 4 over Q, K and V, then SiLU; L2 normalisation of each
      query and key head; the recurrence below; RMSNorm of each output
      head, multiplied by SiLU of the gate; and the output product. For
      each value head, with state S (128 x 128, f32), alpha and beta one
      product each, b a learned bias and a a learned rate:

      ```text
      S      <- exp(-exp(a) * softplus(alpha + b)) * S
      delta   = sigmoid(beta) * (v - S^T k)
      S      <- S + k delta^T
      output  = S^T q / sqrt(128)
      ```

- [x] Host reference of the gated attention: query and key norms before
      RoPE, RoPE on 64 of 256 dimensions, and the attention output
      multiplied by the sigmoid of a gate, which the GGUF file interleaves
      with the queries by head.
- [x] Agreement of the host reference with llama.cpp (b8cf501, CPU) on
      Qwen3.5 0.8B Q8_0 (2026-12-23). The tokens of 15 texts, among them
      combining marks, Devanagari, Arabic and Thai, are identical. llama.cpp
      rounds the input of each Q8_0 product to 8 bits, which the reference
      and the device do not; the weights were therefore expanded to F32,
      which leaves their values unchanged and removes that rounding. Over
      616 positions of five texts, the longest of 534 tokens:

      | compared                                | rms logit difference | largest | same greedy choice |
      |-----------------------------------------|----------------------|---------|--------------------|
      | reference, llama.cpp with F32 weights   | 0.0004 to 0.0006     | 0.010   | 616 of 616         |
      | reference, llama.cpp with Q8_0 weights  | 0.05 to 0.11         | 1.11    | 609 of 616         |
      | llama.cpp, Q8_0 against F32 weights     | 0.05 to 0.11         | 1.11    | 609 of 616         |

      The reference thus differs from llama.cpp on the Q8_0 file by as much
      as llama.cpp differs from itself, and greedy texts of 64 tokens may
      diverge (4 of 8 prompts did), at choices between nearly equal logits.
      The files of newer converters, which merge the gate with the queries,
      keys and values (`attn_qkv_gate`) and alpha with beta
      (`ssm_beta_alpha_cat`), are not read yet.
- [x] Device operators: the short convolution with its state, and the
      delta-rule recurrence, whose heads and state rows divide evenly over the
      workers; the sigmoid gate on the attention output. Verified by the
      `decode` example on aifoundry3 (2026-12-23), with one and two value
      heads per key head; published in et-llm 0.10.0. The query and key
      norms and RoPE on part of a head exist since et-llm 0.6.0.
- [x] A decoding step whose layers differ in kind: `Decoder` takes one of
      several token mixers per layer, and later of several feed-forward
      networks and residual streams (milestones 6 and 7). `DeviceModel` places
      both kinds of layer: the projections of a mixer that share a format form
      one product, for which the queries and gates that `attn_q` interleaves
      by head are separated. A token of Qwen3.5 0.8B has 254 phases, against
      218 for Qwen2.5 0.5B.
- [x] Reset of the recurrent state: position zero begins a new sequence
      without clearing it (checked by `tests/device.rs` on aifoundry3).
      Unlike a key/value cache the state cannot be truncated
      to an earlier position, so that returning to a shared prefix requires
      a saved copy (milestone 9).
- [x] `et-llama info` for recurrent layers.
- [x] Prompt-progress report on standard error, every 10 s, with the rate and
      the estimated time remaining; and the lower bound on the mean Minion
      clock in place of a share of the time at the boot frequency. Run on
      aifoundry3 (2026-12-24) with Qwen3.5 4B and a prompt of 251 tokens:
      one report at 10 s, the prompt at 16.0 tokens/s, generation at 13.8
      tokens/s, and a clock of at least 791 MHz.
- [x] Agreement of the device with the reference on Qwen3.5 0.8B Q8_0
      (`tests/device.rs`, aifoundry3, 2026-12-23): the same continuation
      under both schedules, over 45 positions. The largest logit difference
      is 1.9e-5 with an f32 cache, 2.9e-5 with f16 weights and 1.1e-3 with
      an f16 cache. Generation runs at 59.5 tokens/s. In a second run, with
      `--phase-profile` (57.8 tokens/s, 10.19M phase cycles per token),
      79% of the cycles are matrix-vector products, 8.2% the delta rule,
      5.5% RMSNorm and 2.9% attention; the two largest products per layer
      read 89 and 95 bytes per cycle and the output projection 102, at
      the measured DRAM ceiling.
- [x] Agreement of the host reference with llama.cpp (b8cf501, CPU) on
      Qwen3.5 4B Q8_0 (2026-12-24, the ggml-org file), which has two value
      heads per key head, as has Qwen 4 (the 0.8B has one). Q8_0 files need
      no new weight format; the Q4_K_M files of Unsloth also use Q5_K. The
      file states the kind of each layer (`attention.recurrent_layers`),
      which takes precedence over the interval, as in llama.cpp. Over 312
      positions of five texts, the longest of 230 tokens, with the method
      used for the 0.8B:

      | compared                                | rms logit difference, by text | largest | same greedy choice |
      |-----------------------------------------|-------------------------------|---------|--------------------|
      | reference, llama.cpp with F32 weights   | 0.0002 to 0.0014              | 0.084   | 312 of 312         |
      | reference, llama.cpp with Q8_0 weights  | 0.04 to 0.16                  | 10.1    | 304 of 312         |
      | llama.cpp, Q8_0 against F32 weights     | 0.04 to 0.16                  | 10.1    | 304 of 312         |

- [x] Agreement of the device with the reference on Qwen3.5 4B Q8_0
      (`tests/device.rs`, aifoundry3, 2026-12-24): the same continuation
      under both schedules, over 45 positions. The largest logit difference
      is 3.1e-5 with an f32 cache, 2.8e-5 with f16 weights and 5.5e-4 with
      an f16 cache. Generation runs at 13.8 tokens/s and the prompt at 15.7
      (22 tokens, whose logits are computed for the last alone), with 338
      phases and 53.7M cycles per token. Of the phase cycles, 92% are
      matrix-vector products, 3.7% the delta rule, 1.9% RMSNorm and 0.8%
      attention. The products read 77 to 90 bytes per cycle, fewer than
      those of the 0.8B, at a higher clock: the cycles of the launches
      exceed 600 MHz times the elapsed time by 28% and 31% in the two runs,
      so the clock averaged at least 766 and 789 MHz. At 13.8 tokens/s the
      weights alone are read at 62 GB/s.
- [x] et-llm 0.10.0 published (2026-12-24, tag et-llm-v0.10.0), and
      et-llama built against it from crates.io (`et-llm-rs = "0.10"`, the
      `[patch.crates-io]` entries commented out).

### 6. Mixture of experts: Qwen3.6-35B-A3B

The dimensions of Qwen 4 with an ordinary residual stream: 40 layers, width
2048, 256 experts of intermediate size 512, of which 8 are chosen per token,
and one shared expert. Only routing is new after milestone 5. The ggml-org
Q4_K_M file (20.5 GB) uses Q4_K, Q8_0 and F32 alone, which the device
already handles; those of Unsloth would add Q5_K. Operators: et-llm 0.11.0.

- [x] Router: the product (256 x 2048), selection of the 8 largest logits
      and the softmax over them (equal to that over all experts,
      renormalised), on the device, so that no phase of the program waits
      for the host. Operator of et-llm, within tolerance on aifoundry3
      (2026-12-26).
- [x] Routed products: the gate and up, then the down products of the
      chosen experts, one phase each. The matrices of the experts are packed
      at a fixed stride, and the kernel derives their addresses from the
      routing at run time; the shapes are constant, so the division of work
      is not affected. The outputs are combined with the routing weights.
      Within tolerance on aifoundry3 (2026-12-26).
- [x] The shared expert, scaled by the sigmoid of its own gate. Within
      tolerance on aifoundry3 (2026-12-26).
- [x] Host: architecture `qwen35moe` and a reference that evaluates the
      chosen experts from the mapped file, without conversion of the whole
      model (2026-12-26). Over 35 positions of the complete model its logits
      differ by at most 2.2e-5 from those of llama.cpp given the same
      weights expanded to F32. On the file as stored llama.cpp also rounds
      activations to 8 bits; its logits then depart from its own F32
      evaluation by 8.9% (median relative rms), and from the reference by as
      much. The most probable token is the same at all 35 positions in all
      three evaluations, as are two greedy continuations of 60 tokens. The
      reference generates 8.0 tokens/s on the development host.
- [x] Upload of 20.2 GB from the mapped file, without a second packed copy
      in host memory: the experts are packed and written in transfers of at
      most 64 MB. The aifoundry3 host has 31 GB of memory, of which 26 GB
      are available. On aifoundry3 the upload takes 12.0 s, 1.7 GB/s, after an
      earlier run had read the file (2026-12-26). The development host packs
      5.8 GB/s, so packing is not the limit.
- [x] `et-llama info` for experts.
- [x] Agreement of the device with the host reference
      (`qwen36_device_agrees_with_reference`, with an f32 cache), on
      aifoundry3 (2026-12-26): over 45 positions the logits differ by at most
      2.4e-5, equally with one launch per token and one per operator, and the
      smallest routing margin is 1.1e-4.
- [x] The rate: 17.4 tokens/s in generation and 20.0 over a prompt of 16
      tokens, which needs the output projection only once, against the
      ceiling of 22 (2026-12-26, f16 cache, clock at least 759 MHz). The
      profile follows below.
- [x] The hazard of comparing mixtures: a difference of rounding can change
      the choice between experts of nearly equal logit. Over the 1800
      selections of the test sequence the smallest margin is 1.1e-4 with an
      f32 cache and 1.4e-5 with an f16 cache. Perturbations of the host
      reference that reproduce the difference of the device from it for
      Qwen3.5 0.8B changed no expert in three runs with an f32 cache, and one
      expert in two of three runs with an f16 cache, which moved a logit by
      0.52 and no greedy choice (2026-12-26).
- [x] et-llm 0.11.0 published (2026-12-26, tag et-llm-v0.11.0), and
      et-llama built against it from crates.io (`et-llm-rs = "0.11"`, the
      `[patch.crates-io]` entries commented out).

The phase cycles per token, averaged over the 16 tokens of the prompt and 25
generated tokens (581 phases, 41.1 M cycles), divide as follows. Bytes per
cycle are those of the weights alone.

| Phases                                       | Per token | Share | Bytes per cycle |
|----------------------------------------------|-----------|-------|-----------------|
| Input projections of Gated DeltaNet (Q8_0)   | 10.03 M   | 24.4% | 80              |
| Routed products (Q4_K)                       | 9.48 M    | 23.1% | 60              |
| Output projections of the mixers (Q8_0)      | 4.55 M    | 11.1% | 78              |
| Output projection of the model (Q8_0)        | 3.85 M    | 9.4%  | 89              |
| Input projections of attention (Q8_0)        | 2.65 M    | 6.5%  | 76              |
| Delta rule                                   | 2.62 M    | 6.4%  |                 |
| Products of the shared expert (Q8_0)         | 2.38 M    | 5.8%  | 56              |
| Selection of the experts                     | 1.57 M    | 3.8%  |                 |
| RMS norms                                    | 1.13 M    | 2.8%  |                 |
| Router and shared gate (f16)                 | 1.01 M    | 2.5%  | 44              |
| Remainder                                    | 1.78 M    | 4.3%  |                 |

The small products and the routed ones fall furthest below the 100 bytes per
cycle of streaming, as the latency of short phases predicts. The gate and up
products of the shared expert could join the routed ones in a phase only if
one phase could mix formats, since the former are Q8_0 and the latter Q4_K.

### 7. Qwen 4: Qwen4-35B-A3B

The first open-weight Qwen 4 model (December 2026). 40 layers, in ten
repeats of three Gated DeltaNet layers followed by one Qwen Sparse Attention
layer, each followed by a mixture of 256 experts (8 routed and 1 shared,
intermediate size 512); hidden size 2048, vocabulary 248,320. 35B parameters
with 3B active per token, plus a 20B n-gram embedding and a 2B multi-token
prediction module. In llama.cpp the architecture is `qwen4exp`, whose source
(`src/models/qwen4exp.cpp`) serves as the reference. Operators: et-llm
0.12.0.

Beyond milestones 5 and 6:

- [x] Host: architecture `qwen4exp` and a reference that evaluates every
      item below, sparse attention included (2026-12-26). Over 75 positions
      of the complete model its logits differ by at most 8.7e-5 from those of
      llama.cpp given the same weights expanded to F32 (relative rms 3.3e-6),
      and the most probable token is the same at each. The number of attended
      tokens was lowered from 2048 to 16 in both programs, so that the choice
      of blocks takes effect from the twentieth token; the text contains an
      end-of-document token, which cuts the n-grams. On the file as stored
      llama.cpp also rounds activations to 8 bits, and departs from its own
      F32 evaluation by 13.7% (median relative rms), and in the most probable
      token at 4 of the 75 positions; it is therefore no yardstick for the
      device. The reference generates 6.4 tokens/s on the development host.
      The device refused the architecture until the connection described
      next.
- [x] The connection of the items below to the device, up to 2048 tokens of
      context, verified on aifoundry3 (8cb4f06, 2026-12-26). In a
      sequence of 45 positions, of which the last 24 were compared, the logits
      differ from those of the host reference by at most 2.2e-5, under both
      schedules, with the same greedy choice at each. The
      smallest margin by which an expert was chosen was 5.2e-6. A
      longer sequence is compared under the indexer below. The device holds
      20.77 GB of weights, 20.36 GB of them as stored, and 69 MB of recurrent
      state. A token takes 940 operators.
- [x] The residual stream of 4 branches (hyper-connections). Before each
      mixer and each feed-forward network, the branches are normalised
      (RMSNorm of each) and gated by a bottleneck of rank 256 (down product,
      SiLU, up product, sigmoid), and their mean is the input of the block.
      The output of the block is added to branch s with weight
      `2 sigmoid(w_s)`, w being 4 further rows of the down product. The same
      mixer, without w, replaces the output norm. The down product has 260
      rows, so it is padded to the 16-row groups of the packed formats. These
      products read about 520 MB per token in the ggml-org file.
      The operators and the decoder of et-llm-rs provide it (0.12.0),
      verified on hardware on 2026-12-26, and are connected
      here. In the complete model the 81 mixers take 12.5 M cycles per token
      (22%), where their traffic alone would take about 5 M at 100 bytes per
      cycle: their products read at 45 to 66 bytes per cycle.
- [x] BF16 matrices re-encoded as F16 on upload, since the device products
      do not read BF16: the products of the feed-forward and output mixers, the
      projections of the indexer and `ssm_beta_alpha`. Every value of at least
      2^-14 in magnitude is represented exactly; the smaller ones (below 0.8%
      of any of these matrices) are flushed to zero by the device, a relative
      RMS error of at most 1e-4. The kernel of the n-gram convolution, also
      BF16, would incur 1e-3 and is expanded to F32 (32 K values).
- [x] The Gated DeltaNet output gate is a sigmoid rather than SiLU.
- [x] The n-gram embedding, which enters at the second layer (index 1): 16
      rows of 128 values, chosen by a 64-bit hash of the last two and three
      tokens, then a key and a value product, a gate for each branch and a
      dilated causal convolution with its own state. The table (11.5 GB,
      IQ4_NL) stays in the mapped file on the host, which reads 1152 bytes
      and sends 2048 f32 values to the device per token. Beside the 20.8 GB
      of device weights it would leave less than 2 GB for the caches. The
      injection was verified on hardware as an operator sequence of
      et-llm-rs on 2026-12-26, and is connected here.
- [x] Sparse attention, first as dense attention, which is exact while no
      more than 512 complete blocks of 4 positions exist (2048 tokens);
      longer contexts require the next item.
- [x] The indexer: keys averaged over blocks of 4 positions, normalised and
      rotated; the score of a block, the sum over 4 query heads of the
      positive parts of the products; the 512 best blocks and the incomplete
      last block; and attention over the selected positions. Required for
      practical use, since the model reasons at length before answering.
      Implemented in et-llm-rs (0.12.0), connected here and
      run on aifoundry3 (018c6ce, 2026-12-28). The indexer is placed on the
      device only when the context exceeds the 2051 tokens of which attention
      reads every one, so that shorter contexts keep their 940 operators.
      The device test lowers the number of blocks from 512 to 4, so that the
      choice takes effect from the twentieth token; the smallest difference
      between the score of a block chosen and that of one left out is then
      2.4e-3 on the host, and the logits of the device differ from those of the
      host by at most 1.4e-5.
      With the 512 blocks of the model and an f32 cache, a prompt of 2328 tokens
      and 16 more gave the same greedy choice at each of the 16 positions
      compared, but logits that differ by up to 1.25 (largest magnitude 26.2).
      The smallest margin between a chosen and an unchosen expert was 4.8e-7,
      and between blocks 2.9e-5. The host reference was therefore compared with
      itself over the same prompt, the normalised input of each layer perturbed
      by relative noise. The largest difference stays below 6e-5 until an
      expert is exchanged for another of nearly equal router logit. With
      noise of 1e-7 this first happens at position 1537, and differences then
      reach 2.4, with 572 exchanges of experts and 168 of blocks by the end;
      with noise of 1e-6 it happens at position 1844 only, and they reach 0.48.
      The most probable token is the same at all 2328 positions in both. The
      difference of the device is thus of the size that rounding alone
      produces. That it arises in this way on the device is inferred, since
      the choices of the device were not recorded.
      With an f16 cache the same prompt runs at 14.7 tokens/s and generation
      after it at 12.5 (53.3 M cycles per token at a mean clock of at least
      780 MHz); the indexer takes 0.34 M of these cycles and the attentions
      1.24 M.
- [x] Tokeniser: the `qwen35` splitting expression, with a word that is
      itself a token taken whole before any merge (`qwen4`; 2026-12-26). The
      tokens equal those of llama.cpp for source code, documentation, chat
      markup, several scripts and the 102,309 words of the vocabulary. In
      20,000 random code points three places differ, each after a hieroglyph
      that Unicode 16 added and that the tables of llama.cpp lack.
- [x] Sampler of milestone 9 (temperature 1.0, top-p 0.95 and top-k 20 are
      recommended by the model card), and the chat template with its
      reasoning levels (2026-12-28). Neither depends on the device.
- [x] GGUF files in several parts (`split.count`), in which form the model is
      published: the first part is named, and the others are found beside it
      (2026-12-26).
- [x] The rate against the ceiling of 18 tokens/s: 13.2 tokens/s in
      generation and 15.2 on a prompt of 22 tokens (2026-12-26; 56.3 M cycles
      per token at a mean clock of at least 771 MHz). The division of the
      cycles follows below.
- [ ] The power of the device measured on aifoundry3, for tokens per second
      per watt.

The weights read per token of the ggml-org Q4_K_M file divide as follows.

| Weights                                  | Per token |
|------------------------------------------|-----------|
| Routed experts (8 of 256, Q4_K)          | 0.57 GB   |
| Everything else in the layers (mostly Q8_0) | 2.17 GB |
| Output projection (Q8_0)                 | 0.54 GB   |
| Total                                    | 3.27 GB   |

The experts are thus a sixth of the traffic. Were the remaining Q8_0 and
BF16 matrices held in Q4_K, and the output projection in Q6_K, the total
would be about 2.0 GB and the ceiling about 28 tokens/s; the loss of accuracy
would have to be assessed first. A second loss to expect is latency: of the
order of 9 products per layer at a floor of about 20 k cycles are 7 M cycles
per token, against about 34 M for the traffic. Merging small products into
one phase will therefore matter more than in the Llama family.

The first run on the device divides its 55.7 M phase cycles per token as
follows.

| Phases                                         | Cycles | Share | Bytes per cycle |
|------------------------------------------------|--------|-------|-----------------|
| Stream mixers (81)                             | 12.5 M | 22%   | 45 to 66        |
| Input projections of the Gated DeltaNet layers | 10.5 M | 19%   | 77              |
| Routed experts                                 | 9.9 M  | 18%   | 51 to 61        |
| Output projections of the mixers of tokens     | 4.6 M  | 8%    | 77              |
| Output projection of the model                 | 4.6 M  | 8%    | 89              |
| Everything else                                | 13.6 M | 24%   |                 |

The model reads 3.27 GB in 56.3 M cycles, 58 bytes per cycle on average. The
distance from the ceiling is thus largely the lower rate of the smaller
products, as expected above.

The multi-token prediction module was omitted here (milestone 8 has it), as is
image input.

### 8. Prompt processing

A prompt is evaluated one token at a time, at 12 tokens/s for Llama 3.1 8B
(4121 tokens in 341 s) and at no more than about 18 for Qwen 4. Evaluating a
batch of tokens reads each weight once for the batch. This follows the first
correct run of Qwen 4, since it changes the rate and not the result, but the
operators of milestones 5 to 7 should take the number of tokens as an
argument from the outset, with one the only value supported at first.

- [x] Matrix-matrix products on the tensor unit, with the quantised weights
      converted once per batch. The operator is in et-llm (unreleased,
      `DecodeLauncher::matmul`), for up to 128 tokens and every weight format;
      it uses TensorFMA32 rather than FMA16A32 or IMA8A32, which keeps the
      activations in f32. On aifoundry3 (2026-12-28, et-rs 3e848d3) the
      products for 32 tokens take 10.1 to 19.5 times fewer cycles per token
      than the matrix-vector products; the roadmap of et-rs has the figures.
- [x] Evaluation of a prompt in batches (`DeviceModel::evaluate_batch`,
      `--prompt-batch`, 32 tokens by default until 2026-12-29 and 128 since).
      The products of the model and SwiGLU were at first computed for the
      batch, the other operators once per token. A batch ends where the state is to be
      saved. Small models of the structure of Qwen3.5, Qwen3.6 and Qwen 4 with
      pseudo-random weights agree with the host reference in the emulator of
      the SDK, in batches of 1, 3, 5 and 16 tokens and after the restoration of
      a saved state, on one shire and on two (feature `emu`,
      `device::tests::emulator`). On aifoundry3 (2026-12-28, 306353a with et-rs
      02ff89e) the device tests pass for Qwen2.5 0.5B, Qwen3.5 0.8B, Qwen3.6
      and Qwen 4, and the first 2500 bytes of LICENSE are evaluated, with the
      same 16 tokens generated for every batch length, at (tokens/s):

      | Model             | Prompt | 1     | 16    | 32    | 64    |
      |-------------------|--------|-------|-------|-------|-------|
      | Qwen2.5 0.5B Q8_0 | 514    | 100.5 | 341.9 | 379.0 | 398.5 |
      | Qwen3.5 0.8B Q8_0 | 529    | 76.2  | 261.1 | 287.0 | 306.1 |
      | Qwen 4 Q4_K_M     | 529    | 14.4  | -     | 42.8  | 44.5  |

      The ET backend of llama.cpp evaluates prompts of the first two at 139.3
      and 98.0 tokens/s (llama-bench, another prompt). At 32 tokens the
      operators that still run once per token dominate, as shares of all phase
      cycles, which include 15 steps of generation: attention 38 % and
      ROPE_APPEND 20 % for Qwen2.5; the delta rule 30 %, attention 13 % and
      RMS_NORM 11 % for Qwen3.5; the routed experts 31 %, the delta rule 13 %,
      STREAM_NORM 10 % and the router 8 % for Qwen 4. The matrix-matrix
      products take 25, 22 and 16 %.
- [x] Attention of a batch with a causal offset: new queries appended after an
      existing cache (`seq_q < seq_kv`), for multi-turn conversations and
      chunked prompts (`ATTENTION_BATCH` of et-llm, unreleased, 2026-12-28).
      Each token attends to the positions up to its own, and the attentions of
      a batch are one phase; before, they took one phase per token. The
      emulator tests above pass with it, as do the device tests on aifoundry3
      (2026-12-28, c9daeb6 with et-rs 85f4e88). The phase cycles are per token
      and include 15 steps of generation; the clock differs between runs:

      | Model             | Batch | Tokens/s | Phase cycles | Before |
      |-------------------|-------|----------|--------------|--------|
      | Qwen2.5 0.5B Q8_0 | 64    | 984.7    | 0.79 M       | 1.53 M |
      | Qwen2.5 0.5B Q8_0 | 128   | 1333.3   | 0.85 M       | -      |
      | Qwen3.5 0.8B Q8_0 | 64    | 726.2    | 1.43 M       | 1.73 M |
      | Qwen3.5 0.8B Q8_0 | 128   | 680.7    | 1.17 M       | -      |
      | Qwen 4 Q4_K_M     | 64    | 93.8     | 8.32 M       | 8.71 M |
      | Qwen 4 Q4_K_M     | 128   | 126.4    | 7.61 M       | 8.03 M |

      With e7d6c8c and et-rs 9431c0d (2026-12-28) the rates at 64 and 128
      tokens are 949.0 and 1337.3 for Qwen2.5, 616.5 and 664.6 for Qwen3.5 (at
      a clock of about 640 MHz), and 97.5 and 128.7 for Qwen 4, whose phase
      cycles are 8.03 and 7.56 M.
- [x] The recurrence of Gated DeltaNet over a batch, sequential in its state,
      and the normalisations, rotation, router, stream operators, short
      convolution and gates, each in one phase for all the tokens of a batch
      (`BatchOperator` of et-llm, unreleased, 2026-12-28). The emulator tests
      above pass with them, as do the device tests on aifoundry3 (2026-12-28,
      b258aab with et-rs 9e2cb52), where the same prompts are evaluated at
      (tokens/s):

      | Model             | 1     | 32    | 64    |
      |-------------------|-------|-------|-------|
      | Qwen2.5 0.5B Q8_0 | 102.0 | 504.8 | 578.6 |
      | Qwen3.5 0.8B Q8_0 | 77.3  | 438.9 | 487.1 |
      | Qwen 4 Q4_K_M     | 14.4  | 69.2  | 74.1  |

      At 32 tokens the largest shares of the phase cycles are now attention
      (43 %) and the matrix-matrix products (29 %) for Qwen2.5; those products
      (32 %), attention (20 %) and the delta rule (19 %) for Qwen3.5; and the
      routed experts (49 %) and the matrix-matrix products (24 %) for Qwen 4.
- [x] The products of routed experts over a batch, grouped by expert
      (`ROUTED_MATMUL` of et-llm, unreleased, 2026-12-28): the weights of an
      expert are read once for all the tokens that select it. The gain depends
      on how many tokens share an expert. Measured with the host reference of
      Qwen 4 on a prose prompt of 392 tokens and a code prompt of 272, as the
      mean over the 40 layers, each token selecting 8 of 256 experts:

      | Tokens in a batch | Distinct experts | Uses of each |
      |-------------------|------------------|--------------|
      | 8                 | 32               | 2.0          |
      | 16                | 47               | 2.7          |
      | 32                | 69               | 3.7          |
      | 64                | 96               | 5.3          |
      | 128               | 121 to 130       | 8.2          |

      Independent uniform selection would give 1.6 uses at 32 tokens. The
      emulator tests above pass with the operator, as do the device tests on
      aifoundry3 (2026-12-28, 44b8d90 with et-rs b6f8c07). Qwen 4 evaluates the
      same prompt, with the same 16 tokens generated for every batch length,
      as follows; the phase cycles are per token:

      | Tokens in a batch | Tokens/s | Phase cycles | ROUTED_MATMUL | MATMUL | ATTENTION |
      |-------------------|----------|--------------|---------------|--------|-----------|
      | 1                 | 14.5     | -            | -             | -      | -         |
      | 32                | 92.4     | 9.92 M       | 3.12 M        | 3.01 M | 0.64 M    |
      | 64                | 106.1    | 8.71 M       | 2.53 M        | 2.51 M | 0.63 M    |
      | 128               | 116.4    | 8.03 M       | 2.18 M        | 2.24 M | 0.63 M    |

      The clock of the device varies between runs (706 to 786 MHz in these), so
      that cycles and not rates compare the versions: in the same session
      Qwen2.5 took 1.53 M phase cycles per token at 64 tokens, 1.58 M before,
      although its rate was 529.6 tokens/s after 578.6.
- [x] Speculative decoding with the multi-token prediction layer of Qwen 4
      (`--prediction-layer`, `--draft`; 2026-12-28), which verifies several
      tokens in one such batch and is the one means of exceeding the bandwidth
      ceilings above.
      - The layer is one attention layer with experts, distributed as a file of
        its own (`mtp-Qwen4-35B-A3B-Q4_K.gguf`, 1.58 GB). It evaluates a token
        from its embedding and the residual of the model for the token before,
        and predicts the token after it; a further proposal takes the residual
        of the layer itself.
      - The model evaluates the next token and the proposals in one step and
        computes the logits after each. The sampler chooses from these logits
        for as long as its choices are the tokens proposed, so that the text is
        that generated without proposals, sampled or not. The remaining tokens
        are withdrawn: the caches are written again, and the updates of the
        recurrent state are deferred until their tokens are certain.
      - Share of the proposals accepted, with greedy choices on the host
        reference (94 steps of each text), up to and including the first,
        second and third: 74, 51 and 26 % for prose, 98, 93 and 79 % for code (of 94
        drafts each).
      - The emulator tests compare proposals, trials, withdrawals and saved
        states with the host reference. The device tests do not load the layer.
      - Measured on aifoundry3 (2026-12-28, e7d6c8c with et-rs 9431c0d) over 128
        generated tokens of Qwen 4 Q4_K_M. The text is the same for every number
        of proposals, and with one proposal 16 of 16 choices agree with the host
        reference (largest logit difference 0.0007). The cycles are those of the
        launches less an estimate of those of the prompt:

        | Text  | Proposals | Tokens/s | Accepted | Steps | Cycles per token | Cycles per step |
        |-------|-----------|----------|----------|-------|------------------|-----------------|
        | prose | 0         | 13.0     | -        | 127   | 55.2 M           | 55.2 M          |
        | prose | 1         | 14.5     | 70.3 %   | 75    | 47.2 M           | 79.9 M          |
        | prose | 2         | 14.9     | 57.6 %   | 59    | 47.0 M           | 101.1 M         |
        | prose | 3         | 13.4     | 41.2 %   | 57    | 51.4 M           | 114.6 M         |
        | code  | 0         | 13.3     | -        | 127   | 56.0 M           | 56.0 M          |
        | code  | 1         | 16.5     | 89.6 %   | 67    | 45.2 M           | 85.7 M          |
        | code  | 2         | 17.6     | 79.6 %   | 49    | 40.9 M           | 106.1 M         |
        | code  | 3         | 19.1     | 71.1 %   | 41    | 38.7 M           | 119.9 M         |

      - The gain in cycles is at most 1.18 for prose and 1.45 for code, below
        the 1.4 and 1.55 estimated at one proposal: a step of two tokens costs
        1.4 to 1.5 times one of a single token. Per step of two, the products of
        the routed experts take about twice the cycles of one token, although
        two tokens share some experts; and each proposal reads the output matrix
        (540 MB, about 6 M cycles) once more.
      - Proposals withheld (`--draft-threshold`, 2026-12-29): the proposals of a
        step end before the first for which the product of its probability and of
        those before it, as the layer computes them, is below the threshold. The
        default was chosen from the probabilities and the acceptance of four
        successive proposals at each of 197 positions of eight texts (prose,
        code, answers, JSON, French) on the host reference, and from the cycles
        per step measured above, less 8 M per proposal for the prediction layer
        (an estimate; 6 to 10 M give the same choice). The probabilities are
        slightly too high: of the first proposals given 0.7 to 0.8, 66 % are
        accepted. Estimated cycles per token, as means of the eight texts:

        | Proposals at most | No threshold | 0.4    | 0.5    | 0.6    |
        |-------------------|--------------|--------|--------|--------|
        | 1                 | 47.2 M       | 46.9 M | 46.7 M | 46.9 M |
        | 2                 | 45.9 M       | 44.3 M | 44.1 M | 44.3 M |
        | 3                 | 45.7 M       | 43.3 M | 42.7 M | 42.7 M |
        | 4                 | 47.5 M       | 42.6 M | 42.3 M | 42.0 M |

        The row of 4 assumes 130 M cycles for a step of five tokens. The
        defaults are therefore up to 3 proposals and 0.5, in place of one
        proposal always.
      - Measured on aifoundry3 (2026-12-29, cf4c7cb) with the two prompts of the
        table before, 128 tokens generated. The text is the same for every
        setting. The clock varied between 627 and 758 MHz, so that the cycles of
        the launches, the prompt included, are the measure:

        | At most, threshold | Prose: cycles | Accepted | Tokens/s | Code: cycles | Accepted | Tokens/s |
        |--------------------|---------------|----------|----------|--------------|----------|----------|
        | none               | 7149 M        | -        | 13.1     | 7382 M       | -        | 12.8     |
        | 1, 0               | 6478 M        | 70.3 %   | 15.0     | 5810 M       | 89.6 %   | 15.2     |
        | 3, 0               | 6705 M        | 41.2 %   | 12.0     | 5067 M       | 71.1 %   | 19.0     |
        | 3, 0.5             | 6624 M        | 56.9 %   | 14.6     | 5127 M       | 85.1 %   | 19.4     |
        | 4, 0               | 7167 M        | 33.0 %   | 12.4     | 5407 M       | 57.9 %   | 18.2     |
        | 4, 0.5             | 6670 M        | 54.3 %   | 13.9     | 5225 M       | 77.4 %   | 19.0     |

        On these prompts the threshold changes the cycles of up to 3 proposals
        by 1 % only, less for prose and more for code; up to 4 is slower for
        both. A step of five tokens takes 128 to 132 M cycles, as assumed. The
        default takes 2 % more cycles than one proposal for prose and 12 % fewer
        for code.
      - Measured likewise with two texts of fewer accepted proposals, 200 tokens
        generated, at 708 to 765 MHz:

        | At most, threshold | Story: cycles | Accepted | Tokens/s | French: cycles | Accepted | Tokens/s |
        |--------------------|---------------|----------|----------|----------------|----------|----------|
        | none               | 11343 M       | -        | 13.1     | 11622 M        | -        | 13.4     |
        | 1, 0               | 10758 M       | 60.5 %   | 14.2     | 11779 M        | 45.6 %   | 12.8     |
        | 3, 0               | 11354 M       | 35.4 %   | 12.8     | 13837 M        | 22.8 %   | 10.7     |
        | 3, 0.5             | 10594 M       | 56.6 %   | 14.8     | 11466 M        | 56.3 %   | 13.7     |

        The threshold saves 7 % of the cycles of up to 3 proposals for the story
        and 17 % for French, and the default takes the fewest cycles of the four
        settings for both. For French it is the only setting with proposals
        that takes fewer cycles than none (1 %). The text of each is the same
        for all four settings.
      - Proposals from a part of the vocabulary (`--draft-vocabulary`,
        2026-12-29): the prediction layer computes the logits of the first
        131072 tokens alone, and reads 53 % of the output matrix. The product
        of the whole matrix takes about 6 M of the estimated 8 M cycles of a
        proposal, so that about 2.8 M are to be saved for each. A token beyond
        the part cannot be proposed, which affects the acceptance but not the
        text. Share of the tokens of samples of text whose index lies beyond
        the first N:

        | Sample                | N = 65536 | N = 98304 | N = 131072 |
        |-----------------------|-----------|-----------|------------|
        | English, Rust, Python | 1.2-1.8 % | 0 %       | 0 %        |
        | French                | 14.8 %    | 9.2 %     | 9.2 %      |
        | German                | 18.2 %    | 13.2 %    | 13.2 %     |
        | Chinese               | 56 %      | 30 %      | 2.5 %      |

        The French and German samples are message catalogues. The proposals
        agree with those of the host reference in the emulator tests. On
        aifoundry3 (28d1a08 of et-rs) the story of the table before takes
        9634.6 M cycles with 131072 tokens and 10083.1 M with all 248320,
        4.4 % fewer, or 2.70 M per proposal. The text is the same, and 94 of
        166 proposals are accepted in both.
      - Products of routed experts for 2 to 4 tokens (2026-12-29): a matrix
        named by one token of the batch is computed as a matrix-vector product,
        which takes 0.77 to 0.92 of the cycles of the products (roadmap of
        et-rs). On aifoundry3 (9e5af0f of et-rs, 2027-01-01) the story takes
        9681.6 M cycles, against 9634.6 M before, with the same 94 of 166
        proposals accepted: no gain is measurable in whole texts.

### 9. Application

- [x] Sampler: temperature, top-k, top-p, repetition and presence penalties,
      seed (2026-12-28). The penalties are applied first, then the
      temperature, top-k and top-p, the order of the Transformers library.
- [x] The generation loop moved from the binary to the library, so that the
      command line and the server share it (`generation`, 2026-12-28).
- [x] Chat templates from `tokenizer.chat_template`, rendered with
      `minijinja` (2026-12-28). For the templates of Llama 3.1, Qwen3.5,
      Qwen3.6 and Qwen 4, in 336 combinations of conversation and reasoning
      request, the text equals that of the Python renderer configured as in
      the Transformers library, and the same conversations are rejected.
- [x] Control tokens written within a message encoded as text (2026-12-28),
      which the server requires before it admits messages from others.
      User-defined tokens, such as `<think>`, are recognised in any text, as in
      llama.cpp.
- [x] Interactive chat: `et-llama run <model.gguf>` (2026-12-28), tried on the
      host with Qwen3.5 0.8B and on the device with Qwen 4 (664bfb4: 13.0
      tokens/s in generation, 14.1 over the prompt).
- [x] A copy of the recurrent state at the last position expected to be
      common to successive prompts of a conversation (2026-12-28). It is found
      by rendering the conversation with a placeholder for the answer and the
      next message, and is held on the host; the caches need no copy. Without
      it a hybrid model evaluates the whole conversation again for each answer,
      at about 15 tokens/s for Qwen 4. On the host each later answer of Qwen 4
      in a conversation of three evaluates 19 tokens, those of the previous
      answer and the new message. The device test repeats an evaluation from a
      saved state. Verified on aifoundry3 (2026-12-28, 664bfb4): after a
      restoration, 11 evaluations are repeated exactly with Qwen3.5 0.8B and
      Qwen 4, whose state is saved in 33 ms and restored in 15 ms.
- [x] Ollama-compatible HTTP API: `et-llama serve <model.gguf>` (2026-12-28),
      with `/api/generate`, `/api/chat`, `/api/tags`, `/api/show` and
      `/api/version`, tried with `curl` on the host and, with Qwen 4, on the
      device, where a second question evaluated 19 of 53 prompt tokens. The trial with
      Qwen 4 showed that its file holds `<think>` and `</think>` as control
      tokens, which were lost from the text, so that the reasoning was not
      separated from the answer; these two tags are now kept.
- [x] A key/value cache and a recurrent state (68 MB for Qwen 4) for each of
      several conversations (`DeviceModel::select_sequence`,
      `generation::PromptCaches`, `serve --conversations`, 2026-12-29). The
      device holds the state of one sequence, since the addresses of the state
      are part of the decoder's programs, and the host that of the others. A
      request does not name its conversation: a prompt continues the sequence
      that spares it the most tokens, or replaces that used least recently. In
      the emulator three sequences in alternation, with saved states, drafts and
      a divided model, give exactly the logits of each alone, as do two on
      aifoundry3 (`check_alternation` in `tests/device.rs`). A change takes 37 ms
      there for Qwen3.5 0.8B and 97 ms for Qwen 4 (43 changes at up to 22
      positions), besides its caches of 21.5 KB per position. With `serve` and
      two alternating conversations of Qwen 4 a change takes 102 to 105 ms, and
      all but 17 to 20 tokens of each later prompt are taken from the cache.
- [x] Only the rows of the convolution rings that later tokens read copied with
      the state (`HistoryRing`, 2026-12-29). Of the 158 MB of recurrent state of
      Qwen 4 the state matrices are 63 MB; the other 95 MB are rings, of 64 rows
      with prompt batches of 32 tokens, of which a later token reads the latest
      three. The figures above are those of copies of the whole. On aifoundry3
      with the rows alone a change takes 12 ms for Qwen3.5 0.8B and 45 ms for
      Qwen 4 (43 changes), and 49 to 50 ms with `serve` and two alternating
      conversations, with the same tokens taken from the cache. The test of
      sparse attention with four attended blocks took 99 ms in the same run,
      which is not explained: `serve` evaluates sparse attention too.
- [x] A trial with clients written for Ollama (2026-12-29), with Qwen3.5 0.8B
      on the host: the command line of Ollama 0.40.26, `ollama` 0.6.5 and
      `langchain-ollama` 1.2.0 for Python, and `llm` 0.38 with `llm-ollama`
      0.20.0. Listing, conversations, streams, reasoning, tools and concurrent
      requests succeeded without change. The trial called for `/api/ps`, for
      `/api/pull` of the model served, for the name of the model in `name` with
      `model` empty, as `ollama show` sends it, and for `format`.
- [x] Structured output (`format`, 2026-12-29): JSON, or the values of a
      schema. The schema is compiled to a grammar over bytes, which a
      non-deterministic pushdown automaton follows; a token is admitted if all
      of its bytes are. Without a restriction the choice is unchanged, and with one the
      whole vocabulary is examined only if the eight most probable tokens are
      not admitted. On the host the rate is the same with a schema as without
      (35.4 against 35.5 tokens/s). On aifoundry3 Qwen 4 gives an object that
      conforms to its schema, 54 tokens at 12.6 tokens/s. Not supported: `pattern`, numeric bounds and `not`.
- [ ] Not planned for version 1: embeddings (`/api/embed`), and the API of
      OpenAI (`/v1/chat/completions`), which other clients require.
- [x] A system prompt, with its tools, that several conversations have in
      common evaluated once (2026-12-29). Its end is found by rendering the
      conversation with another first message. The state there is copied to a
      sequence of its own on the host (`DeviceModel::copy_sequence_to`), from
      which each new conversation begins (`copy_sequence_from`). With Qwen3.5
      0.8B on the host, of four conversations with a prompt of 596 common
      tokens the first evaluates 611 tokens and the others 16 to 18 each. On
      aifoundry3 with Qwen 4 the first evaluates 622 tokens in 6.1 s, and each
      of the others takes 609 from the cache and evaluates the rest in 325 to
      373 ms. The selection of the sequence, which includes the copy, takes 78,
      78 and 137 ms.
- [x] Tools: their description in the chat template and the calls in the
      answer, which agents require of a model (`tools`, 2026-12-29). The forms
      of Qwen3.5 to Qwen 4 and of Qwen2.5 are read. The bare JSON of Llama 3.1
      is not, and tools are refused for it. In 468 combinations of template,
      tools, conversation and reasoning request the text equals that of the Python
      renderer, or both reject the conversation; numbers and constants are
      written as by Python.

### 10. Two cards

aifoundry1 holds two ET-SoC-1 cards (2026-12-29), each on its own root port of
the processor. Card 0 reports 34.27 GB of user DRAM and card 1 17.09 GB. They
are different boards: card 0 has 32 GB from Micron and card 1 16 GB from
SK Hynix, with different part numbers and power management firmware (1.6.1 and
1.3.0), and otherwise the same firmware (release 1.4.0). Four uses, in the order
of work:

- [x] One copy of the model on each card. `--device` selects the card, so that
      two processes serve two conversations. On aifoundry1 (2026-12-29), two
      processes at the same time generate 512 tokens each with Qwen3.5 0.8B at
      54.0 and 51.7 tokens/s, 105.7 together, against 54.8 and 52.5 alone. The
      20.8 GB that Qwen 4 places on the device exceed the memory of card 1, so
      that this use is limited to the smaller models there.
- [x] A model divided by layers. Each card holds the weights, the caches and
      the recurrent state of its own layers, and the residual passes from one
      to the other through the host. Written on 2026-12-29
      (`DeviceModel::upload_parts`, `--device 0,1`) and verified on aifoundry1
      with Qwen3.5 0.8B (2726296): layers 0 to 17 on card 0 and 18 to 23, with
      the output matrix, on card 1, about 400 MB of weights on each. All 35
      logit vectors equal those of the undivided model exactly.
      - Generation of 128 tokens: 54.8 tokens/s on card 0, 52.5 on card 1 and
        50.9 on both. A token takes about 1 ms more than the mean of the two
        cards, against 0.2 ms estimated from the handover and the further
        launch. The same division with both parts on the one card of
        aifoundry3 (`ET_LLAMA_DEVICES=0,0`, 2026-12-29) costs nothing: 51.79
        tokens/s against 51.77 undivided, with 35 of 35 logit vectors equal.
        The handover and the further launch are therefore not the cause as
        such. The cost arises from the use of two cards, of which each is idle
        while the other computes, or from the host of aifoundry1.
      - Qwen 4 (2026-12-29), layers 0 to 20 on card 0 (10.63 GB of
        weights) and 21 to 39 on card 1 (10.14 GB): 13.0 tokens/s against 13.7
        on card 0 alone, with the same text of 128 tokens. A token takes 77.2 ms
        against 72.8. If card 1 is slower by 4 %, as with Qwen3.5, that
        accounts for about 1.5 of the 4.4 ms. The remainder, about 3 ms,
        exceeds the 1 ms of Qwen3.5, so that the cost grows with the
        computation and is not a constant of the handover. The cycles per token
        fall by 16 % (45.8 M against 54.6 M) although the time rises, which
        indicates a lower clock on the two cards: the cycles spent waiting for
        memory fall with the clock. That a card which is idle half of the time
        lowers its clock would explain this, but has not been measured.
      - Prompt of 397 tokens in batches of 64: 606.5 tokens/s against 664.2.
      - `divide_layers` chooses the number of layers of each part: the division
        whose heaviest part has the least weight, among those that fit the
        memory of each card. `--layers` overrides it.
      - The memory available to a model rises from 34 to 51 GB. The number of
        layers on each card follows from its memory. Qwen 4 can be divided
        equally: about 10.4 GB on each card, which leaves over 6 GB for the
        caches on card 1.
      - The cards could evaluate successive batches of a prompt at the same
        time, which bounds the gain in prompt processing at a factor of two.
        At present the parts run in turn.
      - The generation of one conversation is not accelerated, since each token
        passes through the cards in turn. Two conversations can be generated at
        the same time.
      - The residual of Qwen 4 is 32 KiB per token, whose handover takes 72 to
        75 us (`multi_card` example of et-rs, 2026-12-29). With one further
        launch of about 116 us this is about 0.3 % of the 73 ms of a token.
        The 512 KiB of a batch of 16 tokens take about 0.27 ms.
- [ ] After version 1: each product divided between the cards, the one means by
      which two cards accelerate a single conversation. It requires exchanges
      within every layer, while the persistent kernel runs. Estimate for
      Qwen 4: a token takes about 70 ms, of which the division saves at most
      35 ms, and 80 to 160 exchanges cost 8 to 20 ms, so that the rate would
      rise by a factor of about 1.3 to 1.6 if all work were divided evenly.
      An exchange of 8 KiB is taken as 95 to 125 us: its transfers were
      measured at about 91 us on aifoundry1 (`card_exchange` example of et-rs,
      2027-01-02), and the work of the kernels around them is estimated. Two
      exchanges per layer, one after the attention or DeltaNet and one after
      the experts, are the least that appear necessary.
- [ ] After version 1: P2P DMA, if the handover through the host proves to
      matter (roadmap of et-rs).

The division is to be developed with Qwen3.5 0.8B, whose layers include both
conventional attention and recurrent state, and then applied to Qwen 4. The
result must equal that of one card exactly, since both evaluate the same
operations.

### Not scheduled

- Dense Qwen3 (0.6B to 8B): the device side exists (`query_norm` and
  `key_norm`); reading `attn_q_norm` and `attn_k_norm`, the metadata and the
  host reference remain. Milestone 5 brings most of this.
- Qwen3-30B-A3B: conventional attention with the routing of milestone 6, but
  128 experts and no shared expert.
- Q5_K weights, for the Q4_K_M files of Unsloth.

## Open questions

- Whether the shire L2 sharing that made causal attention bandwidth-efficient
  has an analogue for matrix-vector products, in which each weight is read
  exactly once and there is no reuse to share.
- Whether logits are best downloaded whole (248,320 x 4 bytes for Qwen 4; a
  1 MiB download takes about 250 us, under 1% of a token) or reduced to the
  top candidates on the device.
- What tolerance `--compare` needs over long contexts with a mixture of
  experts. After an exchange of nearly tied experts the logits differ by about
  1 (milestone 7), so a fixed bound does not distinguish a fault from
  rounding; a comparison under the choices of the device would. Whether the
  recurrent state of Gated DeltaNet drifts is masked by the same effect, and
  is better measured on the dense Qwen3.5 models.
- Whether Q4_K for the matrices outside the experts of Qwen 4 preserves its
  quality.
- Whether BF16 checkpoints converted to f16 lose range in practice, or
  should be converted to Q8_0 instead.
