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
  operators (the `decode-rs` kernel image). Both are to be of version
  0.13: the arguments of the operators differ from those of earlier versions.

[GUIDE.md](GUIDE.md) leads from the installation to a conversation and a server;
this document is the reference of the commands.

## Status

The device runs every model listed below, in agreement with the host reference
and through it with llama.cpp. A token is one program on the device, its phases
separated by a device-wide barrier, and Q8_0, Q4_K and Q6_K matrices are used as
stored. Generation on aifoundry3, with 32 shires, runs at 82.9 tokens/s for
Qwen2.5 0.5B Q8_0, 45.9 for Qwen2.5 1.5B Q4_K_M, 12.1 for Llama 3.1 8B Q4_K_M
and 59.5 for Qwen3.5 0.8B Q8_0, with its recurrent and gated-attention layers.
Qwen3.6 35B-A3B Q4_K_M, a mixture of 256 experts whose weights occupy 20.2 GB of
device memory, runs at 17.4 tokens/s. Qwen4-35B-A3B Q4_K_M, with four residual
streams and an n-gram embedding read from the host, runs at 13.2 tokens/s, at 14
to 19 with the proposals of its prediction layer, and at 12.5 without them after
a prompt of 2328 tokens, where its sparse attention selects the blocks that it
reads. Over such a prompt the greedy choices still agree, while the logits
differ by up to 1.25, as much as rounding causes by exchanging nearly tied
experts (see milestone 7 of the roadmap).

`et-llama info` assesses a GGUF model against the device; `et-llama tokenise`
runs the tokeniser; `et-llama run` holds a conversation with a model,
`et-llama serve` answers requests over HTTP by the API of Ollama, and
`et-llama generate` continues a prompt; all three run the model on the device,
with its Q8_0, Q4_K and Q6_K matrices used as stored and its other weights
converted to f16 at load time, or with `--cpu` an f32 forward pass on the host.
They accept models of the Llama, Qwen2, Qwen3.5 (`qwen35`), Qwen3.6
mixture-of-experts (`qwen35moe`) and Qwen 4 (`qwen4exp`) architectures stored
as F32, F16, BF16, Q8_0, Q4_K or Q6_K. The device path requires every model
dimension (width, head dimension, feed-forward length, that of an expert
included, vocabulary, the value heads of recurrent layers, and the rank of the
stream mixers) to be a multiple of 16, as must the key length of the indexer of
sparse attention. That indexer is evaluated only for a `--context` in which
attention does not read every earlier token, more than 2051 tokens for Qwen 4.
A model stored in several files is named by the first,
`NAME-00001-of-0000M.gguf`; the others are read from the same directory.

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
                               [--chat [--system <text>]
                                       [--reasoning <off|on|level>]]
                               [--temperature <t> [--top-k <count>]
                                                  [--top-p <p>]
                                                  [--seed <number>]]
                               [--repetition-penalty <factor>]
                               [--presence-penalty <amount>]
                               [--penalty-window <tokens>]
                               [--show-tokens]
                               [--kernel <path>]
                               [--device <index>[,<index>...]]
                               [--layers <count>[,<count>...]]
                               [--shires <count>] [--compare]
                               [--launches] [--prefetch-lead <bytes>]
                               [--attention-prefetch-lead <bytes>]
                               [--prompt-batch <tokens>]
                               [--prediction-layer <path> [--draft <count>]
                                [--draft-threshold <probability>]
                                [--draft-vocabulary <count>]]
                               [--copy <count>]
                               [--kv-cache <f16|f32>] [--f16-weights]
                               [--cpu [--f16-weights]]
```

Continues the prompt, streaming the text to standard output and the timings to
standard error. The prompt appears once it has been
evaluated; an evaluation longer than 10 s reports its progress on standard
error every 10 s (tokens evaluated, rate and estimated time remaining).
Generation stops at an end-of-generation
token, after `--tokens` tokens (default 128; 0 evaluates the prompt only), or
when the context is full.
`--parse-special` recognises control tokens in the prompt, so that a chat
prompt can be written by hand.

`--chat` instead sets out the prompt as the message of a user, by the chat
template in the metadata of the model, and prints only the answer. `--system`
gives a system message, and `--reasoning` requests or suppresses reasoning
before the answer, or names a level of it (`low`, `high` or `xhigh` for Qwen
4); by default the template decides. Control tokens written in the messages
are encoded as ordinary text, so that a message cannot end its own turn or
begin another.

The most probable token is chosen at each position unless `--temperature` is
above 0. The logits are then divided by the temperature, and a token is drawn
from the `--top-k` most probable, of these from the most probable that reach
the probability `--top-p` in total. The model card of Qwen 4 recommends
temperature 1.0, top-k 20 and top-p 0.95. The seed is printed, and with
`--seed` the same draws are made again. The penalties apply to the tokens of
the latest `--penalty-window` positions, and to greedy decoding also.

On the device the command needs the `decode-rs` image of et-llm-k-rs, given by
`--kernel` or by the environment variable `ET_LLAMA_DECODE_KERNEL`. It is
built from a checkout of et-rs at the tag `et-llm-v0.13.0`:

```bash
(cd ../et-rs/et-llm-k-rs && cargo build --release)
export ET_LLAMA_DECODE_KERNEL=../et-rs/et-llm-k-rs/target/riscv64imac-unknown-none-elf/release/decode-rs
et-llama generate qwen2.5-0.5b-instruct-q8_0.gguf --chat \
  --prompt "Write a haiku about memory bandwidth."
```

`--device 0,1` divides the model by layers between two cards, so that the
memory of both is available to it. Each card holds the weights, the caches and
the recurrent state of its layers, and the residual of each token passes from
one to the other through the host. The number of layers on each card follows
from the free memory of the cards, or is given by `--layers`, as in
`--layers 20,20`. The cards work in turn, so that a division does not raise the
rate of generation. The logits equal those of one card exactly, provided that
each card runs the operators on the same number of shires. An index may be
repeated: `--device 0,0` places both parts on one card, as a test.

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
`--prompt-batch` sets how many tokens of the prompt are evaluated in one step
(default 128, which is also the greatest), for which each weight is read from
memory once, those of a routed expert for all the tokens of the batch that
select it; 1 evaluates them one at a time. With
`--compare` the logits of the last step of the prompt are compared.
`--prediction-layer` reads the multi-token prediction layer of Qwen 4 from a
file of its own, such as `mtp-Qwen4-35B-A3B-Q4_K.gguf`, and has it propose
up to `--draft` tokens (default 3) for each step of the generation. The
proposals of a step end before one that, with those before it, would be accepted
with a probability below `--draft-threshold` (default 0.5) according to the
layer, since a token withdrawn costs more than it is likely to save. Only the
first `--draft-vocabulary` tokens of the vocabulary (default 131072 of the
248320 of Qwen 4) are proposed, so that a proposal reads as many rows of the
output matrix; the later tokens are rare in English and in source code. The model
evaluates them together with the token before them, and those that it would not
have chosen are withdrawn; the number of proposals accepted is reported. Several
tokens evaluated together are rounded differently from one alone, so that the
text can depart from that without proposals where two tokens are nearly equally
probable.
`--copy` proposes, where the latest 12 tokens have occurred before in the prompt
or the answer, up to this many of the tokens that followed them (default 15, 0 for none),
in place of those of the prediction layer, which is not required. A first copy has
3 tokens, and one that follows a copy accepted in full about twice as many as it.
The remark on rounding applies to them too. Source code under revision and
quotations gain; new text hardly repeats itself. With `--compare` and
`--phase-profile`, which do not cover steps of several tokens in full, the default
is 0, and it is below `--prompt-batch` in every case.
On aifoundry3, a revision of a source file of 833 tokens by Qwen 4 was written at
43.4 tokens/s with copies against 14.0 without, and at 51.1 against 27.9 with the
prediction layer.
`--kv-cache` sets the element format of the key/value cache, f16 by
default (as in llama.cpp) or f32; the host reference of `--compare` and
`--cpu` rounds each key and value to f16 as the device does. With Llama 3.1
8B Q4_K_M and a prompt of 4121 tokens the f16 cache takes 545 MB against
1090 MB, and 51.23M cycles per token against 54.82M (attention 5.82M
against 9.55M), with the same output. `--cpu` runs the host reference
alone, with exact weights or, with `--f16-weights`, with f16-rounded
weights.

Files converted by `llama-quantize` of llama.cpp are accepted. Two rule files for
the Q4_K_M file of Qwen 4 reduce the weights read for each token:
`scripts/qwen4-q8_0-mixers.types` (stream mixers in Q8_0, output matrix in Q6_K)
from 3.27 to 2.99 GB, without a measurable loss of accuracy, and
`scripts/qwen4-q4_k-projections.types` (the projections of attention and Gated
DeltaNet in Q4_K as well) to 2.35 GB, at a perplexity about 1 % higher on source
code. They are used as

```text
llama-quantize --allow-requantize --tensor-type-file <rules> <model.gguf> <converted.gguf> Q4_K_M
```

## `et-llama run`

```text
et-llama run <model.gguf> [--system <text>] [--reasoning <off|on|level>]
                          [options of generate]
```

Holds a conversation, on the device or, with `--cpu`, on the host: each line of
standard input is a message, and the answer is streamed to standard output.
`/clear` begins a new conversation and `/bye`, or the end of the input, ends the
programme. The context is 4096 tokens unless `--context` is given, and an answer
is limited only by it unless `--tokens` is given. A message that no longer fits
is refused and leaves the conversation as it was.

The whole conversation is rendered for each answer, and only the tokens that
follow those already evaluated are evaluated. The templates of Qwen3.5, Qwen3.6
and Qwen 4 omit the reasoning of earlier answers, so that the text departs from
the tokens evaluated. Since recurrent state cannot return to an earlier
position, a copy of it is kept from where the next text is expected to depart,
the beginning of the answer, and evaluation resumes there. Only if the text
departs earlier, as after `/clear`, is it evaluated from its beginning.

## `et-llama serve`

```text
et-llama serve <model.gguf> [--listen <address>] [--conversations <count>]
                            [options of run]
```

Answers requests over HTTP by the API of Ollama, so that programmes written for
it can use the model. The address is 127.0.0.1:11434 unless `--listen` is given:

```bash
et-llama serve Qwen3.5-0.8B-Q8_0.gguf
curl http://127.0.0.1:11434/api/chat -d '{
  "model": "Qwen3.5-0.8B-Q8_0",
  "messages": [{"role": "user", "content": "What is the capital of France?"}]
}'
```

| Path | Content |
|---|---|
| `POST /api/chat` | answer to a conversation, streamed unless `"stream": false` |
| `POST /api/generate` | answer to a prompt, or its continuation with `"raw": true` |
| `GET /api/tags` | the model served, whose name is that of its file |
| `GET /api/ps` | the same model, with the length of its context |
| `POST /api/show` | its metadata and chat template |
| `POST /api/pull` | success for the model served; no model is downloaded |
| `GET /api/version` | the version of et-llama-rs |

`think` requests or suppresses reasoning, or names a level of it, and the
reasoning is returned apart from the answer, as `thinking`. Of the `options`,
`temperature`, `top_k`, `top_p`, `repeat_penalty`, `presence_penalty`,
`repeat_last_n`, `seed`, `num_predict` and `stop` apply; others are reported on
standard error and disregarded, `num_ctx` among them, since the context is fixed
when the server starts (`--context`, by default 4096 tokens). The sampling
options, `--tokens`, `--system` and `--reasoning` give the defaults, so that
without `--temperature` the most probable token is chosen, unlike in Ollama.
`keep_alive` has no effect, since the model remains loaded. Images, templates
and the deprecated `context` are refused.

`format` restricts the answer to a JSON object (`"json"`) or to the values of a
JSON schema. At each position only a token that continues such a value can be
chosen, and the generation ends with it; reasoning is not restricted. An answer
that reaches the limit of tokens is incomplete. Of the schema, `type`,
`properties`, `required`, `additionalProperties`, `items`, `prefixItems`,
`minItems`, `maxItems`, `minLength`, `maxLength`, `enum`, `const`, `anyOf`,
`oneOf`, an `allOf` of one schema and a `$ref` within the schema apply;
other keywords, such as `pattern` and `minimum`, are reported on standard error
and disregarded. The properties are generated in the order of the schema. The
format takes precedence over `tools`, so that a request with both receives no
calls:

```bash
curl http://127.0.0.1:11434/api/chat -d '{
  "model": "Qwen3.5-0.8B-Q8_0",
  "stream": false,
  "think": false,
  "messages": [{"role": "user", "content": "What is the capital of France?"}],
  "format": {"type": "object", "required": ["capital"],
             "properties": {"capital": {"type": "string"}}}
}'
```

The following clients have been tried: the command line of Ollama 0.40.26
(`list`, `show`, `ps`, `run`, `stop`) with `OLLAMA_HOST` set to the address of
the server, the Python library `ollama` 0.6.5, `langchain-ollama` 1.2.0 and
`llm-ollama` 0.20.0. Embeddings (`/api/embed`), the administration of models
and the API of OpenAI (`/v1`) are not served.

`tools` offers functions to the model in `/api/chat`, if its chat template sets
them out with calls between the tags `<tool_call>` and `</tool_call>`, as do
those of Qwen3.5, Qwen3.6 and Qwen 4; `/api/show` then lists the capability
`tools`. The calls are returned as `tool_calls`, apart from the text, and a call
that is not well formed as text. The client carries out the calls and returns
their results in messages of the role `tool`, with the `tool_name` or the
`tool_call_id`, after the message that made the calls:

```bash
curl http://127.0.0.1:11434/api/chat -d '{
  "model": "Qwen3.5-0.8B-Q8_0",
  "stream": false,
  "messages": [{"role": "user", "content": "What is the weather in Oslo?"}],
  "tools": [{"type": "function", "function": {
    "name": "weather",
    "description": "The current weather in a city",
    "parameters": {"type": "object", "required": ["city"],
                   "properties": {"city": {"type": "string"}}}
  }}]
}'
```

Requests are served one after another. The state of the four conversations used
most recently is retained, or of as many as `--conversations` gives, and a prompt
that continues one of them is evaluated only from where it departs from it, as
with `run`. The conversation is recognised by the tokens in common; one that is
not recognised takes the place of the conversation used least recently.
`prompt_eval_cached_count` gives the number of tokens thus omitted, and
`prompt_eval_duration` the time of the others.

The device holds the state of the present conversation, and the memory of the
host that of the others: the occupied part of the key/value cache and, for models
with recurrent layers, two copies of the recurrent state. For Qwen 4 these are
about 136 MB and 21.5 KB per token. A change of conversation takes the time of
the transfers, which the line that the server logs for each request reports.
`scripts/alternating_conversations.py` holds two conversations with a running
server and prints the numbers of tokens cached.

The system prompt and the tools of a conversation are commonly those of others
too. The state after them is retained, if they have 32 tokens or more, for the
two such beginnings used most recently, and a new conversation with the same
ones begins from a copy of it. Each takes the memory of a conversation with one
copy of the recurrent state. `scripts/common_preamble.py` begins four
conversations of one system prompt and prints the times.

A client that closes the connection ends its generation. The `digest` of the
model is not computed and is given as zeros.

There is no authentication: an address other than the default lets every computer
that can reach it use the model. Requests that a browser makes for a web page of
another site are refused.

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

`ET_LLAMA_DIVIDED_MODEL` names a model to be divided between the devices that
`ET_LLAMA_DEVICES` lists (default `0,0`, two parts on one card). The test
`divided_model_equals_the_undivided` requires its logits to equal those of the
undivided model on the first device, which must have room for both:

```bash
ET_LLAMA_DIVIDED_MODEL=~/models/Qwen3.5-0.8B-Q8_0.gguf ET_LLAMA_DEVICES=0,1 \
ET_LLAMA_DECODE_KERNEL=../et-rs/et-llm-k-rs/target/riscv64imac-unknown-none-elf/release/decode-rs \
    cargo test --release --test device divided -- --nocapture
```

With the SDK installed in `/opt/et`, the feature `emu` compares small models of
the structure of Qwen3.5, Qwen3.6 and Qwen 4, with pseudo-random weights, with
the host reference, undivided and in two parts, in the software emulator, which
needs no device. Each test takes one to three minutes, and one process holds one
emulator, so that the tests run in sequence unless each is given a process and a
working directory of its own. The directory of
`libet_emu_shim.so`, which the build of et-rs produces, must be in
`LD_LIBRARY_PATH`. `ET_LLAMA_EMULATED_SHIRES` sets the number of shires (default
1):

```bash
ET_LLAMA_DECODE_KERNEL=../et-rs/et-llm-k-rs/target/riscv64imac-unknown-none-elf/release/decode-rs \
    cargo test --release --features emu --lib emulator -- --test-threads 1
```

## Licence

Apache-2.0; see [LICENSE](LICENSE).
