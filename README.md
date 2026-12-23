# kvstash

`kvstash` is a learning project for building a prefix-aware KV cache service in
Rust. It currently includes content-addressed chunk keys, an in-memory
byte-budgeted LRU, a bounded binary protocol, a loopback TCP server, and a
sequential async Rust client. The [Qwen integration](integrations/qwen/kvstash.py)
stores real per-layer attention keys and values and restores them in another process.

## Share real KV tensors between CPU inference processes

From the repository root, use a Python 3.12 environment with PyTorch,
Transformers and NumPy. Build the Rust bridge and start the server.

```sh
python -m pip install -r integrations/qwen/requirements.txt
cargo build --locked --workspace
cargo run -p kv-server
```

In another terminal, run both prompts against the same server.

```sh
python integrations/qwen/kvstash.py --verify
python integrations/qwen/kvstash.py --verify --prompt "Answer the following geography question in one word. Use the English name of the city. The capital of Japan is"
```

The first run loads `Qwen/Qwen2.5-0.5B-Instruct` from Hugging Face (about
1 GB to download if uncached). Use `--model PATH` for a local checkpoint.
With a fresh server, expect 0 then 16 reused tokens. Each invocation prints
one greedy next token. `--verify` also runs the entire prompt without caching
and checks the logits within FP32 tolerance and the exact greedy token.
If the server or bridge is unavailable, inference falls back to local computation.
Check the reused count to confirm a hit.

The adapter handles one unpadded, full-attention Qwen2 sequence on a
little-endian CPU in FP32. It fingerprints model weights, configuration,
runtime and layout once per load. The Rust bridge chains token IDs into
prefix keys and transfers one checksummed block per request. Each block
contains all layers' K and V tensors in layer, K/V, batch, KV head, token,
head-dimension order. The default 16-token block holds 384 KiB for this model.
Use `--block N` to change it. Only complete blocks are published. The last
prompt token always runs locally to produce logits, so an exactly aligned
prompt recomputes its final block.

This is a correctness demo for trusted local clients. It buffers prefix data
in memory and launches a bridge process per read or write operation.
For a checkpoint-free integration test, keep the server running and execute
`python integrations/qwen/test_prefill.py -v`. It uses a tiny randomly
initialized Qwen2 model and verifies a further decode step after restoration.

## Qwen prefill benchmark

For a 520-token prompt, median prefill took **2,598 ms without KVStash**
and **380 ms with KVStash** when 512 tokens were already cached. That saved
**2.22 seconds (85.4%)**. The first request took 192 ms longer because
KVStash also had to save the prefix.

### Median prefill time (lower is better)

| Prompt size | Without KVStash | With KVStash (first request) | With KVStash (cached prefix) | Cached time vs. without KVStash |
| --- | ---: | ---: | ---: | ---: |
| 24 tokens | 296 ms | 328 ms | 300 ms | 1.2% higher |
| 136 tokens | 635 ms | 681 ms | 301 ms | 52.7% lower |
| 520 tokens | 2,598 ms | 2,790 ms | 380 ms | 85.4% lower |

Without KVStash, the model processes the entire prompt on every request.
With KVStash, the first request processes the full prompt and saves the
prefix. A cache hit restores 16, 128, or 512 tokens respectively, leaving
only eight tokens to process. For the shortest prompt, the median and mean
moved in opposite directions, so the benefit was unclear.

Timing starts with token IDs and ends with next-token logits and a live
generation cache. It includes Rust bridge
startup, loopback TCP and tensor copies. It excludes model loading,
fingerprinting, tokenization and subsequent decoding.

### Estimated cost per million requests

Assume a fully utilized host at **$1/hour**, one request at a time, with
KVStash on the same host. The example models one cold write per nine warm
hits. Multiply by your hourly rate in dollars to rescale.

| Prompt tokens | Mean ms (without / first / cached) | Without KVStash | With KVStash (90% cache hits) | Estimated savings |
| --- | ---: | ---: | ---: | ---: |
| 24 | 304.5 / 337.4 / 293.4 | $84.58 | $82.73 | $1.85 |
| 136 | 658.1 / 698.8 / 313.7 | $182.81 | $97.85 | $84.96 |
| 520 | 2728.9 / 3007.1 / 417.6 | $758.04 | $187.92 | $570.12 |

For hit fraction `h`, estimated host cost per million prefills is
`((1 - h) * cold_ms + h * warm_ms) * hourly_rate / 3.6` using unrounded
means. This values freed host time. Actual bills only fall if you can reduce
paid capacity. Separate cache hosting, network charges and API pricing are
outside this estimate.

### Reproduce

Follow the setup above and start a fresh server before each run. In another
terminal run [the benchmark](integrations/qwen/benchmark.py) with
`python integrations/qwen/benchmark.py`.

Measured on Windows with an AMD Ryzen 5 5600H, six PyTorch threads, CPU
FP32 eager attention, the pinned dependencies and debug Rust binaries.
One loaded Qwen2.5-0.5B-Instruct process made sequential requests to the
separate server using 16-token blocks. Each length had one warm-up and
10 measured trials with distinct synthetic prefixes. Each trial repeated
the same prompt for all three paths, alternating the direct run before or
after the cold/warm pair. All reuse counts, logits within tolerance and
greedy next tokens passed verification.

## Development

Run the workspace tests:

```sh
cargo test --workspace
```

See [the concepts guide](docs/concepts.md) for how chained prefix keys work and
[the implementation approach](docs/implementation-plan.md) for the staged
roadmap and design review. The [Rust project guide](docs/rust-project-guide.md)
explains the workspace layout and Rust implementation concepts. See the
[architecture diagram](docs/architecture.md) for component responsibilities
and request flow.

## Run the demo

In one terminal:

```sh
cargo run -p kv-server
```

In another:

```sh
cargo run -p kv-client --example demo
```

The server binds to `127.0.0.1:7070` and defaults to a 1 GiB payload budget.
Override the budget with `--capacity-bytes N`. The client deliberately sends
one request at a time per connection; request IDs are present on the wire, but
concurrent in-flight request multiplexing is not implemented yet.
