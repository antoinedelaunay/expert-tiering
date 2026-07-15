# expert-tiering

Run MoE (Mixture-of-Experts) models **bigger than your VRAM — and even bigger
than your RAM** — on a consumer GPU, by spreading the expert weights across
three tiers: **VRAM → RAM → SSD**.

This is a trimmed-down fork of [llama.cpp](https://github.com/ggml-org/llama.cpp),
turnkey: clone, build, point it at a GGUF, chat. The idea in one sentence:
in a MoE model ~97 % of the weights live in the routed experts, but each token
only uses a handful of them — so put the experts wherever there is room
(VRAM, then RAM, then SSD), and only read from disk the experts the router
just picked, right before their matmul.

> ⚠️ **Honest disclaimer**: this code was written with the assistance of
> Claude (Anthropic), by someone who is learning and doesn't really know
> what he's doing — there is probably some nonsense in here. It is published
> to share the approach and the measurements, not as a reference
> implementation. Corrections and criticism welcome.

## Inspirations & credits

This project invents almost nothing, it transposes:

- **[llama.cpp](https://github.com/ggml-org/llama.cpp)** (ggml, MIT): the
  entire foundation — this repo *is* a specialised fork of it. The VRAM/RAM
  tiers use only stock llama.cpp mechanisms (`tensor_buft_overrides`,
  `cb_eval`, gguf header reading); the SSD tier adds a single ~15-line
  change to the model loader (`tensor_skip_load`).
- **DwarfStar (`ds4`)**, [antirez](https://github.com/antirez)'s DeepSeek V4
  inference engine: studying its expert streaming provided the key
  mechanisms reused here — **decaying-LFU eviction** (a hotness counter per
  expert, halved periodically: frequency beats recency, measured),
  **per-expert granularity** (one contiguous gate/up/down slice, never
  finer), budgets expressed in whole experts, and observing the router
  **before** the expert matmuls. Structural difference: ds4 targets unified
  memory (SSD → RAM, one transfer); here the GPU is discrete, hence one
  extra tier (SSD → RAM → VRAM, with PCIe as the bottleneck).

## What it runs (real measurements)

Machine: **RTX 4060 (8 GB VRAM, PCIe x8) · 31 GB RAM · NVMe · Arch Linux**,
measured with a loaded desktop (~7 GB of VRAM actually free), July 2026.

| Model | Size | Placement | Generation |
|---|---|---|---|
| DeepSeek-V2-Lite 16B (Q4_K_M imatrix) | 9.7 GB | `--moe-gpu auto` → 10/26 expert layers in VRAM | **58.3 tok/s** |
| Qwen3-30B-A3B-2507 (Q4_K_M) | 18 GB | `--moe-gpu auto` → 9/48 layers in VRAM | **40.2 tok/s** |
| Llama-3.3-70B *(dense, for scale)* | 23 GB (IQ2_M) | `-ngl 16 --kv-q8` (no MoE → no expert tiering) | 1.1 tok/s |
| GLM-4.5-Air 106B (IQ2_XXS) | 40 GB | `--cpu-moe --experts 4 --kv-q8` (mmap, experts in RAM) | **8.7 tok/s** |
| GLM-4.5-Air 106B (IQ2_XXS) | 40 GB | `--ssd-tier --experts 4 --kv-q8` (model > RAM) | **5.0 tok/s** |

The dense-70B vs MoE-106B contrast is the whole point: a dense model reads
*all* of its weights for every token, a MoE only the active experts — which
is how a 106B model ends up ~8× faster than a 70B on the same machine.

### mmap vs SSD tier: the honest verdict

When the model is bigger than RAM there are two strategies: let the kernel
page the mmap'd gguf, or use this repo's explicit tier. Controlled
measurements (page cache purged between runs, GLM-4.5-Air 106B / 40 GB,
`--experts 4`, RAM capped with cgroups):

| RAM available | mmap (kernel paging) | SSD tier | verdict |
|---|---|---|---|
| 31 GB (whole machine) | **8.4 tok/s** | 7.1 | mmap wins: kernel readahead is unbeatable when RAM absorbs ~2/3 of the experts |
| 10 GB (≈ a 16 GB machine) | 2.0 (thrashing) | **3.1 (+55 %)** | the tier is the engine for low-RAM machines |
| 2 GB budget (nearly SSD-only) | — | 2.2 | graceful degradation, still runs |

In short: **mmap remains the right default when RAM is plentiful; the tier
takes over when it isn't** — bounded, predictable and observable where
kernel paging collapses into thrashing.

## Quick start

Requirements: Linux, CMake ≥ 3.14, a C++17 compiler, CUDA toolkit
(NVIDIA GPU). Grab any GGUF of a supported architecture — `deepseek2`,
`glm4moe`, `qwen3` / `qwen3moe`, `llama` — e.g. from Hugging Face.

```bash
# 1. build (CUDA)
cmake -B build -DCMAKE_BUILD_TYPE=Release -DGGML_CUDA=ON \
      -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_EXAMPLES=OFF \
      -DLLAMA_BUILD_SERVER=OFF -DLLAMA_BUILD_APP=OFF -DLLAMA_BUILD_UI=OFF
cmake --build build -j

# 2. chat — auto placement: as many expert layers in VRAM as will fit,
#    the rest in RAM
./build/bin/llama-chat -m model.gguf --moe-gpu auto

# model bigger than VRAM: all experts in RAM, attention/router in VRAM
./build/bin/llama-chat -m model.gguf --cpu-moe

# model bigger than RAM: router-directed SSD tier
./build/bin/llama-chat -m model.gguf --ssd-tier

# OpenAI-compatible HTTP server (POST /v1/chat/completions, SSE streaming)
./build/bin/minimal-server -m model.gguf --moe-gpu auto --port 8080
```

A `[prefill X tok/s · gen Y tok/s · ctx n/max]` indicator is printed after
each reply. A quick smoke test lives in `./test.sh MODEL.gguf`.

### The flags that matter

| Flag | Effect |
|---|---|
| `--moe-gpu auto` | reads tensor sizes from the gguf header (nothing loaded), measures free VRAM, computes how many expert layers fit — 80 % of free VRAM minus resident weights, estimated KV cache and a safety margin |
| `--moe-gpu N` | same, but you pick N yourself |
| `--cpu-moe` | all routed experts in RAM (CPU matmuls), everything else in VRAM |
| `--ssd-tier` | experts allocated but **not loaded**; slices are `pread` from the gguf on router demand, evicted LFU-style under a RAM budget |
| `--tier-budget MB` | cap the tier's RAM budget (default: available RAM minus a 20 % floor) |
| `--experts N` | run N active experts per token instead of the model's default — near-linear speedup when SSD-bound, small quality cost |
| `--kv-q8` | q8_0 KV cache: ~half the KV memory, one more expert layer in VRAM |
| `--profile-experts` | record router choices, print an activation report + cache simulations at exit |

Also in the box: session save/load, named KV memories, an OpenAI-compatible
server, quantization tools (`llama-quantize`, `llama-imatrix`),
`llama-bench`, and passive shared-memory telemetry (`engine/telemetry`).

## How it works

```
VRAM  (fast, tiny)     attention + router + shared experts
                       + expert layers 1..N                  ← --moe-gpu N|auto
      ───────────────────────────────────────────────────
RAM   (medium, medium) remaining routed experts (CPU buffer) ← --cpu-moe
      ───────────────────────────────────────────────────
SSD   (slow, huge)     experts beyond the RAM budget,
                       read on router demand                 ← --ssd-tier
```

### VRAM tier — per-layer placement

`build` time nothing special: a regex pattern fed to llama.cpp's stock
`tensor_buft_overrides` keeps the experts of the first N MoE layers in VRAM
(executed fully on GPU) and sends the rest to RAM. Auto-calibration
(`Engine::auto_moe_gpu_layers`, [engine/engine.cpp](engine/engine.cpp))
budgets it from the gguf header and free VRAM. Every layer promoted to VRAM
removes one GPU⇄CPU graph boundary per token (~0.44 ms each, measured).

### RAM tier — experts on CPU

The same override without layer numbers (`--cpu-moe`): attention and router
run in VRAM, expert matmuls on CPU from RAM. The basic mode for any model
bigger than VRAM.

### SSD tier — the router-directed cache ([engine/tier.h](engine/tier.h))

For a model bigger than **RAM**, blind kernel paging knows nothing about
routing. The tier replaces it:

1. **Allocate without loading**: streamed expert tensors are allocated in a
   `mmap(MAP_NORESERVE)` buffer but their data is never loaded
   (`tensor_skip_load`, the one fork change) — the allocation may exceed
   RAM, pages are only committed when first written.
2. **Observe the router**: llama.cpp's scheduler cuts graph execution at the
   observed `ffn_moe_topk-<layer>` node (`cb_eval` callback) — the expert
   choice is known **before** their matmuls run.
3. **Directed reads**: missing slices (one expert = one contiguous
   gate/up/down slice in the gguf) are `pread` in parallel (6 threads — NVMe
   loves queue depth) straight into their place in the tensor.
4. **Decaying-LFU eviction** under budget (default: available RAM minus a
   20 % floor) via `madvise(MADV_DONTNEED)`; hotness counters are halved
   every 256 tokens.
5. **System guards**: `posix_fadvise(DONTNEED)` after every read (otherwise
   the page cache doubles RAM usage → OOM, learned the hard way), plus a
   runtime watchdog that shrinks the budget if system pressure eats into
   the 20 % floor.

The three traps we hit (CUDA pinned host memory, CPU_REPACK weight
repacking, heuristic overcommit) are documented in
[docs/INTEGRATION.md](docs/INTEGRATION.md), which also walks through every
integration point if you want to port the idea to your own llama.cpp tree.

## Repository layout

```
engine/          single engine API (load · streaming chat · stats)
  tier.h|cpp       the SSD→RAM expert tier
  telemetry.h|cpp  passive shared-memory telemetry
src/             llama core (deepseek2, glm4moe, qwen3, llama architectures)
ggml/            compute backends, CPU + CUDA only
common/          shared utilities
tools/
  chat/          interactive CLI front-end
  server/        OpenAI-compatible HTTP server (minimal-server)
  quantize, imatrix, llama-bench, gguf-split, tokenize
docs/INTEGRATION.md  where every piece lives + how to port it
```

Linux only (`pread`, `madvise`, `/proc/meminfo`). Tested on x86_64 with an
NVIDIA GPU (CUDA) and an NVMe drive.

## License

MIT — see [LICENSE](LICENSE). This code derives from llama.cpp
(© The ggml authors, MIT); the original copyright notice is preserved, along
with third-party notices under [licenses/](licenses/).
