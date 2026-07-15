# Integration guide — where every piece lives

This repo is a full, buildable fork of
[llama.cpp](https://github.com/ggml-org/llama.cpp), so the tiering system is
shown *in situ*. This guide maps each mechanism to its exact location, so you
can study it here or port it to your own llama.cpp tree.

| Piece | File | What it does |
|---|---|---|
| SSD tier | [engine/tier.h](../engine/tier.h) / [engine/tier.cpp](../engine/tier.cpp) | router-directed expert cache: slice table, `pread` loads, decaying-LFU eviction, RAM budget |
| VRAM/RAM placement | [engine/engine.cpp](../engine/engine.cpp) (`auto_moe_gpu_layers`, `Engine::load`) | auto-calibration + buffer-type override pattern |
| Router observation | [engine/engine.cpp](../engine/engine.cpp) (`expert_profiler_cb`) | `cb_eval` callback that feeds the tier and the profiler |
| Loader change | [include/llama.h](../include/llama.h), [src/llama.cpp](../src/llama.cpp), [src/llama-model-loader.{h,cpp}](../src/llama-model-loader.cpp) | `tensor_skip_load`: allocate expert tensors without loading their data |

## 1. VRAM / RAM tiers — stock llama.cpp mechanisms only

The placement uses `llama_model_params.tensor_buft_overrides` (regex pattern
→ buffer type), unchanged from upstream. In `Engine::load`:

```cpp
// n_moe_gpu < 0 → auto-calibration; 0 → everything in RAM; N → N layers in VRAM
if (params_.n_moe_gpu < 0) {
    params_.n_moe_gpu = auto_moe_gpu_layers(model_path, n_ctx, kv_q8);
}

// pattern matches the routed-expert tensors that must stay OUT of VRAM:
//   all of them        →  "\.ffn_(gate|up|down)_exps\."
//   layers > N only    →  "blk\.(N+1|N+2|...)\.ffn_(gate|up|down)_exps\."
// NOTE: the std::string must outlive llama_model_load_from_file
// (the override keeps a const char* into it)
llama_model_tensor_buft_override overrides[2] = {
    { cpu_moe_pattern_.c_str(),
      params_.ssd_tier ? tier_cpu_buffer_type()            // SSD tier (§2)
                       : ggml_backend_cpu_buffer_type() }, // plain RAM
    { nullptr, nullptr },
};
mparams.tensor_buft_overrides = overrides;
```

Effect: attention, router and shared experts (a few % of the weights) go to
VRAM; routed experts (up to ~97 % of the weights) stay in RAM — except those
of the first `n_moe_gpu` MoE layers, which stay in VRAM and run fully on GPU.

`auto_moe_gpu_layers()` computes N without loading anything: tensor sizes
come from the gguf header (`gguf_init_from_file` with `no_alloc`), free VRAM
from `ggml_backend_dev_memory`, and the budget is 80 % of free VRAM minus
resident weights, estimated KV cache and a fixed margin. (The KV estimate,
~32 KB/token, is tuned for deepseek2's MLA attention — adjust per
architecture.)

## 2. SSD tier — the router-directed cache

### 2.1 Load parameters (in `Engine::load`)

```cpp
if (params_.ssd_tier) {
    mparams.use_mmap         = false;  // anonymous buffers, not the gguf mmap
    mparams.no_host          = true;   // trap #1, see §4
    mparams.use_extra_bufts  = false;  // trap #2 (CPU_REPACK)
    mparams.tensor_skip_load = cpu_moe_pattern_.c_str();  // the fork change, §3
}
```

The tier's buffer type (`tier_cpu_buffer_type()` in
[engine/tier.cpp](../engine/tier.cpp)) allocates with
`mmap(MAP_NORESERVE)`: no commit accounting, pages are committed on first
write — without it, a single 37 GB allocation on a swapless 31 GB machine is
refused by the kernel's overcommit heuristic (trap #3).

### 2.2 Graph observation callback

llama.cpp's scheduler cuts graph execution at any node the `cb_eval`
callback claims. We claim `ffn_moe_topk-<il>`: the router's choice, computed
**before** the expert matmuls — that is the window to fetch missing slices
from disk. See `Engine::expert_profiler_cb`:

```cpp
static bool expert_profiler_cb(struct ggml_tensor * t, bool ask, void * user_data) {
    static const char * prefix = "ffn_moe_topk-";
    if (ask) {
        return strncmp(t->name, prefix, strlen(prefix)) == 0;
    }
    auto * self = static_cast<Engine *>(user_data);
    const int il = atoi(t->name + strlen(prefix));

    std::vector<int32_t> ids(t->ne[0] * t->ne[1]);   // [n_expert_used, n_tokens]
    ggml_backend_tensor_get(t, ids.data(), 0, ids.size() * sizeof(int32_t));

    self->tier_.ensure_resident(il, ids.data(), (int) ids.size());
    return true;   // resume graph execution
}

// at context setup:
cparams.cb_eval           = expert_profiler_cb;
cparams.cb_eval_user_data = this;
```

The node name comes from `build_moe_ffn` in
[src/llama-graph.cpp](../src/llama-graph.cpp) — check it is emitted for the
architecture you target.

### 2.3 Init and upkeep

```cpp
// after llama_init_from_model: layers [first, n_layer) are streamed
const int first = params_.n_moe_gpu > 0 ? params_.n_moe_gpu + 1 : 0;
tier_.init(model_, params_.model_path, first, llama_model_n_layer(model_),
           params_.tier_budget_mb * 1024ull * 1024ull);   // 0 = auto budget

// in the generation loop: LFU aging every 256 tokens
if (++tier_decay_countdown_ >= 256) {
    tier_decay_countdown_ = 0;
    tier_.decay_hotness();
}
```

Inside `Tier` ([engine/tier.cpp](../engine/tier.cpp)):

- `init()` scans the gguf header for the file offset of each expert slice
  (one expert = the contiguous `nb[2]` stride of each of the three
  gate/up/down tensors) and asks the loaded model for the destination
  pointers.
- `ensure_resident()` counts hits/misses, evicts the coldest resident slices
  (LFU) until the new ones fit the budget, then `pread`s the missing slices
  in parallel (6 threads).
- eviction returns pages with `madvise(MADV_DONTNEED)`; hotness is halved by
  `decay_hotness()` (frequency beats recency — measured: LRU ≤ static cache
  on these models, expert usage is nearly uniform thanks to load-balanced
  training).

## 3. The one change to llama.cpp core: `tensor_skip_load`

Four small touches, all tagged `tier SSD :` in the sources:

**[include/llama.h](../include/llama.h)** — new `llama_model_params` field:

```cpp
// regex: matching host tensors are allocated but their data is NOT
// loaded (virtual, uncommitted pages) — the SSD tier fills them
// slice by slice on demand. Requires use_mmap = false. NULL = off.
const char * tensor_skip_load;
```

**[src/llama.cpp](../src/llama.cpp)** — hand it to the loader:

```cpp
if (params.tensor_skip_load != nullptr) {
    GGML_ASSERT(!params.use_mmap && "tensor_skip_load requires use_mmap=false");
    ml.tensor_skip_load = params.tensor_skip_load;
}
```

**[src/llama-model-loader.h](../src/llama-model-loader.h)** — loader field:
`std::string tensor_skip_load;`

**[src/llama-model-loader.cpp](../src/llama-model-loader.cpp)** — in
`load_all_data`, skip matching tensors:

```cpp
// compiled once before the tensor loop
std::unique_ptr<std::regex> skip_re;
if (!tensor_skip_load.empty()) {
    skip_re.reset(new std::regex(tensor_skip_load));
}
...
// inside the loop: allocated but not loaded — pages stay virtual,
// engine/tier will fill them via pread on router demand
if (skip_re && cur->buffer && ggml_backend_buffer_is_host(cur->buffer) &&
    std::regex_search(ggml_get_name(cur), *skip_re)) {
    size_done += n_size;
    continue;
}
```

(`no_host` and `tensor_buft_overrides` already exist upstream.)

## 4. The three traps (hit in practice, documented)

1. **CUDA pinned host memory**: by default, CPU tensors in a CUDA build land
   in *pinned* memory (CUDA host buffer) — impossible to allocate beyond RAM
   and impossible to evict (`madvise` is a no-op on locked pages).
   → `mparams.no_host = true` in tier mode.
2. **CPU_REPACK**: this "extra" buffer type transforms the weight layout;
   the bytes in RAM no longer match the gguf file, so the tier's `pread`
   would write garbage — and its load path commits all the RAM anyway.
   → `mparams.use_extra_bufts = false` in tier mode.
3. **Heuristic overcommit**: on a swapless machine, a plain 37 GB `malloc`
   for a model bigger than RAM is refused by the kernel.
   → `mmap(MAP_NORESERVE)` allocation (the `TIER_CPU` buffer type).

Plus two systemic guards in `tier.cpp`: never leave less than 20 % of total
RAM available (floor at budget computation + a runtime watchdog that shrinks
the budget under pressure), and `posix_fadvise(DONTNEED)` after every
`pread` so the kernel page cache cannot hold a second copy of the data
(without it: OOM, also learned the hard way).

## 5. Portability

Linux-only code paths: `pread`, `mmap`/`madvise`, `posix_fadvise`,
`/proc/meminfo`. Tested on x86_64 (Arch Linux), NVIDIA GPU (CUDA), NVMe.
