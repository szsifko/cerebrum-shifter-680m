# shifter-780m

A fast, self-contained **pure-Vulkan** LLM + vision engine and OpenAI-compatible server built for **Linux on AMD Zen 4 APUs (Radeon 780M / `gfx1103`, Mesa RADV)** — with automatic non-WMMA Wave32 fallback support for **RDNA2 APUs (Radeon 680M / `gfx1033`)** — zero ROCm, HIP, or CUDA dependencies to build or run.

Headlined by **[Qwen4-35B-A3B](https://huggingface.co/chrisjaustin/Qwen4-35B-A3B-SHI4-GGUF)** (text + vision + SSD n-gram engram + built-in speculative decoding), alongside **[Inkling-2-Mini](https://huggingface.co/chrisjaustin/Inkling-2-Mini-SHI4-GGUF)** and **[Qwen3.6-35B-A3B](https://huggingface.co/hif1000/Qwen3.6-35B-A3B-SQ4-GGUF)**. Ready-to-run GGUF weights are on Hugging Face:

- **Qwen4-35B-A3B (`SHI4 + SQ6 head`, text + vision):** [`chrisjaustin/Qwen4-35B-A3B-SHI4-GGUF`](https://huggingface.co/chrisjaustin/Qwen4-35B-A3B-SHI4-GGUF) *(paired with engram + [`mmproj-F16.gguf`](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF))*
- **Swift-Qwen4-35B-A3B (`SHI4`, community checkpoint by [`@luispabon`](https://github.com/luispabon)):** [`luispabon/Swift-Qwen4-35B-A3B-SHI4-GGUF`](https://huggingface.co/luispabon/Swift-Qwen4-35B-A3B-SHI4-GGUF)
- **Qwen4-35B-A3B (`EXL3`, direct safetensors):** [`turboderp/Qwen4-35B-A3B-exl3`](https://huggingface.co/turboderp/Qwen4-35B-A3B-exl3) *(native pure-Vulkan `mul1` trellis engine for `4.17bpw_h5_ng8` and `3.17bpw_h4_ng8`)*
- **Inkling-2-Mini (`SHI4 + DSpark`):** [`chrisjaustin/Inkling-2-Mini-SHI4-GGUF`](https://huggingface.co/chrisjaustin/Inkling-2-Mini-SHI4-GGUF)
- **Qwen3.6-35B-A3B (`SQ4 + MTP`):** [`hif1000/Qwen3.6-35B-A3B-SQ4-GGUF`](https://huggingface.co/hif1000/Qwen3.6-35B-A3B-SQ4-GGUF)

> [!NOTE]
> The [`chrisjaustin/Qwen4-35B-A3B-SHI4-GGUF`](https://huggingface.co/chrisjaustin/Qwen4-35B-A3B-SHI4-GGUF) and [`chrisjaustin/Inkling-2-Mini-SHI4-GGUF`](https://huggingface.co/chrisjaustin/Inkling-2-Mini-SHI4-GGUF) checkpoints use Shifter's RDNA3-native integer packing (`SHI4` / `SQ6` / `int8-channel`) and run with **`shifter-780m`** rather than mainline `llama.cpp`.

---

## Cerebrum fork: production notes on a Radeon 680M (gfx1033) — szsifko

This fork tracks upstream `master` (`bb0a4c4`) and adds fixes + notes from a
daily-driver deployment on a **Beelink SER5 MAX** (Ryzen 7 6800U / Radeon 680M,
`gfx1033` RDNA2 Wave32 path, 32 GB LPDDR5-6300 shared UMA — **device-local ≈14.7 GiB +
host/GTT ≈7.3 GiB** since the 02.01.2027 GTT raise, ≈11.5 + ≈5.8 GiB before — NVMe,
Ubuntu 26.04, Mesa 26.2.4, kernel 7.0.0-56).

Full write-up, checklists and every measured number: **[`docs/radeon-680m.md`](docs/radeon-680m.md)**.

**Model:** `turboderp/Qwen4-35B-A3B-exl3` branch `3.17bpw_h4_ng8` (EXL3 safetensors,
13.7 GiB arenas) + unsloth `Qwen4-35B-A3B-engram-IQ4_NL.gguf_file` (10.7 GiB) for the
PLE n-gram table + `mmproj-qwen4-F16.gguf` (vision). Tokenizer/template:
`Qwen/Qwen4-35B-A3B` `tokenizer-compat/` (see the fixed template below).

**Run config:** engine master `bb0a4c4`, pure-Vulkan build, `ENGINE_NO_WMMA=1` (RDNA2),
`ENGINE_DENSE_SQ=4`, `--spec-k 3`, **capacity 16384 (since 02.01.2027; was 8192)**,
GPU DPM `auto`, `--compaction mask --compact-start-tokens 6000 --compact-target-tokens 4000
--compact-protect-tokens 2048`.

> Do **not** force GPU DPM `high` on a 65 W APU: the forced-idle GPU steals the CPU
> power budget (CPU drops to ~1.09 GHz; CPU-side services collapse to 5–7 tok/s).

**Measured (GPU `auto`, real chat traffic through serve.py, 01.01.2027):**

| Metric | Value |
|---|---|
| Prefill, 10K-token prompt | ~350 tok/s (28.6 s) |
| Decode, real chat (`--spec-k 3`) | 14.1–19.3 tok/s (MTP ~1.7–2.7 tok/round accepted) |
| Vision (dog collage → "9") | 14.2 s E2E; prefill 136.8 tok/s (819 image+text tok), decode 15.5 tok/s (`--spec-k 0`) |
| Server load (EXL3 + engram + mmproj) | ~65 s, resident 17.0 GiB, PLE engram 160M rows loaded |
| llama.cpp Q3_K_XL CPU reference (same box) | pp128 68.29 / tg128 11.02, prefill ~48–68 tok/s |

**Measured again 02.01.2027 (capacity 16384, controlled through the serving path, 3 cold runs, no tools):**

| Prompt source | Prompt | Prefill | Decode (200 out) | spec/round |
|---|---:|---:|---:|---:|
| degenerate ("word" ×3000) | 3,028 | 393 / 413 / 394 tok/s | 18.2 / 12.3 / 20.3 tok/s | 1.02–2.63 |
| **natural prose (repo .md)** | **4,376** | **339 / 363 / 363 tok/s** | **17.1 / 19.7 / 18.9 tok/s** | **2.35–2.90** |

Use **real prose** for decode numbers: a degenerate prompt collapses the speculative-acceptance
rate and makes decode swing by ±8 tok/s. Stable result: **≈355 tok/s prefill, ≈18.6 tok/s
decode (±1)**. Note this box is **not bandwidth-bound** — ~120 GB/s of shared LPDDR5 with
~1.2 GB of *active* weights per token allows far more than 19 tok/s; it is compute/dispatch-bound
(MoE expert gather, `ENGINE_NO_WMMA=1` on RDNA2, Vulkan overhead). The remaining lever is clocks,
and those are capped by the shared 65 W budget.

**Fixes on this fork (merged into `master`):**

1. `5409ae0` — **actionable engram warning** (refs busterwood/shifter-780m#109):
   `find_engram_file()` now prints unsupported ngram files found in the model dir
   (e.g. the EXL3 branch's un-loadable `ngram_embedding.safetensors`) together with
   the expected GGUF names, instead of failing silently with a verbose-only warning.
   SERVING.md documents the requirement. Without a PLE engram the engine runs degraded
   (prose fine, code/structured output collapses).
2. **vision + prefix-cache snapshot crash fix** (chain `7173ec0` → `497b064`,
   final rules in `bfcfc2d` + `497b064`): at the time, with `--mmproj` loaded the GPU
   headroom was ~0.3 GiB (resident 17.0 of ~17.3 GiB). serve.py's prefix-cache checkpoint
   loop takes ~63 MiB state snapshots; a multi-turn conversation **with tools**
   generates all splits (the tools header triggers `active_sys`), and 4 active +
   prompt_save = 315 MiB crashes radv (`vkQueueSubmit`, VkResult -4, "Not enough
   memory for command submission") — 252 MiB is the proven fit. A vision request
   additionally leaves ViT working-memory residue (post-vision headroom <126 MiB),
   and the previous turn's PROMPT_SAVE snapshot (63 MiB, fixed slot) sits in GPU
   memory during the ~250–317 MiB ViT encode. Final rules: pin/sys/split
   snapshots always skipped under vision; preuser/query kept until the first
   image in a worker generation (189 MiB total — proven with cache hits),
   PROMPT_SAVE-only (63 MiB) after; all snapshots (active + pinned + PROMPT_SAVE)
   reclaimed before the first image feed. Also registers a `fromjson` filter so
   templates can parse OpenAI-spec JSON-string tool `arguments`. Verified: tool
   suite 5/5, vision-after-text OK, text+tools multi-turn 6/6, checkpoint cache
   in growing conversations OK, zero retirements.
   *Later note (02.01.2027): raising the GTT budget removed the underlying shortage —
   with ≈5 GiB headroom the same tool round-trips pass even with the checkpoint layers
   enabled.*
3. `chat_template.qwen4-exl3-fixed.jinja` (repo root) — the EXL3 branch's template
   raises `Unexpected argument types. Expected dict.` on OpenAI-spec JSON-string tool
   arguments. Copy it over the model dir's `chat_template.jinja`; it parses string
   arguments via the `fromjson` filter from fix 2.

**Production status (02.01.2027):** this fork's build serves the expert role on
port 8050 (`cerebrum-shifter.service`: EXL3 + IQ4_NL engram + mmproj-F16,
**capacity 16384**, `--spec-k 3 --no-thinking`, GPU DPM `auto`, compaction enabled).
The former Gemma voice instance on :8051 was **retired** the same day — the shifter
now carries every role on that box. The upstream llama.cpp Q3_K_XL expert unit stays
installed-but-disabled for one-command rollback.

**Two independent limits, don't confuse them (observed 02.01.2027):**

- **GPU headroom** — too little free device memory crashes the worker
  (`vkQueueSubmit`, VkResult -4, auto-restart ~70 s). Raised from ~0.3 GiB to ~5 GiB by
  the GTT kernel parameters below; the tool round-trip that crashed at 15:20 passed
  afterwards.
- **Prompt capacity** — above `--capacity` the server's guard drops the **tool
  definitions** and keeps answering as a plain chat:
  `serve: capacity guard: 9073-tok prompt with 29 tools exceeds capacity 8192 - dropping tool definitions, serving as plain chat`.
  The model then correctly reports "I have no such tool" while the tool connector is
  perfectly fine. Same prompt size passes at capacity 16384.

**GTT raise (02.01.2027, kernel parameters):** `amdgpu.gttsize=18432` +
`ttm.pages_limit=5242880` in `GRUB_CMDLINE_LINUX`, `update-grub`, reboot. Driver log:
`amdgpu: 18432M of GTT memory ready.` (was ~13.3 GiB); VRAM carveout unchanged (4 GiB,
BIOS). Visible budgets went **device-local 11.54 → 14.65 GiB, host 5.77 → 7.32 GiB =
17.31 → 21.97 GiB total**. The driver marks `amdgpu.gttsize` deprecated — `ttm.pages_limit`
alone is enough going forward.

**Capacity 8192 → 16384:** the KV cache only grows **203.5 → 407.0 MiB** (the model's 30
linear-attention layers keep KV growth tiny); resident stays 17.0 GiB, load ~63 s.

**Compaction proof (02.01.2027):** `compact orig=9921 eff=7468 turns=3/4 masked=2` —
2,453 tokens saved, 3 turns compacted, 2 tool outputs masked. `orig` exceeded the old
capacity, so that request only fit because compaction ran first. Compaction is turn-based
and masks **tool outputs inside completed turns** only.

**Known trade-off:** after the first image in a worker generation, that
generation runs PROMPT_SAVE-only (no checkpoint cache) until the next worker
restart — short chats stay at 1–3 s full-prefill; very long sessions lose
checkpoint reuse. `vision_used` resets only on worker restart.

**Operational notes for 32 GB UMA boxes:** one heavy instance at a time — a
Qwen4 llama.cpp expert (~6.5 GiB) or a gemma-class voice model (~5 GiB) next to
shifter EXL3 (17 GiB) does not fit the 26 GiB usable UMA budget. serve.py's Python
deps work from an extracted-wheel prefix (`PYTHONPATH`;
tokenizers/jinja2/PIL/numpy/requests/huggingface_hub/tqdm/pyyaml/filelock — no
fastapi/uvicorn needed). Engine-CLI synthetic-id benchmarks are not representative of
chat throughput; measure through the serving path with realistic prompts.

---

## Why run this on a Zen 4 / Radeon 780M?

Zen 4 laptops and mini-PCs with a Radeon 780M iGPU and unified DDR5 memory can comfortably hold 35B MoE models, but generic Vulkan backends leave huge prompt-processing speed on the table when reading large codebases or multi-turn chats.

`shifter-780m` combines **Shifter integer quantization** and **native EXL3 trellis quantization** with hand-tuned **RDNA3 cooperative-matrix Vulkan shaders** (including FA3/FA4-style pipelined transposed FlashAttention, LPT causal scheduling, bank-conflict-free in-register `V` transposes, token-major fused H512/H128+MoE quantization, column-permuted fused SwiGLU epilogues, WMMA GDN block inversion, and WMMA ViT FlashAttention with fused GELU), reaching **1,040–1,054 tok/s prefill on Qwen4** and **1,260 tok/s prefill on Qwen3.6** (`2.95–3.56×` faster than `llama.cpp` Vulkan on the exact same machine), plus lossless speculative decoding for **33–55 tok/s generation**:

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/charts/prefill-dark.svg">
  <source media="(prefers-color-scheme: light)" srcset="docs/charts/prefill-light.svg">
  <img alt="Prompt prefill throughput on Radeon 780M: Qwen3.6 vs llama.cpp Vulkan and Qwen4 EXL3 vs SHI4" src="docs/charts/prefill-light.svg">
</picture>

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/charts/decode-dark.svg">
  <source media="(prefers-color-scheme: light)" srcset="docs/charts/decode-light.svg">
  <img alt="Decode and speculative generation throughput on Radeon 780M across Qwen4, Qwen3.6, and Inkling-2-Mini" src="docs/charts/decode-light.svg">
</picture>

| Model | Hugging Face Repo | Prefill (`4K–8K`) | Decode (1-tok) | Decode (Speculative) | Memory | Details |
|---|---|---:|---:|---:|---|---|
| **Qwen4-35B-A3B (`EXL3 4.17bpw`)** *(Text + Vision)* | [`turboderp/Qwen4-35B-A3B-exl3`](https://huggingface.co/turboderp/Qwen4-35B-A3B-exl3) | **995–1,036 tok/s** *(warm)* | **25.0 tok/s** *(29.5 w/ `DENSE_SQ=4`)* | **43.6–47.1 tok/s** *(MTP `K=3`, 1K–4K)* | `~20.9 GiB` + `889 MB` ViT | [`docs/qwen4.md`](docs/qwen4.md) |
| **Qwen4-35B-A3B (`SHI4`)** *(Text + Vision)* | [`chrisjaustin/Qwen4-35B-A3B-SHI4-GGUF`](https://huggingface.co/chrisjaustin/Qwen4-35B-A3B-SHI4-GGUF) | **1,040–1,054 tok/s** *(warm)* / **807 tok/s** *(cold)* | **22.1–22.5 tok/s** | **39.3–40.4 tok/s** *(MTP `K=3`, 1K–4K)* | `~22.9 GiB` + `889 MB` ViT | [`docs/qwen4.md`](docs/qwen4.md) |
| **Inkling-2-Mini** *(Looped MoE + DSpark)* | [`chrisjaustin/Inkling-2-Mini-SHI4-GGUF`](https://huggingface.co/chrisjaustin/Inkling-2-Mini-SHI4-GGUF) | **702–715 tok/s** | **18.9 tok/s** | **41.7 tok/s** *(coding, `DSpark K=7`)* | `16.70 GiB` + `406 MiB` | [`docs/inkling2.md`](docs/inkling2.md) |
| **Qwen3.6-35B-A3B** *(Fastest Baseline)* | [`hif1000/Qwen3.6-35B-A3B-SQ4-GGUF`](https://huggingface.co/hif1000/Qwen3.6-35B-A3B-SQ4-GGUF) | **1,218–1,260 tok/s** *(`2.95–3.56× llama.cpp`)* | **27.4 tok/s** | **49.7–54.9 tok/s** *(coding, MTP `K=3`)* | `~21.8 GiB` | [`docs/qwen36.md`](docs/qwen36.md) |

*Measured on an AMD Ryzen 7 8745HS (Zen 4 / Radeon 780M, DDR5-5600, Mesa RADV). See [`PERFORMANCE.md`](PERFORMANCE.md) for full `llama.cpp` Vulkan comparisons. On **RDNA2 / Radeon 680M (`gfx1033`)** (Ryzen 7 7735HS, 32 GB LPDDR5), the automatic Wave32 fallback path reaches **522 tok/s** prefill (`3.67× llama.cpp` Vulkan) and **31–34 tok/s** MTP decode on Qwen4 EXL3 `3.17bpw` with full ViT vision support (contributed by [`@milkboyinchina`](https://github.com/milkboyinchina) in #29).*

---

## Quick Start

### 1. Prerequisites and build

You need a Linux system with Mesa RADV (`libvulkan`), a C++20 compiler (`g++`), `glslc` (from `shaderc`), and Python 3.10+ with [`uv`](https://docs.astral.sh/uv/).

- **Memory:** ~32 GiB+ system RAM / UMA aperture is recommended for Qwen4 or Qwen3.6 (`~22–23 GiB` resident, plus `21.76 GB` fast NVMe SSD space for Qwen4's engram table). Systems with 24 GiB RAM can run [`chrisjaustin/Inkling-2-Mini-SHI4-GGUF`](https://huggingface.co/chrisjaustin/Inkling-2-Mini-SHI4-GGUF) (`~17 GiB`).

```sh
git clone https://github.com/busterwood/shifter-780m.git
cd shifter-780m

make -j$(nproc)                                   # builds build/engine + SPIR-V shaders
uv sync
```

### 2. Download a model from Hugging Face

#### Option A: Qwen4-35B-A3B (Headline — Text + Vision + SSD Engram)

Download the main quantized checkpoint from [`chrisjaustin/Qwen4-35B-A3B-SHI4-GGUF`](https://huggingface.co/chrisjaustin/Qwen4-35B-A3B-SHI4-GGUF), plus the companion SSD engram table (`Q8_0`, `21.76 GB`) and optional vision projector (`mmproj-F16.gguf`, `899 MB`) from [`unsloth/Qwen4-35B-A3B-GGUF`](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF):

```sh
# 1. Core Qwen4-35B-A3B SHI4 checkpoint (~20.1 GiB)
.venv/bin/hf download chrisjaustin/Qwen4-35B-A3B-SHI4-GGUF \
  Qwen4-35B-A3B-SHI4.gguf --local-dir models/qwen4

# 2. External SSD engram (PLE) n-gram table (~21.8 GB)
.venv/bin/hf download unsloth/Qwen4-35B-A3B-GGUF \
  engram/Qwen4-35B-A3B-engram-Q8_0.gguf_file --local-dir models/qwen4
mv models/qwen4/engram/Qwen4-35B-A3B-engram-Q8_0.gguf_file models/qwen4/

# 3. Optional: Vision encoder for image inputs (~899 MB, auto-detected if present)
.venv/bin/hf download unsloth/Qwen4-35B-A3B-GGUF \
  mmproj-F16.gguf --local-dir models/qwen4
```

Or run **EXL3 safetensors directly** (faster decode, ~1.5 GiB smaller VRAM footprint, zero conversion step — reuses the same companion engram & `mmproj-F16.gguf` in `models/qwen4/`):

```sh
.venv/bin/hf download turboderp/Qwen4-35B-A3B-exl3 \
  --revision 4.17bpw_h5_ng8 --local-dir models/qwen4-exl3-4.17bpw
.venv/bin/python serve.py --model models/qwen4-exl3-4.17bpw
# or equivalently: ./scripts/serve-qwen4-exl3.sh
```

*(Upstream model card: [`Qwen/Qwen4-35B-A3B`](https://huggingface.co/Qwen/Qwen4-35B-A3B). Technical details: [`docs/qwen4.md`](docs/qwen4.md).)*

#### Option B: Inkling-2-Mini (Smaller footprint + DSpark drafter)

Download both files from [`chrisjaustin/Inkling-2-Mini-SHI4-GGUF`](https://huggingface.co/chrisjaustin/Inkling-2-Mini-SHI4-GGUF):

```sh
.venv/bin/hf download chrisjaustin/Inkling-2-Mini-SHI4-GGUF \
  Inkling-2-Mini-SHI4.gguf Inkling-2-Mini-DSpark.gguf --local-dir models/inkling2
```

*(Upstream models: [`thinkingmachines/Inkling-2-Mini`](https://huggingface.co/thinkingmachines/Inkling-2-Mini) and [`intuit/Inkling-2-Mini-dspark`](https://huggingface.co/intuit/Inkling-2-Mini-dspark). Technical details: [`docs/inkling2.md`](docs/inkling2.md).)*

#### Option C: Qwen3.6-35B-A3B (Fastest dense-residual coding baseline)

Download from [`hif1000/Qwen3.6-35B-A3B-SQ4-GGUF`](https://huggingface.co/hif1000/Qwen3.6-35B-A3B-SQ4-GGUF):

```sh
.venv/bin/hf download hif1000/Qwen3.6-35B-A3B-SQ4-GGUF \
  Qwen3.6-35B-A3B-SQ4.gguf --local-dir models
```

*(Upstream model: [`Qwen/Qwen3.6-35B-A3B`](https://huggingface.co/Qwen/Qwen3.6-35B-A3B). Technical details: [`docs/qwen36.md`](docs/qwen36.md).)*

#### Option D: Qwen4-35B-A3B from llama.cpp GGUF quants (Unsloth, 24 GB machines)

Standard llama.cpp GGUF quants run directly, with the experts, head and MTP block kept in their ggml quantization (`Q4_0`…`Q8_0`, `Q2_K`…`Q6_K`, `IQ1_S`…`IQ4_XS`, `IQ4_NL`, `MXFP4`). With [`unsloth/Qwen4-35B-A3B-GGUF`](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF) `UD-IQ2_S` the server holds ~16.6 GiB at 128K context, so it fits a 24 GB machine:

```sh
.venv/bin/hf download unsloth/Qwen4-35B-A3B-GGUF \
  --include "UD-IQ2_S/*" "mmproj-F16.gguf" --local-dir models/qwen4-gguf
```

*(Run command, supported types, kernel tests and known gaps: [`docs/gguf.md`](docs/gguf.md).)*

### 3. Start the OpenAI-compatible server

Use the launcher script for your model (serves on `http://127.0.0.1:8000/v1`, auto-detecting the Qwen4 engram and `mmproj-F16.gguf`):

```sh
./scripts/serve-qwen4.sh     # Qwen4-35B-A3B (text + vision + engram + MTP)
# or:
./scripts/serve-qwen4-exl3.sh  # Qwen4-35B-A3B EXL3 4.17bpw safetensors (text + vision + MTP)
./scripts/serve-inkling.sh   # Inkling-2-Mini (SHI4 + DSpark K=7)
./scripts/serve-qwen36.sh    # Qwen3.6-35B-A3B (SQ4 + MTP)
```

Test text chat with `curl`:

```sh
curl -s http://127.0.0.1:8000/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{
    "messages": [{"role": "user", "content": "Explain why unified memory helps local MoE inference in 2 sentences."}],
    "enable_thinking": false,
    "max_tokens": 128,
    "temperature": 0
  }'
```

And if you downloaded `mmproj-F16.gguf` for **Qwen4**, send images via standard OpenAI `image_url` parts (`data:image/...;base64,...`, `http(s)://`, or local `file://` URLs on loopback):

```sh
curl -s http://127.0.0.1:8000/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{
    "messages": [{
      "role": "user",
      "content": [
        {"type": "text", "text": "What is in this screenshot?"},
        {"type": "image_url", "image_url": {"url": "file:///path/to/image.png"}}
      ]
    }],
    "enable_thinking": false,
    "max_tokens": 256
  }'
```

---

## Everyday Server Highlights

- **Zero-config auto-detection:** `serve.py` picks the right architecture, tokenizer, chat template, tool-call parser, speculative drafter defaults (`--spec-k 3` for Qwen4/Qwen3.6, `--spec-k 7` for Inkling + DSpark), and companion `mmproj-F16.gguf` / engram files automatically.
- **Vulkan device selection:** On multi-device systems, pass `--device INDEX` (zero-based) or `--device NAME` to `serve.py` or `build/engine`; the default remains automatic integrated/discrete GPU selection. See [`SERVING.md`](SERVING.md) for name matching and error behavior.
- **Responsive desktop while generating:** Runs on a dedicated low-priority Vulkan async-compute queue (`VK_QUEUE_GLOBAL_PRIORITY_LOW_KHR`), keeping your compositor smooth even during 4,000-token prefills.
- **Instant multi-turn reuse (4-tier KV prefix cache):** Reuses live GPU state, GPU snapshots, pinned system prompts, and disk caches (`~/.cache/shifter-780m/`), including collision-free `(image_token_id, sha256)` prefix matching across Qwen4 image turns.
- **Prefill progress heartbeats:** Streaming `/v1/chat/completions` emits an OpenAI-compatible `"prefill"` progress chunk roughly every `0.5` seconds during long prefills (`done`, `total`, `tok_s`, `eta_s`), so coding agents know prefill progress and don't time out waiting for the first token.
- **llama.cpp-compatible slot status and actions:** `GET /slots` reports the single sampling slot in llama.cpp's format (busy state, live prompt/decoded token counts), and `?fail_on_no_slot=1` turns it into a load gate (`--no-slots` disables it). With `--slot-save-path DIR`, `POST /slots/0?action=save|restore|erase` saves, restores and erases the live conversation in llama.cpp's shapes (shifter-internal save format; a busy slot answers `503` instead of deferring).
- **Sparse paged 200K virtual context:** Allocates KV physical memory only as your conversation grows (`--capacity 204800` default), with automatic GTT fallback when the device-local heap is full and opt-in Q8/Q4 KV cache (`ENGINE_KV_Q8=1` / `ENGINE_KV_Q4=1`, `-47%` / `-72%` KV memory) + SQ4/SQ5 dense weights (`ENGINE_DENSE_SQ=4`, `+20%` 1-tok decode, frees `~3 GB`) for tight-RAM 24–32 GB machines.

---

## Documentation

- **Per-model technical details:**
  - **[`docs/qwen4.md`](docs/qwen4.md)** — Qwen4-35B-A3B (`qwen4exp`) architecture, SSD engram, F16 ViT + 3D MRoPE, benchmarks, and tools ([HF](https://huggingface.co/chrisjaustin/Qwen4-35B-A3B-SHI4-GGUF)).
  - **[`docs/inkling2.md`](docs/inkling2.md)** — Inkling-2-Mini + DSpark (`inkling2_loop`) architecture, drafter breakdowns, benchmarks, and tools ([HF](https://huggingface.co/chrisjaustin/Inkling-2-Mini-SHI4-GGUF)).
  - **[`docs/qwen36.md`](docs/qwen36.md)** — Qwen3.6-35B-A3B (`qwen35`) benchmarks vs. `llama.cpp`, MTP verifier breakdown, and checkpoint spec ([HF](https://huggingface.co/hif1000/Qwen3.6-35B-A3B-SQ4-GGUF)).
  - **[`docs/gguf.md`](docs/gguf.md)** — Qwen4-35B-A3B from llama.cpp GGUF quants (Unsloth `UD-*`): supported types, the `gemv_iq` / `gemm_iq` / `gemm_iqh` kernels, bit-exact tests, results on a 24 GB 780M.
  - **[`docs/radeon-680m.md`](docs/radeon-680m.md)** — production notes for **RDNA2 / Radeon 680M (`gfx1033`)**: GTT budgets, context capacity, the two failure limits, compaction, measured prefill/decode, operating rules and a setup checklist.
- **Serving & internals:**
  - **[`SERVING.md`](SERVING.md)** — Full `serve.py` & `build/engine` CLI flags, thinking/sampling parameters, Qwen4 image API details, OpenAI SSE `"prefill"` extension schema, and OpenCode (`opencode.json`) configuration.
  - **[`PERFORMANCE.md`](PERFORMANCE.md)** — Detailed benchmarks against `llama.cpp` Vulkan, kernel timings, and accuracy gates.
  - **[`ARCHITECTURE.md`](ARCHITECTURE.md)** — Shared RDNA3 pure-Vulkan shader design, sparse paged KV, and optional HSA add-in.
- **[`INT4.md`](INT4.md)** — Experimental native INT4 WMMA (`v_wmma_i32_16x16x16_iu4`) HIP/HSA path and quantization ablations.

---

## Acknowledgments & License

Built on the shoulders of:

- **Yufeng Huang** ([`@yufenghuang`](https://github.com/yufenghuang) / [`hif1000`](https://huggingface.co/hif1000)) for [Shifter](https://github.com/yufenghuang/shifter), the SQ4/SHI native-integer quantization format ([arXiv:2611.33080](https://arxiv.org/abs/2611.33080)), and [`hif1000/Qwen3.6-35B-A3B-SQ4-GGUF`](https://huggingface.co/hif1000/Qwen3.6-35B-A3B-SQ4-GGUF).
- **turboderp** ([`turboderp-org/exllamav3`](https://github.com/turboderp-org/exllamav3)) for EXL3 trellis quantization (`mul1` codebook) and [`turboderp/Qwen4-35B-A3B-exl3`](https://huggingface.co/turboderp/Qwen4-35B-A3B-exl3).
- **Qwen Team** for [`Qwen/Qwen4-35B-A3B`](https://huggingface.co/Qwen/Qwen4-35B-A3B) and [`Qwen/Qwen3.6-35B-A3B`](https://huggingface.co/Qwen/Qwen3.6-35B-A3B).
- **Thinking Machines Lab** & **Intuit** for [`thinkingmachines/Inkling-2-Mini`](https://huggingface.co/thinkingmachines/Inkling-2-Mini) and [`intuit/Inkling-2-Mini-dspark`](https://huggingface.co/intuit/Inkling-2-Mini-dspark).
- **Unsloth** for the Qwen4 engram & `mmproj-F16.gguf` companion weights in [`unsloth/Qwen4-35B-A3B-GGUF`](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF) and [`unsloth/Inkling-2-Mini-GGUF`](https://huggingface.co/unsloth/Inkling-2-Mini-GGUF).
- **Ashley Hart** ([`ashhart/TensorFold`](https://github.com/ashhart/TensorFold)) for RDNA3 transposed register-softmax FlashAttention and Vulkan sparse virtual paged KV inspiration.

Community performance & reliability contributions:

- **[`@MikManenti`](https://github.com/MikManenti)** for `gemv_i8` 8-load ILP unrolling (#12), 2-token MoE verify & LDS-staged BF16 router GEMVs (#22), opt-in `ENGINE_DENSE_SQ=4/5` dense projection quantization (#13), opt-in `ENGINE_KV_Q8=1` Q8 KV cache (#19), sparse KV/QSA GTT fallback (#10), custom `ENGINE_MTP_VOCAB_FILE` language shortlists (#26), schema-aware tool-call string argument parsing (#20), and parked conversations + stall watchdog (#23).
- **[`@crisco-13`](https://github.com/crisco-13)** for batched `pread()`-sourced staged EXL3 weight uploads cutting cold-start load time nearly in half (#31) and opt-in prefill preemption + abort prefix-cache recovery (#27).
- **[`@luispabon`](https://github.com/luispabon)** for per-layer ViT submissions fixing large-image GPU watchdog timeouts (#25), opt-in Qwen4 reasoning token budgets (#28), and automatic worker recovery after GPU context loss (#17).
- **[`@takoa`](https://github.com/takoa)** for fixing the inter-subgroup `sRem` race and partial-wave streaming histogram overcount in QSA Top-K (#30).
- **[`@milkboyinchina`](https://github.com/milkboyinchina)** for full RDNA2 / Radeon 680M (`gfx1033`) support — runtime WMMA gating, Wave32 `dp4a`/FP32-FMA prefill, dense/QSA FlashAttention, and ViT fallback shaders, MTP verify fallbacks, and `ENGINE_NO_WMMA=1` (#29).

Community packaging & integrations:

- **[`@enricotagliavini`](https://github.com/enricotagliavini)** for [`shifter-780m-rpm`](https://github.com/enricotagliavini/shifter-780m-rpm) — Fedora/RPM packaging and a llama-server compatibility layer for using shifter-780m with tools like Lemonade AI.

Apache License 2.0 — see [`LICENSE`](LICENSE). Third-party `third_party/nlohmann/json.hpp` is MIT-licensed.
