# Radeon 680M (gfx1033) production notes — Qwen4-35B-A3B EXL3

Companion to [`radeon-780m.md`](radeon-780m.md). Everything here was measured on a
**Beelink SER5 MAX** (Ryzen 7 6800U, Radeon 680M, `gfx1033` RDNA2 Wave32 path, 32 GB LPDDR5-6300
**soldered** shared UMA, NVMe, Ubuntu 26.04, Mesa 26.2.4, kernel 7.0.0-56) running the pure-Vulkan
build with `ENGINE_NO_WMMA=1`.

Model: `turboderp/Qwen4-35B-A3B-exl3` branch `3.17bpw_h4_ng8` (13.7 GiB arenas) + unsloth
`Qwen4-35B-A3B-engram-IQ4_NL.gguf_file` + `mmproj-qwen4-F16.gguf`. Config: `ENGINE_DENSE_SQ=4`,
`--spec-k 3`, capacity 16384, GPU DPM `auto`.

All numbers are measured **through the serving path with real chat requests**. Engine-CLI runs over
synthetic continuations are not representative — degenerate token streams produce pathological expert
routing and wrong decode figures.

---

## 1. Raise the GTT budget first — it is the single biggest win

Out of the box on a 32 GB UMA mini-PC the engine reports **device-local ≈11.5 GiB / host (GTT)
≈5.8 GiB ≈ 17.3 GiB total**, while the model's resident footprint is **17.0 GiB**. That is ~0.3 GiB
of headroom.

**Symptom of the shortage:** tool-result round-trips (assistant `tool_calls` + `tool`-role message in
the history) crash the worker:

```
radv: Not enough memory for command submission.
vkQueueSubmit failed: VkResult -4
```

the worker retires and is auto-restarted (~70 s of downtime, model reload). Note it happens **below**
the configured capacity — this is device memory, not prompt length.

**Fix — kernel parameters, no BIOS trip needed:** add to `GRUB_CMDLINE_LINUX`

```
amdgpu.gttsize=18432 ttm.pages_limit=5242880
```

then `sudo update-grub` and reboot. Result:

- `amdgpu: 18432M of GTT memory ready.` (was ~13.3 GiB)
- Budgets become **device-local 14.65 GiB / host 7.32 GiB = 21.97 GiB total (+4.66 GiB)**
- The same tool round-trips that crashed before now pass

The driver marks `amdgpu.gttsize` deprecated and asks for `ttm.pages_limit` — set both once, then
`ttm.pages_limit` alone is enough. On a 32 GB box keep the total below ~22 GiB (the OS needs room).

**Optional:** shrink the BIOS/UMA carveout (commonly 4 GB) to 512 MB–2 GB for ~2–3.5 GiB of extra
system RAM. Most mini-PCs have no BMC/IPMI, so this is a physical trip.

---

## 2. Capacity 8192 → 16384 is nearly free on this model

```
kv 203.5 MiB (8192 pos, sparse paged)   →   kv 407.0 MiB (16384 pos, sparse paged)
```

Doubling the window costs **+203.5 MiB** only — 30 of the model's 40 layers use linear attention
(GDN), so KV grows slowly. Resident stays 17.0 GiB, load ~63 s. With ~22 GiB of budget this is the
easiest large configuration win.

---

## 3. Two independent limits — don't confuse them

| Limit | What happens | Fix |
|---|---|---|
| **GPU headroom** | worker crash `vkQueueSubmit failed: VkResult -4`, auto-restart ~70 s | GTT (§1) |
| **Prompt capacity** | the server drops **tool definitions** and answers as a plain chat | raise `--capacity` or attach fewer tool schemas |

```
serve: capacity guard: 9073-tok prompt with 29 tools exceeds capacity 8192 - dropping tool definitions, serving as plain chat
```

After that the model correctly says "I have no such tool" **while the tool connector is perfectly
fine**. Tool schemas are cheap individually but add up: a plain chat can attach >25 of them, and 25–29
schemas plus a long conversation hits a 8192 window before you expect it.

---

## 4. Compaction: it works — mind the defaults

Compaction is **turn-based** and masks **tool outputs inside completed turns** only. The active (last)
turn is never touched, and it declines when the saving would be below `--compact-min-savings`.

Proof from a real chat:

```
chat: 7468 prompt …, compact orig=9921 eff=7468 turns=3/4 masked=2
```

2,453 tokens saved, 3 turns compacted, 2 tool outputs masked — and `orig=9921` exceeded the old
capacity, so that request only fit **because** compaction ran first.

**Gotcha that cost hours:** `--compact-protect-tokens` must stay **below** the capacity. Its default
sits far above a small window, so every prompt lands inside the protected window, nothing is ever
maskable, and the log still looks healthy (`masked=0`, `orig == eff`).

Working set here:

```
--compaction mask --compact-start-tokens 6000 --compact-target-tokens 4000 --compact-protect-tokens 2048
```

---

## 5. Bench numbers (through the serving path, GPU DPM `auto`)

Three cold runs per variant, run marker at the front of the prompt so the prefix cache cannot help:

| Prompt source | Prompt | Prefill | Decode (200 out) | spec / round |
|---|---:|---:|---:|---:|
| degenerate ("word" ×3000) | 3,028 | 393 / 413 / 394 tok/s | 18.2 / 12.3 / 20.3 tok/s | 1.02 – 2.63 |
| **natural prose** | **4,376** | **339 / 363 / 363 tok/s** | **17.1 / 19.7 / 18.9 tok/s** | **2.35 – 2.90** |

**Use real prose for decode numbers.** A degenerate prompt collapses the speculative-acceptance rate
and makes decode swing by ±8 tok/s.

Stable result on this box: **≈355 tok/s prefill, ≈18.6 tok/s decode (±1)**.

Other measured points: ~350 tok/s on a 10K-token prompt, real chat decode 14–19 t/s with `--spec-k 3`,
vision E2E 14.2 s (a new image), prefix-cache hit for a repeated image ~0.45 s, model load ~65 s.

---

## 6. What the numbers say about the hardware

The box is **not bandwidth-bound**: ~120 GB/s of shared LPDDR5 with ~1.2 GB of *active* weights per
token (3B active × 3.17 bpw) would allow far more than 19 t/s. It is **compute/dispatch-bound** —
MoE expert gather, `ENGINE_NO_WMMA=1` (no matrix path on RDNA2) and Vulkan dispatch overhead.

The remaining lever is clocks, and on a 65 W APU they are shared: forcing GPU DPM to `high` lifts
prefill to ~445 tok/s (85 % of the contributor reference) but drops the CPU side to ~1.09 GHz, where
CPU services collapse to 5–7 tok/s. With DPM `auto` (the production setting) there is no conflict.

For scale: a RDNA3 780M box reports ~1,015 tok/s prefill and ~24/~42 tok/s decode (single/MTP) for the
same model family — a 680M reaching ~355/~18.6 sits in the expected generation/bandwidth gap.

---

## 7. Operating rules that cost us time

1. **One heavy model at a time.** 26 GiB of usable UMA cannot hold a 17 GiB EXL3 model *plus* a ~6.5 GiB
   llama.cpp expert *plus* a ~5 GiB voice model. Run one, or pause a neighbour.
2. **Never force GPU clocks** on a shared-power APU (see §6).
3. **Never start a second engine while one is running** — on this box that pushed the amdgpu driver
   into a hang loop and required a hard reset.
4. **Read the startup log.** Optional quality components fail silently: if the PLE n-gram table is not
   found (`ple: no engram file found; PLE injection disabled`), prose still looks fine while code and
   structured output collapse. The EXL3 branch's own `ngram_embedding.safetensors` is *skipped* by the
   loader — download unsloth's GGUF engram under the expected filename instead.
5. **OpenAI-spec tool arguments are JSON strings** — the EXL3 branch's stock chat template raises
   `Unexpected argument types. Expected dict.` Use `chat_template.qwen4-exl3-fixed.jinja` from this
   repo.
6. **Benchmark with realistic prose**, never with repeated filler tokens.

---

## 8. Checklist for a fresh 680M setup

1. Build the pure-Vulkan engine (`make -j$(nproc)`); expect `vk: … int8 dot accelerated 1` at startup.
2. Raise the GTT (§1) **before** you tune anything else; reboot and confirm the new budgets.
3. Download model + engram + `mmproj-F16.gguf`; make sure the engram filename is exactly the one the
   engine searches for.
4. Install the fixed chat template.
5. Start with `--capacity 16384` and the compaction flags from §4.
6. Expect ≈355 tok/s prefill (4.4K prompt), ≈18.6 tok/s decode, working vision.
7. If something breaks, check the log for exactly two strings first: `vkQueueSubmit failed`
   (memory → §1) or `capacity guard` (prompt length → §3).
