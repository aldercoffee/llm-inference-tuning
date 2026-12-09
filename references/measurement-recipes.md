# Measurement recipes

Contents: 1 Floors and formulas · 2 A-B-A and noise · 3 Correctness metrics · 4 Profiling recipes and traps ·
5 Prefill analysis · 6 Energy and the machine · 7 Platform notes

## 1 Floors and formulas

**Decode floor (bandwidth-bound).**
`bytes_per_token ≈ active_params × bits_per_weight / 8 + KV bytes read for the context + per-token side reads`
`floor_ms = bytes_per_token / bandwidth_bytes_per_ms`

- Dense model: active params = all params. MoE: shared params + (experts per token × params per expert) per layer.
- Bits per weight of a quant format includes scales (Q4_K ≈ 4.5-4.8, NVFP4 ≈ 4.5, FP8 = 8 + scales).
- KV read per token grows with context: `2 × layers × kv_heads × head_dim × bytes_per_elem × context` (only for
  full-attention layers; linear-attention / SSM layers read a fixed state).
- Speculative decoding verifies several tokens per weight pass, so tok/s can exceed `1000 / floor_ms`; compare
  *per-step* time with the floor, not tok/s.
- Experts or layers in system RAM: their bytes cross PCIe (or are computed on the CPU) and have their own floor:
  `bytes / PCIe_bandwidth` or `bytes / RAM_bandwidth`.
- `scripts/roofline.py` does the arithmetic.

**Achieved bandwidth of a kernel group** = bytes it must read (from tensor sizes in the model file) ÷ its time. As a
share of peak: ≥ 85% done, 60-80% some room, < 50% clear room.

**Waves.** `blocks_per_wave = SMs × resident_blocks_per_SM`; `waves = ceil(blocks / blocks_per_wave)`. A last wave that
is mostly empty wastes up to one full wave of time for short kernels. Prefer grids that fill whole waves; for tiny
matrices prefer more, smaller blocks so every SM has work.

**Prefill.** Compute floor ≈ `2 × active_params × tokens / FLOPS_at_that_precision`; with offloaded weights, transfer
floor ≈ `offloaded_bytes / PCIe_bandwidth` per pass. Whichever is larger, and how well they overlap, sets the time.

## 2 A-B-A and noise

- Order: A, B, A, B, A, B (≥ 3 rounds). Compare B against the mean of its neighbouring A runs; this cancels slow drift.
- Warm up once before counting (first requests compile graphs, fault pages in, fill caches).
- Decide: gain > max(threshold, spread), spread = the relative range (max − min) / median of a variant's repetitions. Threshold 2-3% for tok/s, 1% for per-step timings that
  the engine reports itself.
- If the A runs move more than ~10% between rounds, the machine is not steady: stop and find out why (Step 9 of the
  skill) instead of concluding anything.
- Fix everything else: same prompts, same max_tokens, same temperature and seed, same context, same power plan, nothing
  else on the GPU. Restart the server between variants the same way each time.
- Prefill prompts need a fresh random marker at the very start, or a prompt cache turns the second run into a cache
  hit. Agent follow-ups are *meant* to hit the cache.

## 3 Correctness metrics

**Token-exact:** greedy (temperature 0) continuations of fixed prompts; report the first index where they differ.

**KLD from top-k logprobs** (what `scripts/dist_compare.py` does): at step t, let P and Q be the two engines'
distributions restricted to the union of their top-k tokens, each renormalised over that set (a token missing from one
side gets that side's smallest listed logprob as an upper bound). `KLD(P‖Q) = Σ p_i (log p_i − log q_i)`. Only steps
before the first divergent token are comparable (after it the contexts differ). Also report top-1 agreement.

Rough reading: 0 = identical; < 1e-4 = numerically different, practically the same; 1e-3 to 1e-2 = small but real
drift; ≥ 0.1 = different choices at near-ties are common.

**Self-check:** compare two captures of the *same* engine (should be 0 or tiny) and of two different quantizations
(should be clearly non-zero). If both read 0, the tool is broken.

**Engines whose output is not deterministic run to run** (adaptive placement, batch-dependent kernels): capture each
side twice; the A-vs-A difference is the noise floor for KLD.

## 4 Profiling recipes and traps

- **Timeline profilers** (Nsight Systems, rocprof, PIX, Instruments): good for GPU busy %, host gaps, kernel counts per
  step. Traps: overlapping kernels (PDL, multiple streams) make per-kernel sums meaningless; graph-node tracing inflates
  launch cost; profile builds may run slower than release.
- **Kernel profilers** (Nsight Compute, Omniperf): replay one kernel many times. They hang on kernels that spin-wait on
  host or CPU-produced data and need GPU counter permission (admin on Windows). Use them on isolated kernels only.
- **The engine's own timers** (stage timings, `timings` in the API response, debug logs) are the most trustworthy for
  "did this change help".
- **Deletion experiments** (see the skill, Step 4): the cheapest profiler of all.
- **Kernel time without counters:** make the work per step constant (one token per window, fixed context), time
  steps, attribute bytes from the model file's tensor table.

## 5 Prefill analysis

Split each prefill (from engine logs or a timeline) into compute, copy, compute∩copy overlap, and idle. Patterns:
- Copy ≫ compute and little overlap → transfer-bound: pinned memory, bigger/fewer copies, keep more weights resident,
  stream earlier (prefetch).
- Compute ≫ copy → compute-bound: precision of the matmuls (int8/fp8 tensor cores), batch/ubatch size.
- Idle gaps at every layer → a host synchronisation per layer; look for a path that avoids it (some engines switch
  strategy above a prompt-length threshold; measure around that threshold).
- Fixed per-request overhead (parsing, tokenizing, prefix matching, restoring a cached state) matters for agent turns;
  measure it with a 1-token prompt.

## 6 Energy and the machine

- `nvidia-smi dmon -s pucmt -d 1`: power (W), GPU/memory temperature, SM %, memory-bus %, memory/core clocks, framebuffer
  MB, PCIe rx/tx MB/s. `nvidia-smi --query-gpu=pcie.link.gen.current,pcie.link.width.current,clocks_event_reasons.active,
  fan.speed,enforced.power.limit --format=csv` adds link, throttle reasons, fan, limit (older drivers:
  `clocks_throttle_reasons.active`).
- Throttle reason bits: 0x4 power cap, 0x8 hardware slowdown, 0x20 software thermal, 0x40 hardware thermal, 0x80 power
  brake. 0x1 is just idle.
- Energy over a window = ∫ power dt (trapezoid over the samples). Report J per token written and J per 1k tokens read.
- A PCIe link resting at Gen 1 while idle is normal; it must reach its full generation under load.
- "99% busy at normal clocks but far below normal power" means the GPU is spinning or waiting, not computing:
  look at host-device hand-offs.

## 7 Platform notes

- **Windows:** hybrid CPUs (P/E cores) — set process affinity to P cores (`SetProcessAffinityMask`, or `start /affinity
  <hexmask>`); `nvidia-smi` is on PATH with the driver; page-locked memory via `cudaHostAlloc` / `cudaHostRegister` was
  1.4x faster to copy from than CUDA's VMM host allocations. Git Bash heredocs may eat backslash sequences; write
  scripts to files. Send non-ASCII request bodies from a UTF-8 file (`curl --data-binary @file`).
- **Linux:** `taskset`/`numactl` for placement; check `cpupower frequency-info`; transparent huge pages can matter for
  large host buffers; `nvidia-smi -pm 1` keeps the driver loaded between runs.
- **macOS / Apple silicon:** unified memory; the GPU's wired-memory limit caps model size; measure with `powermetrics`
  (needs sudo) instead of nvidia-smi.
