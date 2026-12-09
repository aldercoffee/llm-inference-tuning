# Tuning levers

Each lever: what it does, why it can help, how to test it, what happened in practice. Flag names differ between
engines and versions: always confirm with the engine's `--help` / docs for the installed version before using one.

Contents: 1 Data placement · 2 Speculative decoding · 3 KV cache · 4 CPU threads and placement · 5 Concurrency and
batching · 6 Engine switches · 7 Launch geometry · 8 Kernels · 9 Lossy levers · 10 Engine families

## 1 Data placement (usually the biggest win)

| Lever | Why | Test | Seen |
| --- | --- | --- | --- |
| Side tables / caches read every request from SSD → RAM | SSD latency per lookup dwarfs compute | first-read time, TTFT, decode | 10.7 GB n-gram table to RAM: first read −48%, decode +16%, agent session −31% |
| Model file in page cache / `--mlock` / no-mmap | avoid page faults mid-request | first request after start, RSS | depends on free RAM |
| More layers or experts in VRAM (`-ngl`, expert overrides, VRAM budget) | VRAM bandwidth ≫ PCIe or CPU | decode tok/s; watch VRAM headroom | the classic lever for offloaded models |
| Host buffers the GPU copies from: pinned / registered memory | DMA straight from page-locked memory | measured copy GB/s; prefill | 17.7 → 25.1 GB/s; prefill −2-4%; load 14 → 10 s |
| Which experts stay in VRAM (hot-expert caching / adaptive swapping) | MoE routing is skewed | decode on the real workload | engine-specific |

## 2 Speculative decoding

A small drafter proposes several tokens; the big model verifies them in one weight pass. Speed = tokens accepted per
pass ÷ cost of a pass. Lossless when verification is exact (output may still diverge at near-ties, see the skill).
- Try each available drafter (draft model, MTP heads, EAGLE-style, n-gram / prompt-lookup) on **each workload**.
  Structured or repetitive output gains most (+90% seen); free prose gains least (±0 seen).
- Tune draft length / window; engines that size the window from measured timings will pick a different window when
  the base step gets faster, which mixes two effects in tok/s.
- The drafter's own cost: if it takes > 15% of a step, look at it (graphs, smaller drafter).

## 3 KV cache

- Smaller KV formats (8-bit, 4-bit) save VRAM and can enable longer context or more VRAM for weights. They are lossy
  and can be *slower* (dequantization work): 4-bit variants were 0.6-6.2% slower in practice. Take one only when memory
  is the binding constraint, and measure KLD.
- Context length: allocate what is used; a huge KV pool steals VRAM from weights in offloaded setups.
- Prefix / prompt caching: essential for agents and multi-turn chat (follow-up reads of 2k tokens instead of the whole
  history). Measure follow-up TTFT with a warm cache.

## 4 CPU threads and placement

- On hybrid CPUs the slowest thread sets the pace of every synchronised step: pin to performance cores and try *fewer*
  threads (5 workers on 6 P-cores beat 9 workers spread over P and E cores by 7-8% on short prefills).
- Leave cores for the person's other work when they ask; measure the cost (it was zero or negative above).
- More threads than physical cores rarely helps a memory-bound workload.
- NUMA machines: keep the engine and its memory on one node.

## 5 Concurrency and batching

- Request lanes / max sequences: more lanes raise total throughput and lower per-request speed; set from how many
  clients really overlap (usage logs).
- Batch / micro-batch size for prefill: bigger is faster until VRAM runs out; measure prefill at several prompt lengths.
- Continuous batching on servers that support it.

## 6 The engine's own switches

Scheduling, prefetch distance, fusion, overlap flags. Usually within noise (six such flags were all ±0.5% in
practice) but each costs only one A-B-A. Thresholds that switch strategies by prompt length (e.g. "stream every
expert above N tokens") are worth measuring across N; they may also change output (different accumulation path), so
gate them like lossy levers.

## 7 Launch geometry (custom or forked engines)

- Fill whole waves: blocks per kernel vs `SMs × blocks_per_SM` (+1.3% from one wave instead of two).
- Small matrices: one row per block so every SM has work (257 blocks instead of 65).
- Per-kernel launch overhead: CUDA graphs / fused launches, but measure the idle gap first (the ceiling for a drafter
  graph was 2%).
- Compiler flags: try once; bandwidth-bound decode did not care (0%).

## 8 Kernels

Only after Steps 3-4 of the skill show a low-bandwidth group with a worthwhile ceiling. Write against a reference
implementation with its own unit tests, keep bit-identity where the original was deterministic, and treat it as its
own project with its own A-B-A.

## 9 Lossy levers (switches, off by default, person decides)

Routing shortcuts in MoE (skip low-weight experts), relaxed speculative acceptance, KV quantization, lower-precision
weights. Measure speed *and* KLD on the person's prompts; in practice routing shortcuts gave 0.3-2% for KLD up to 1.4
at the worst step — not worth it. Some flags are parsed but ignored for some models: a flag with exactly 0.0% change
and KLD 0 is probably not wired up.

## 10 Engine families (starting points; verify names for the installed version)

- **llama.cpp / llama-server:** `-ngl` (layers on GPU), `-ot`/`--override-tensor` and `--n-cpu-moe` (keep MoE experts on
  CPU while the rest is on GPU), `-t`/`-tb` (threads), `-fa` (flash attention, needed for quantized V cache),
  `-ctk`/`-ctv` (KV types), `-c` (context), `-b`/`-ub` (batch sizes), `-np` (parallel slots), `--mlock`/`--no-mmap`,
  `-md` + `--draft-max`/`--draft-min` (draft model). `/v1/chat/completions` returns `timings` with prompt and predicted
  speeds.
- **vLLM / SGLang:** GPU memory fraction (`--gpu-memory-utilization` / `--mem-fraction-static`), max model length,
  `--kv-cache-dtype fp8`, prefix caching, speculative config (draft model, EAGLE, n-gram), max concurrent sequences,
  tensor parallel size; eager mode (no CUDA graphs) is a debugging setting, usually slower.
- **Ollama / LM Studio:** GPU layer count, context size, thread count, flash attention and KV cache type (Ollama:
  `OLLAMA_FLASH_ATTENTION`, `OLLAMA_KV_CACHE_TYPE`, `OLLAMA_NUM_PARALLEL`), draft model in LM Studio.
- **ExLlamaV2/V3, TabbyAPI:** cache quantization (8-bit / Q4/Q6/Q8), GPU split, speculative draft model.
- **TensorRT-LLM:** most choices are made when building the engine (precision, KV cache type, max batch / tokens);
  rebuild per variant.
- **MLX (Apple):** wired memory limit, quantization bits/group size, prompt cache files.
- **Basalt:** where expert tiers live, `ple-io` (n-gram table in RAM vs SSD), `--drafter` (MTP / DFlash), `--kv`,
  CPU share for prefill, experimental `--exp key=value` flags; `basalt-bench` for fixed tests and `--profile` for stage
  timings.
