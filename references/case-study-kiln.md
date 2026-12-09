# Case study: "kiln", a fork of the Basalt engine for one machine and one model

A calibration of what each step finds and what gains to expect. Two days of work, December 2026.

## Setup

| | |
| --- | --- |
| Engine | Basalt v0.7.1, later v0.7.2 (C++/CUDA, MoE expert offload to RAM/CPU, speculative drafters) |
| GPU | RTX 5060 Ti 16 GB: 36 SMs, GDDR7 448 GB/s, PCIe 5.0 x8 (measured host→device 25 GB/s) |
| CPU / RAM | i7-12700K (8 P-cores with HT, 4 E-cores), AVX2 only; 64 GB |
| Model | Qwen4-35B-A3B NVFP4 MoE: 256 experts per layer, 8 per token |
| Rules | default output bit-identical to the official engine; lossy changes only as switches; leave 2 P-cores and all E-cores free; A-B-A ≥ 3 rounds |

Physical floor: about 3.1 GB read per token → ≥ 7 ms per decode step at 448 GB/s. Measured single-token verify step:
9.4 ms, GPU busy 92.6% of the time. Conclusion before any change: kernel work can give a few percent at most.

## Results, biggest first

| Rank | Change | Kind | Gain |
| ---: | --- | --- | --- |
| 1 | 10.7 GB n-gram table from SSD to RAM | config | agent session −31%, first 58k read −48%, decode +16% |
| 2 | Drafter MTP → DFlash 2 | config | structured +90%, chat +13%, agent decode +19% |
| 3 | Engine on 6 P-cores, 5 CPU workers instead of 9 (`--keep-cores 2`) | engine | short prefill −3 to −8%, cores freed |
| 4 | Expert host memory: CUDA VMM → `VirtualAlloc` + `cudaHostRegister` | engine | copy 17.7 → 25.1 GB/s, prefill −2-4%, load 14 → 10 s |
| 5 | One kernel in one wave (128 blocks of 64 rows); router one row per block (257 blocks) | engine | verify step −2.9%, decode +1.1-1.6% |

End to end against the official engine with the original config: chat decode +15%, structured +95%, agent session
32.0 → 22.2 s (−31%), engine load 14 → 10 s. All 11 correctness checks bit-identical, KLD 0.

## What did not help (measured)

| Idea | Result |
| --- | --- |
| Extra device vectorization (nvcc) | 0% (bandwidth-bound) |
| Encode once instead of per block (hc down) | ceiling 0.7% (deletion experiment) |
| Smaller launch for a dense kernel | ±0.003 ms, hidden by overlap |
| Stream all experts for every prefill | short prefills 10-25% slower |
| Double prefetch | 0 to 10% slower |
| Drafter as CUDA graph | ceiling 2% |
| Six upstream scheduling flags | all within ±0.5% |
| Route-tail skipping (lossy) | 0.3-2% faster, KLD up to 1.39 |
| 4-bit KV formats (lossy) | 0.6-6.2% *slower* |
| CPU threads 7 → 11 | no change; the CPU pool was 1.1 ms of a 16.8 ms window |

## Measurement traps met

1. Overlapped launches (PDL): per-kernel durations cannot be summed.
2. Graph-node tracing made graph launches 10x slower than real.
3. Nsight Compute hung 70 minutes on a kernel waiting for CPU results; no counters without admin.
4. The engine's distribution script always printed KLD 0 (`if logprob > 0` never true): a broken thermometer.
5. Different drafters make greedy text diverge after a few tokens without anything being wrong.
6. A synthetic benchmark and real agent sessions disagreed by up to 3x on the same settings.

## Upstream upgrade (v0.7.1 → v0.7.2, 443 upstream commits)

Pristine import built bit-identical to the official release; the fork's diff re-applied with one comment-only
conflict; gates passed again. Found: upstream now sets a prefill strategy threshold from measured PCIe bandwidth
(2,048 → 4,096 tokens on this card), making 2-4k-token reads 18% slower here. Lowering it again is 11-22% faster but
changes output (KLD 0.5-1.2) — and the official engine's own output changes as much between its two prefill paths
(KLD up to 4.75), so neither path is provably "right" without a BF16 reference. Kept upstream's default; exposed the
override as a switch for the person to decide.

## Open at the end

An intermittent slowdown (decode at a third of normal speed, GPU 99% busy but at 60-80 W instead of 105-125 W, minutes
to 25 minutes, recovers by itself) was never reproduced after the memory changes: recorded as "cause unknown", not as
fixed. Remaining kernel headroom (two kernel groups at 33-40% of bandwidth, maybe 1.5 ms per token) judged a separate
project.
