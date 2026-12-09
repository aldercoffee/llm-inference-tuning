---
name: llm-inference-tuning
description: >-
  A measured method for making a local LLM inference engine faster on one specific machine and model without
  silently changing what the model says: correctness gates (token-exact, KLD), A-B-A timing, roofline floors,
  bottleneck profiling, ceiling experiments, configuration before kernels, lossy settings only as switches, and a
  devlog of every win and dead end. Includes portable stdlib-Python tools (A-B-A bench, KLD compare, roofline, GPU
  logger). Use it whenever someone wants to speed up, tune, profile, benchmark or fork an inference engine or model
  server (llama.cpp, vLLM, SGLang, Ollama, LM Studio, ExLlama, TensorRT-LLM, MLX, Basalt, custom), asks why tok/s,
  prefill or time-to-first-token is slow, is choosing quantization, KV cache, speculative decoding, offload or
  threads for their hardware, compares two engine builds, or ports tuning to another model or computer, even if they
  only say "make my local model faster".
---

# Tuning a local LLM inference engine

This skill is a method, not a list of magic flags. The same steps found every real gain on a past project (a Basalt
fork for one RTX 5060 Ti and one MoE model: agent sessions 31% shorter, structured output +95%, output bit-identical)
and, just as important, stopped many hours of work on ideas that could only ever give 0.5%. Follow the steps in order;
each one exists because skipping it once cost time or produced a wrong conclusion.

Report to the person in their own language. Keep the numbers, the verdicts and the open decisions in a devlog as you
go (template: `references/devlog-template.md`).

## The two ideas everything rests on

1. **There is a physical floor.** Writing one token reads (roughly) every active weight once from memory, so decode
   time per token ≥ bytes read per token ÷ memory bandwidth. Prefill is the opposite: usually compute- or
   transfer-bound. Compute the floor first (`scripts/roofline.py`). If the engine already runs at 90% of it, kernel work
   can only buy a few percent; if it runs at 40%, there is room. This one number decides where to spend effort.
2. **Configuration beats code.** Where data lives (VRAM / RAM / SSD), which speculative drafter runs, which KV format,
   how many threads on which cores: these choices moved results by 15 to 95%. Hand-tuned kernels moved them by 1 to 3%.
   Search the configuration space before touching code, and touch code only where a measurement shows headroom.

## Step 0: Pin down the job before measuring anything

Ask (or find out) and write down:
- Engine and version, model and quantization, the hardware (GPU, VRAM, memory bandwidth, PCIe link, CPU cores and
  their kinds, RAM, the disk the model and its side files sit on), the OS.
- The **real workload**: short chats, long documents, agent loops (long context, many short turns that reuse the
  cache), structured output, several requests at once. Tune for what the person actually does; a synthetic benchmark
  and real use disagreed by up to 3x on the same settings in the past project.
- What may change: is any change to the model's output acceptable? (Default: no. See Step 1.)
- What must stay free: CPU cores, VRAM for other programs, the person's running server. **Test on a separate port and
  separate data**; never stop, restart or reconfigure the person's running engine or service unless they said you may.
- What you may build, commit, push or delete: ask before anything outward-facing or destructive.

## Step 1: Define "not broken" first

Before the first optimization, capture reference outputs from the unmodified engine:
- **Token-exact check:** fixed prompts, temperature 0 (and, if the engine supports it, a fixed seed with sampling),
  N tokens each. A deterministic change must reproduce them bit for bit.
- **Distribution check:** per-step top-k logprobs; compare with KL divergence (KLD) and top-1 agreement
  (`scripts/dist_compare.py capture` then `compare`). KLD 0 = identical distributions; ~1e-3 is "noticeable"; ≥ 0.1 at
  the first token is a different model as far as a user is concerned.

Why both: tokens can match by luck while probabilities drift; probabilities show how close a lossy setting really is.

Rules that follow from this:
- **Lossless by default.** A change that alters output becomes a switch, off by default, shipped with its measured KLD
  and speed gain. The person decides; say plainly that you cannot tell which variant is "more correct" without a
  higher-precision reference (BF16/FP16 run of the same model).
- **Test the thermometer.** Before trusting any comparison tool, feed it two runs you *know* differ (another
  quantization, another drafter). In the past project the engine's own distribution script reported KLD 0 for
  everything because of an `if logprob > 0` bug (log-probabilities are never positive).
- Some lossless changes still make greedy text diverge (a different speculative drafter changes which near-tie wins;
  a different prefill path changes accumulation order). Expect it, explain it, and fall back to KLD and to "is the
  answer still good" rather than bit-identity for those.

## Step 2: Baseline and measurement discipline

- Measure the untouched engine with the person's settings: decode tok/s per workload, prefill tok/s at several
  prompt lengths, time to first token (TTFT), and for agent-like use the follow-up turn time with a warm cache.
- **A-B-A, at least 3 rounds** (`scripts/aba_bench.py`). Machines drift (clocks, temperature, background programs,
  page cache). One run each of A and B is not evidence. Keep a change only when its gain is larger than both a stated
  threshold (2-3%) and the run-to-run spread (the range of each variant's repetitions).
- Prefer **per-step numbers** when the engine reports them (ms per decode step / verify window, prefill ms). tok/s
  mixes engine speed with content luck (draft acceptance, answer length).
- Record the machine while measuring (`scripts/hw_log.py`): GPU power, clocks, load, temperature, PCIe throughput,
  CPU load. An odd result is usually explained there (power cap, thermal limit, another program on the GPU, a PCIe link
  that dropped to Gen 1).
- A prompt meant to measure prefill must not hit the prompt cache: put a fresh random marker at its very start.
- Write the noise level down (it was 0.1 to 1.2% in the past project). It decides what you can claim.

## Step 3: Find the bottleneck

- Profile one decode step (Nsight Systems / rocprof / Instruments / the engine's own `--profile`-style timers).
  Group the kernels (attention, experts / MLP, projections, output head, norms) and compute each group's **achieved
  bandwidth** = bytes it must read ÷ its time, as a share of peak. Groups near 90% are done; groups at 30-60% are
  candidates. Also look for GPU idle gaps waiting on the host.
- For prefill, split each layer into compute, copy, overlap and idle: is it compute-bound, transfer-bound, or waiting
  on a synchronization?
- For CPU-assisted engines (MoE experts on CPU, offloaded layers): measure how long the GPU waits for the CPU part.
- Profiler traps seen in practice (more in `references/measurement-recipes.md`):
  - With overlapped launches (PDL, streams) per-kernel durations overlap; do not add them up.
  - Node-level CUDA-graph tracing slowed graph launches 10x; trust the engine's own timers.
  - Kernel-replay profilers (Nsight Compute) can hang forever on a kernel that waits for a CPU result, and need admin
    rights for counters on Windows.
- When per-kernel profiling fails, use a geometry trick: make every step read the same weights (e.g. one token per
  window), time it, and compute bytes from the model file's tensor sizes.

## Step 4: Estimate the ceiling before building anything

For each idea, run a **deletion (ceiling) experiment**: skip or stub that part (results wrong, timing right) and
measure. That is the most the idea can ever give. If skipping a stage entirely saves 0.7%, a 2-day rewrite of it is
not worth it. Many engines have experimental flags to skip or reorder stages; otherwise a one-line early return in a
throwaway build is enough. This step killed more ideas than any other in the past project, cheaply.

## Step 5: Search in this order (cheapest, biggest first)

Read `references/tuning-levers.md` for the full catalogue with mechanisms and how to test each. In short:

1. **Data placement.** Anything read every token or every request that lives on SSD → RAM; hot weights → VRAM;
   host buffers the GPU copies from → page-locked (pinned / registered) memory. (Past project: a 10.7 GB side table
   SSD → RAM gave −48% first-read time and +16% decode; pinned host memory gave +42% copy bandwidth.)
2. **Speculative decoding.** Try each drafter the engine offers on each workload; gains are workload-specific
   (structured output +90%, prose ±0 with the same drafter).
3. **KV-cache format and context size.** Smaller KV formats save memory but can be *slower* (extra dequant work) and
   are lossy; only take one when memory is the actual constraint.
4. **Threads and core placement.** On hybrid CPUs, waiting for the slowest thread dominates: pinning to performance
   cores with *fewer* threads was 7-8% faster and freed cores for the person. Also check NUMA and the number of
   request lanes.
5. **The engine's own switches** (scheduling, prefetch, fusion flags). Usually within noise, but each costs one A-B-A.
6. **Launch geometry.** Grid size vs SM count: a kernel with 256 blocks on 36 SMs runs in partial waves; 128 bigger
   blocks ran in one wave (+1.3%). A 257-row matrix split into 65 blocks left SMs idle; one row per block (257 blocks)
   used them all.
7. **Rewriting kernels.** Only where Step 3 showed low bandwidth and Step 4 showed a ceiling worth it. A separate
   project, with its own correctness tests against a reference implementation.

Compiler flags (`-O3` variants, extra vectorization) did nothing for a bandwidth-bound decode; try once, then stop.

## Step 6: Change one thing, gate it, measure it, decide

For every candidate: build → correctness gate (Step 1) → A-B-A (Step 2) → keep only if it is both correct and faster
beyond noise. Write the result in the devlog either way, including **what did not help and by how much**. Dead ends
are the most reusable knowledge: the next model or engine version will tempt you with the same ideas.

## Step 7: Ship it so it can be undone

- Keep the person's previous engine and settings selectable; name builds so the version and the variant are obvious.
- Make machine-specific values configuration (a local, untracked config file), never hard-coded paths, usernames or
  ports in code or tools.
- Verify in the real setting after installing: the process's CPU affinity, a short reply in each language the person
  uses, the decode speed they see.

## Step 8: Upgrading the upstream engine

1. Tag the current state.
2. Import the new upstream release **unmodified**, build it, and confirm it is bit-identical to the official binary
   release. This proves the toolchain before your changes are involved.
3. Re-apply your changes as one three-way-merged diff; resolve conflicts; rebuild.
4. Re-run the full gate and the A-B-A against the *new* official release.
5. Look specifically for upstream behaviour changes that hit this machine (a threshold now computed from measured
   PCIe bandwidth made 2-4k-token reads 18% slower in the past project). Report them; do not silently override
   upstream defaults that change output.

## Step 9: Intermittent problems

When something happens only sometimes (a session suddenly at a third of its speed), set up a logger that records the
machine every few seconds (`scripts/hw_log.py`) and wait for it to happen again. Without a reproduction, do not claim a
change fixed it; write "not reproduced since <date>, cause unknown" instead.

## Reporting

After each chapter of work, report briefly: what changed, the measured before/after with noise, correctness status,
what was tried and dropped, and any decision that is the person's (lossy switches, deletions, pushes). Use the tables
in `references/devlog-template.md`. Present numbers as "on this machine", never as general claims.

## Tools in `scripts/` (Python 3.9+, standard library only, any OS)

| Script | Use |
| --- | --- |
| `roofline.py` | Decode floor (ms/token, tok/s ceiling) from active parameters, bits per weight and bandwidth; wave count for a kernel grid |
| `aba_bench.py` | A-B-A timing through any OpenAI-compatible server: either two running endpoints, or start/stop commands for each variant on one GPU. Streams, uses fresh prefixes for prefill, reports median, spread and the verdict |
| `dist_compare.py` | `capture` greedy tokens and top-k logprobs from an endpoint to JSON; `compare` two captures: first divergent token, mean/max KLD over the shared prefix, top-1 agreement |
| `hw_log.py` | Logs `nvidia-smi dmon` (power, temps, load, clocks, VRAM, PCIe MB/s) plus CPU and RAM to CSV with timestamps; `summary` prints means/peaks and energy for a time window |

Run each with `--help`. They only talk to the endpoints and programs you give them.

## References

- `references/measurement-recipes.md`: formulas (bandwidth, roofline, waves, KLD from top-k), profiler recipes and
  traps, noise handling, energy per token.
- `references/tuning-levers.md`: every lever with mechanism, how to test it, and typical outcome; notes per engine
  family (llama.cpp, vLLM/SGLang, Ollama/LM Studio, ExLlama, TensorRT-LLM, MLX, Basalt).
- `references/case-study-kiln.md`: the full worked example with every number, as a calibration of what to expect.
- `references/devlog-template.md`: the devlog and report format.
