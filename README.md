# llm-inference-tuning

A skill that teaches an AI assistant (or a person) a measured method for making a local LLM inference engine faster
on one specific machine and model, without silently changing what the model says.

- `SKILL.md`: the method: correctness gates (token-exact, KLD), A-B-A timing, physical floors (roofline), finding the
  bottleneck, ceiling ("deletion") experiments, configuration before kernels, lossy settings only as switches, upstream
  upgrades, and a devlog of every win and dead end.
- `references/`: formulas and profiler recipes, a catalogue of tuning levers with notes for llama.cpp, vLLM, SGLang,
  Ollama, LM Studio, ExLlama, TensorRT-LLM, MLX and Basalt, a full worked case study, a devlog template.
- `scripts/`: portable tools, Python 3.9+, standard library only:
  `roofline.py` (decode/prefill floors, kernel waves), `aba_bench.py` (A-B-A timing through any OpenAI-compatible
  server, optionally starting and stopping each variant), `dist_compare.py` (first divergent token, KLD, top-1
  agreement between two engines), `hw_log.py` (GPU, CPU and RAM log with per-window means, peaks and energy).
  Run any of them with `--help`.

## Using it

- **Claude (apps, Claude Code):** upload `dist/llm-inference-tuning.skill` where you manage skills, or add this folder
  as a skill. It triggers when you ask to speed up, tune, profile or benchmark an inference engine.
- **Any other LLM:** give it `SKILL.md` as a system prompt or first message, let it read `references/` when the skill
  points there, and let it run `scripts/` in an environment it can execute in.

## License

MIT, see `LICENSE`.

## Origin

Distilled from tuning a fork of the Basalt engine for one RTX 5060 Ti and one MoE model (agent sessions 31% shorter,
structured output +95%, output bit-identical to the official engine); see `references/case-study-kiln.md`. The numbers
there describe that machine only.

---

# llm-inference-tuning（中文简介）

一套让 AI 助手（或你自己）按测量一步步把本机大模型推理引擎调快、同时不悄悄改变模型输出的方法：先定正确性标准，A-B-A
交替测速，算物理下限，找瓶颈，估上限，先调配置再改内核，有损设置只做开关，并把每一次收益和每一个死胡同都记进开发日志。
`scripts/` 里的 4 个工具只依赖 Python 标准库，任何机器都能用。Claude 可以直接上传 `dist/llm-inference-tuning.skill`；
其他 LLM 的用法见上文 “Using it”。MIT 许可证。
