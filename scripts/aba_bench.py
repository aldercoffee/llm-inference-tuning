#!/usr/bin/env python3
"""A-B-A speed comparison of two inference-engine variants through an OpenAI-compatible API (standard library only).

Two ways to run:
  1. Both variants already running (two ports):
       python aba_bench.py --a-url http://127.0.0.1:8080 --b-url http://127.0.0.1:8081
  2. One GPU: give start commands; each round starts the variant, waits until it answers, measures, stops it:
       python aba_bench.py --url http://127.0.0.1:8080 \\
         --a-start "llama-server -m model.gguf -ngl 99 --port 8080" \\
         --b-start "llama-server -m model.gguf -ngl 99 -fa on --port 8080"

Workloads (choose with --workloads, comma-separated):
  chat         a question and an answer of --max-tokens tokens (decode speed)
  json         a JSON answer at temperature 0 (draft-friendly decode)
  prefill:N    a new prompt of about N tokens and a short answer (reading speed, time to first token);
               every request starts with a fresh random marker so no prompt cache can shorten it
  file:PATH    each non-empty line of PATH is one prompt

Order per round: A then B (rounds alternate A,B,A,B,... so drift cancels). Each variant gets one uncounted warm-up
request per start. The verdict counts a difference only when it beats --threshold and twice the spread of the
repetitions. Decode speed is the engine's own `timings.predicted_per_second` when it reports one.
"""
import argparse
import json
import os
import random
import signal
import statistics
import subprocess
import sys
import time
import urllib.request

WORDS = ("system memory kernel thread latency cache vector matrix tensor layer token expert router stream queue "
         "buffer graph device host bandwidth compute schedule window draft verify prefill decode context batch "
         "register shared global warp block grid launch fuse scale quant weight bias norm attention head value key "
         "query embed output input sample greedy entropy channel offset stride pointer atomic barrier fence").split()
CHAT = "Explain how a B-tree differs from an LSM tree, with one worked example of each. Write about 500 words."
JSON_PROMPT = ('Return only a JSON array of 30 objects describing fictional books, each with the keys "id" (an integer), '
               '"title", "author", "year" (an integer) and "tags" (an array of three strings). No other text.')


def filler(tokens: int, rng: random.Random) -> str:
    """About `tokens` tokens of varied, non-repeating text (roughly 1.3 tokens per word)."""
    words = [rng.choice(WORDS) for _ in range(int(tokens / 1.3))]
    lines = [" ".join(words[i:i + 14]) + "." for i in range(0, len(words), 14)]
    return "\n".join(lines)


def workloads(spec: str, max_tokens: int):
    out = []
    for w in [x.strip() for x in spec.split(",") if x.strip()]:
        if w == "chat":
            out.append({"name": "chat", "kind": "decode", "prompt": lambda r: CHAT, "max_tokens": max_tokens, "temp": 0.6})
        elif w == "json":
            out.append({"name": "json", "kind": "decode", "prompt": lambda r: JSON_PROMPT, "max_tokens": max_tokens, "temp": 0.0})
        elif w.startswith("prefill:"):
            n = int(w.split(":", 1)[1])
            out.append({"name": f"prefill-{n}", "kind": "prefill", "max_tokens": 8, "temp": 0.0,
                        "prompt": lambda r, n=n: f"[run {r.getrandbits(48):012x}]\n{filler(n, r)}\n\nReply with the single word OK."})
        elif w.startswith("file:"):
            path = w.split(":", 1)[1]
            for i, line in enumerate(l for l in open(path, encoding="utf-8").read().splitlines() if l.strip()):
                out.append({"name": f"file-{i + 1}", "kind": "decode", "prompt": lambda r, t=line: t,
                            "max_tokens": max_tokens, "temp": 0.0})
        else:
            sys.exit(f"unknown workload: {w}")
    return out


def headers(key):
    h = {"Content-Type": "application/json"}
    if key:
        h["Authorization"] = "Bearer " + key
    return h


def model_id(url, key):
    req = urllib.request.Request(url.rstrip("/") + "/v1/models", headers=headers(key))
    data = json.load(urllib.request.urlopen(req, timeout=10))
    return (data.get("data") or [{}])[0].get("id") or "default"


def request(url, key, model, prompt, max_tokens, temp, timeout):
    body = {"model": model, "messages": [{"role": "user", "content": prompt}], "max_tokens": max_tokens,
            "temperature": temp, "seed": 1, "stream": True, "stream_options": {"include_usage": True}}
    req = urllib.request.Request(url.rstrip("/") + "/v1/chat/completions", data=json.dumps(body).encode(),
                                 headers=headers(key))
    t0 = time.perf_counter()
    first = last = None
    chunks, usage, timings = 0, {}, {}
    with urllib.request.urlopen(req, timeout=timeout) as r:
        for raw in r:
            line = raw.decode("utf-8", "replace").strip()
            if not line.startswith("data:"):
                continue
            data = line[5:].strip()
            if data == "[DONE]":
                break
            try:
                ev = json.loads(data)
            except ValueError:
                continue
            for ch in ev.get("choices") or []:
                d = ch.get("delta") or {}
                if d.get("content") or d.get("reasoning_content") or d.get("reasoning"):
                    now = time.perf_counter()
                    first = first or now
                    last = now
                    chunks += 1
            usage = ev.get("usage") or usage
            timings = ev.get("timings") or timings
    out_toks = usage.get("completion_tokens") or chunks
    ttft = (first - t0) if first else None
    client = (out_toks - 1) / (last - first) if first and last and last > first and out_toks > 1 else None
    new_in = (usage.get("prompt_tokens") or 0) - ((usage.get("prompt_tokens_details") or {}).get("cached_tokens") or 0)
    prefill = timings.get("prompt_per_second") or (new_in / ttft if new_in and ttft else None)
    return {"decode_tok_s": timings.get("predicted_per_second") or client, "ttft_s": ttft, "prefill_tok_s": prefill,
            "out_tokens": out_toks, "in_tokens": usage.get("prompt_tokens"), "cached": new_in <= 0 if usage else None}


# ---------------------------------------------------------------- starting and stopping a variant
def start(cmd):
    kw = {"shell": True, "stdout": subprocess.DEVNULL, "stderr": subprocess.DEVNULL}
    if os.name == "nt":
        kw["creationflags"] = subprocess.CREATE_NEW_PROCESS_GROUP
    else:
        kw["start_new_session"] = True
    return subprocess.Popen(cmd, **kw)


def stop(p):
    if p is None or p.poll() is not None:
        return
    if os.name == "nt":
        subprocess.run(["taskkill", "/T", "/F", "/PID", str(p.pid)], capture_output=True)
    else:
        try:
            os.killpg(p.pid, signal.SIGTERM)
            p.wait(timeout=30)
        except Exception:
            os.killpg(p.pid, signal.SIGKILL)
    try:
        p.wait(timeout=30)
    except Exception:
        pass


def wait_ready(url, key, proc, timeout):
    end = time.time() + timeout
    while time.time() < end:
        if proc is not None and proc.poll() is not None:
            sys.exit(f"the server exited during start-up (code {proc.returncode})")
        try:
            return model_id(url, key)
        except Exception:
            time.sleep(1)
    sys.exit(f"the server did not answer within {timeout} s")


def wait_down(url, key, timeout=60):
    end = time.time() + timeout
    while time.time() < end:
        try:
            model_id(url, key)
            time.sleep(1)
        except Exception:
            return


# ---------------------------------------------------------------- the run
def measure(url, key, model, wls, reps, rng, timeout):
    request(url, key, model, CHAT, 16, 0.0, timeout)                  # warm-up, not counted
    res = {}
    for w in wls:
        vals = []
        for _ in range(reps):
            r = request(url, key, model, w["prompt"](rng), w["max_tokens"], w["temp"], timeout)
            vals.append(r)
            time.sleep(0.5)
        res[w["name"]] = vals
    return res


def metric_of(w):
    return ("prefill_tok_s", "ttft_s") if w["kind"] == "prefill" else ("decode_tok_s", "ttft_s")


def summarize(wls, rounds_a, rounds_b, threshold):
    rows = []
    for w in wls:
        for m in metric_of(w):
            a = [v[m] for rd in rounds_a for v in rd[w["name"]] if v[m] is not None]
            b = [v[m] for rd in rounds_b for v in rd[w["name"]] if v[m] is not None]
            if not a or not b:
                rows.append((w["name"], m, None, None, None, None, "no data"))
                continue
            ma, mb = statistics.median(a), statistics.median(b)
            spread = max((max(a) - min(a)) / ma, (max(b) - min(b)) / mb) if ma and mb else 0
            delta = mb / ma - 1
            better = delta > 0 if m != "ttft_s" else delta < 0
            noise = max(threshold, spread)
            verdict = ("B better" if better else "B worse") if abs(delta) > noise else "no clear difference"
            rows.append((w["name"], m, ma, mb, delta, spread, verdict))
    return rows


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--a-url"), p.add_argument("--b-url")
    p.add_argument("--url", help="the one address both variants listen on (with --a-start/--b-start)")
    p.add_argument("--a-start"), p.add_argument("--b-start")
    p.add_argument("--key", help="API key, if the server needs one")
    p.add_argument("--workloads", default="chat,json,prefill:4096")
    p.add_argument("--max-tokens", type=int, default=400)
    p.add_argument("--rounds", type=int, default=3, help="A-B pairs (A,B,A,B,... ; at least 3)")
    p.add_argument("--reps", type=int, default=2, help="requests per workload per round")
    p.add_argument("--threshold", type=float, default=0.02, help="smallest change that counts (0.02 = 2%%)")
    p.add_argument("--ready-timeout", type=int, default=900)
    p.add_argument("--timeout", type=int, default=900, help="per request, seconds")
    p.add_argument("--json", help="write every measurement to this file")
    a = p.parse_args()
    managed = bool(a.a_start or a.b_start)
    if managed and not (a.url and a.a_start and a.b_start):
        sys.exit("with start commands give --url, --a-start and --b-start")
    if not managed and not (a.a_url and a.b_url):
        sys.exit("give --a-url and --b-url (both running), or --url with --a-start and --b-start")
    wls = workloads(a.workloads, a.max_tokens)
    rng = random.Random()
    rounds = {"A": [], "B": []}
    stamps = []
    for i in range(a.rounds):
        for var in ("A", "B"):
            url = a.url if managed else (a.a_url if var == "A" else a.b_url)
            proc = None
            if managed:
                proc = start(a.a_start if var == "A" else a.b_start)
            try:
                model = wait_ready(url, a.key, proc, a.ready_timeout) if managed else model_id(url, a.key)
                t0 = time.time()
                rounds[var].append(measure(url, a.key, model, wls, a.reps, rng, a.timeout))
                stamps.append({"round": i + 1, "variant": var, "t0": t0, "t1": time.time()})
                first = wls[0]["name"]
                m0 = metric_of(wls[0])[0]
                print(f"round {i + 1} {var}: {first} {m0} = "
                      f"{statistics.median([v[m0] for v in rounds[var][-1][first] if v[m0]] or [0]):.1f}", flush=True)
            finally:
                if managed:
                    stop(proc)
                    wait_down(url, a.key)
    rows = summarize(wls, rounds["A"], rounds["B"], a.threshold)
    print(f"\n{'workload':<16}{'metric':<15}{'A median':>11}{'B median':>11}{'change':>9}{'spread':>8}  verdict")
    for name, m, ma, mb, d, s, v in rows:
        if ma is None:
            print(f"{name:<16}{m:<15}{'—':>11}{'—':>11}{'—':>9}{'—':>8}  {v}")
        else:
            print(f"{name:<16}{m:<15}{ma:>11.2f}{mb:>11.2f}{d:>+8.1%}{s:>8.1%}  {v}")
    print("\nttft_s: lower is better; tok/s: higher is better. Spread = widest relative range of one variant's runs.")
    if a.json:
        json.dump({"rounds": rounds, "windows": stamps, "summary": rows}, open(a.json, "w"), indent=1, default=str)
        print(f"details: {a.json} (windows hold each variant's start/end time, for hw_log.py summary)")


if __name__ == "__main__":
    main()
