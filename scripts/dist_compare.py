#!/usr/bin/env python3
"""Did a change alter what the model says? Compare two engines' output distributions (standard library only).

  capture  greedy (temperature 0) continuations with top-k logprobs from an OpenAI-compatible server, saved to JSON
  compare  two captures: first divergent token, KL divergence and top-1 agreement over the shared prefix

Typical use on one GPU: run variant A, capture; stop it, run variant B, capture; compare.
  python dist_compare.py capture --url http://127.0.0.1:8080 --out a.json
  python dist_compare.py capture --url http://127.0.0.1:8080 --out b.json
  python dist_compare.py compare a.json b.json

Check the checker first: two captures of the same engine should give KLD ~0, two different quantizations clearly > 0.
If an engine is not deterministic run to run, capture A twice; the A-vs-A numbers are the noise floor.

KLD at a step: both sides' top-k tokens are united; a token one side did not list gets that side's smallest listed
logprob (an upper bound); each side is renormalised over the union; KLD(A||B) = sum p_a * (log p_a - log p_b).
Only steps up to and including the first divergent token are compared (after it the contexts differ). Reasoning
tokens (`reasoning_content`) are counted before the answer tokens when the engine returns them.
"""
import argparse
import json
import math
import sys
import urllib.request

PROMPTS = [
    "Explain in three sentences why the sky is blue.",
    "Write a Python function that returns the n-th Fibonacci number iteratively.",
    "用两句话解释什么是光合作用。",
    "List five uses of a hash map, one line each.",
    "Translate into French: The meeting is moved to Thursday at ten.",
]


def capture(a):
    prompts = PROMPTS
    if a.prompts:
        text = open(a.prompts, encoding="utf-8").read()
        prompts = json.loads(text) if text.lstrip().startswith("[") else [l for l in text.splitlines() if l.strip()]
    h = {"Content-Type": "application/json"}
    if a.key:
        h["Authorization"] = "Bearer " + a.key
    base = a.url.rstrip("/")
    model = a.model or (json.load(urllib.request.urlopen(urllib.request.Request(base + "/v1/models", headers=h),
                                                         timeout=10)).get("data") or [{}])[0].get("id") or "default"
    out = {"url": base, "model": model, "tokens": a.tokens, "top": a.top, "runs": []}
    for p in prompts:
        body = {"model": model, "messages": [{"role": "user", "content": p}], "max_tokens": a.tokens,
                "temperature": 0, "seed": 1, "logprobs": True, "top_logprobs": a.top}
        if a.extra:
            body.update(json.loads(a.extra))
        req = urllib.request.Request(base + "/v1/chat/completions", data=json.dumps(body).encode(), headers=h)
        r = json.load(urllib.request.urlopen(req, timeout=a.timeout))
        lp = (r["choices"][0].get("logprobs") or {})
        steps = []
        for part in ("reasoning_content", "content"):
            for s in lp.get(part) or []:
                steps.append({"token": s.get("token"), "logprob": s.get("logprob"),
                              "top": {t["token"]: t["logprob"] for t in s.get("top_logprobs") or []}})
        if not steps:
            sys.exit("the server returned no logprobs: this engine or endpoint may not support them")
        out["runs"].append({"prompt": p, "steps": steps})
        print(f"captured {len(steps):3d} tokens: {p[:50]}")
    json.dump(out, open(a.out, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print(f"saved {a.out}")


def kld(top_a: dict, top_b: dict) -> float:
    keys = set(top_a) | set(top_b)
    if not keys:
        return 0.0
    fa, fb = min(top_a.values(), default=-50.0), min(top_b.values(), default=-50.0)
    la = {k: top_a.get(k, fa) for k in keys}
    lb = {k: top_b.get(k, fb) for k in keys}

    def norm(d):
        m = max(d.values())
        z = m + math.log(sum(math.exp(v - m) for v in d.values()))
        return {k: v - z for k, v in d.items()}
    la, lb = norm(la), norm(lb)
    return max(0.0, sum(math.exp(la[k]) * (la[k] - lb[k]) for k in keys))


def compare(a):
    A, B = json.load(open(a.a, encoding="utf-8")), json.load(open(a.b, encoding="utf-8"))
    if len(A["runs"]) != len(B["runs"]):
        sys.exit("the captures have different prompt sets")
    print(f"{'prompt':<40}{'first diff':>11}{'compared':>9}{'KLD mean':>11}{'KLD max':>10}{'top-1':>8}")
    all_k, agree, total, identical = [], 0, 0, 0
    for ra, rb in zip(A["runs"], B["runs"]):
        if ra["prompt"] != rb["prompt"]:
            sys.exit("the captures used different prompts")
        sa, sb = ra["steps"], rb["steps"]
        n = min(len(sa), len(sb))
        div = next((i for i in range(n) if sa[i]["token"] != sb[i]["token"]), None)
        upto = n if div is None else div + 1
        ks, top1 = [], 0
        for i in range(upto):
            ks.append(kld(sa[i]["top"], sb[i]["top"]))
            ta = max(sa[i]["top"], key=sa[i]["top"].get) if sa[i]["top"] else sa[i]["token"]
            tb = max(sb[i]["top"], key=sb[i]["top"].get) if sb[i]["top"] else sb[i]["token"]
            top1 += ta == tb
        all_k += ks
        agree += top1
        total += upto
        same = div is None and len(sa) == len(sb)
        identical += same
        first = "never" if same else (str(div) if div is not None else f"length {len(sa)}/{len(sb)}")
        print(f"{ra['prompt'][:38]:<40}{first:>11}{upto:>9}{sum(ks) / len(ks):>11.5f}{max(ks):>10.4f}"
              f"{top1 / upto:>8.0%}")
    print(f"\nall prompts: {identical}/{len(A['runs'])} token-identical, KLD mean {sum(all_k) / len(all_k):.5f}, "
          f"max {max(all_k):.4f}, top-1 agreement {agree / total:.1%} over {total} compared steps")
    print("reading: 0 identical; <1e-4 numerically different, practically same; 1e-3..1e-2 real drift; >=0.1 different choices")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    s = p.add_subparsers(dest="cmd", required=True)
    c = s.add_parser("capture")
    c.add_argument("--url", required=True)
    c.add_argument("--out", required=True)
    c.add_argument("--key"), c.add_argument("--model")
    c.add_argument("--prompts", help="a text file (one prompt per line) or a JSON list")
    c.add_argument("--tokens", type=int, default=64)
    c.add_argument("--top", type=int, default=20)
    c.add_argument("--timeout", type=int, default=600)
    c.add_argument("--extra", help='extra JSON merged into each request, e.g. \'{"reasoning_effort": "off"}\'')
    c.set_defaults(fn=capture)
    m = s.add_parser("compare")
    m.add_argument("a"), m.add_argument("b")
    m.set_defaults(fn=compare)
    a = p.parse_args()
    a.fn(a)


if __name__ == "__main__":
    main()
