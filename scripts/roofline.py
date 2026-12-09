#!/usr/bin/env python3
"""Physical floors for LLM inference (standard library only).

  decode   the bandwidth floor of one decode step and the tok/s ceiling without speculative decoding
  prefill  the compute floor of reading a prompt (and the transfer floor for offloaded weights)
  waves    how many waves a kernel grid takes on a GPU, and how full the last one is

Examples
  python roofline.py decode --active-params 3.3 --bits 4.5 --bandwidth 448 --measured-ms 9.4
  python roofline.py decode --active-params 8 --bits 4.8 --bandwidth 1008 --kv-gb 0.6
  python roofline.py prefill --active-params 3.3 --tokens 32768 --tflops 180 --offloaded-gb 12 --pcie 25
  python roofline.py waves --blocks 256 --sms 36 --per-sm 4
"""
import argparse
import math


def decode(a):
    weights_gb = a.active_params * a.bits / 8          # billions of params x bytes per param = GB
    total_gb = weights_gb + a.kv_gb + a.other_gb
    floor_ms = total_gb / a.bandwidth * 1000
    print(f"bytes read per step   : {total_gb:.2f} GB  (weights {weights_gb:.2f}, KV {a.kv_gb:.2f}, other {a.other_gb:.2f})")
    print(f"floor per step        : {floor_ms:.2f} ms at {a.bandwidth:g} GB/s")
    print(f"tok/s ceiling (1/step): {1000 / floor_ms:.1f}  (speculative decoding can exceed it: several tokens per step)")
    if a.measured_ms:
        eff = floor_ms / a.measured_ms
        print(f"measured step         : {a.measured_ms:.2f} ms -> {eff:.0%} of the floor")
        if eff >= 0.85:
            print("verdict               : near the floor; kernel work can give a few percent at most. Look at configuration.")
        elif eff >= 0.6:
            print("verdict               : some headroom; profile which kernel groups run below ~70% of bandwidth.")
        else:
            print("verdict               : clear headroom; something besides weight reads dominates (host gaps, CPU, PCIe, small kernels).")


def prefill(a):
    flops = 2 * a.active_params * 1e9 * a.tokens
    compute_s = flops / (a.tflops * 1e12)
    print(f"compute floor         : {compute_s * 1000:.0f} ms for {a.tokens:,} tokens at {a.tflops:g} TFLOPS "
          f"({a.tokens / compute_s:,.0f} tok/s)")
    if a.offloaded_gb:
        transfer_s = a.offloaded_gb / a.pcie
        print(f"transfer floor        : {transfer_s * 1000:.0f} ms to stream {a.offloaded_gb:g} GB at {a.pcie:g} GB/s")
        print(f"bound by              : {'transfer' if transfer_s > compute_s else 'compute'} (perfect overlap gives the larger of the two)")
    if a.measured_s:
        best = max(compute_s, (a.offloaded_gb / a.pcie) if a.offloaded_gb else 0)
        print(f"measured              : {a.measured_s:.2f} s -> {best / a.measured_s:.0%} of the floor")


def waves(a):
    per_wave = a.sms * a.per_sm
    n = math.ceil(a.blocks / per_wave)
    last = a.blocks - (n - 1) * per_wave
    print(f"blocks per wave       : {per_wave}  ({a.sms} SMs x {a.per_sm} resident blocks)")
    print(f"waves                 : {n}  (last wave {last}/{per_wave} = {last / per_wave:.0%} full)")
    if n > 1 and last / per_wave < 0.5:
        better = [b for b in range(per_wave, a.blocks + 1, per_wave)][:3]
        print(f"hint                  : a short kernel wastes most of the last wave; grids of {better} blocks fill whole waves")
    if a.blocks < a.sms:
        print(f"hint                  : fewer blocks than SMs: {a.sms - a.blocks} SMs idle; split the work finer")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    s = p.add_subparsers(dest="cmd", required=True)
    d = s.add_parser("decode", help="bandwidth floor of a decode step")
    d.add_argument("--active-params", type=float, required=True, help="active parameters per token, in billions (MoE: shared + routed experts)")
    d.add_argument("--bits", type=float, required=True, help="bits per weight including scales (Q4_K ~4.5-4.8, NVFP4 ~4.5, FP8 ~8.25, BF16 16)")
    d.add_argument("--bandwidth", type=float, required=True, help="memory bandwidth in GB/s")
    d.add_argument("--kv-gb", type=float, default=0.0, help="KV cache read per step at your context, GB")
    d.add_argument("--other-gb", type=float, default=0.0, help="other bytes read per step (embeddings, side tables), GB")
    d.add_argument("--measured-ms", type=float, help="your measured time per step (one token, no speculation)")
    d.set_defaults(fn=decode)
    f = s.add_parser("prefill", help="compute / transfer floor of reading a prompt")
    f.add_argument("--active-params", type=float, required=True, help="active parameters per token, in billions")
    f.add_argument("--tokens", type=int, required=True)
    f.add_argument("--tflops", type=float, required=True, help="dense TFLOPS at the matmul precision used")
    f.add_argument("--offloaded-gb", type=float, default=0.0, help="weights streamed from host per prefill, GB")
    f.add_argument("--pcie", type=float, default=25.0, help="measured host-to-device GB/s")
    f.add_argument("--measured-s", type=float)
    f.set_defaults(fn=prefill)
    w = s.add_parser("waves", help="waves of a kernel grid")
    w.add_argument("--blocks", type=int, required=True)
    w.add_argument("--sms", type=int, required=True, help="SMs (NVIDIA) / CUs (AMD)")
    w.add_argument("--per-sm", type=int, default=1, help="resident blocks per SM for this kernel (occupancy)")
    w.set_defaults(fn=waves)
    a = p.parse_args()
    a.fn(a)


if __name__ == "__main__":
    main()
