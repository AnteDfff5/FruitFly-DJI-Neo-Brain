"""Check that the brain still does what the app relies on (run: uv run flyfly check)."""
import time
import numpy as np
from .brain import Brain

# (name, inputs {group: Hz}, test on mean rates, what it means)
CASES = [
    ("silence", {}, lambda r: max(r.values()) < 2, "no input -> no output"),
    ("fruit left", {"fruit_L": 40}, lambda r: r["DNa02_L"] > r["DNa02_R"] + 20, "turn left toward fruit (DNa02 L)"),
    ("fruit right", {"fruit_R": 40}, lambda r: r["DNa02_R"] > r["DNa02_L"] + 15, "turn right toward fruit (DNa02 R)"),
    ("obstacle left", {"LPLC1_L": 30}, lambda r: r["DNp06_L"] > r["DNp06_R"] + 20 and r["TTMn_L"] + r["TTMn_R"] < 5,
     "obstacle side = left (DNp06 L), no escape"),
    ("obstacle right", {"LPLC1_R": 30}, lambda r: r["DNp06_R"] > r["DNp06_L"] + 20 and r["TTMn_L"] + r["TTMn_R"] < 5,
     "obstacle side = right (DNp06 R), no escape"),
    ("swat from left", {"loom_L": 60}, lambda r: r["TTMn_L"] + r["TTMn_R"] >= 20 and r["DNp04_L"] > r["DNp04_R"] + 50,
     "escape (jump motor neuron TTMn), threat side left (DNp04 L)"),
    ("swat from right", {"loom_R": 60}, lambda r: r["TTMn_L"] + r["TTMn_R"] >= 20 and r["DNp04_R"] > r["DNp04_L"] + 50,
     "escape, threat side right (DNp04 R)"),
    ("landing", {"landing_L": 20, "landing_R": 20}, lambda r: (r["DNp07_L"] + r["DNp07_R"]) / 2 > 60 and r["TTMn_L"] + r["TTMn_R"] < 5,
     "landing neuron DNp07, no escape"),
    ("goal right", {"PFL3_L": 60}, lambda r: r["DNa02_R"] > r["DNa02_L"] + 15, "PFL3 left -> turn right"),
    ("goal left", {"PFL3_R": 60}, lambda r: r["DNa02_L"] > r["DNa02_R"] + 15, "PFL3 right -> turn left"),
]
SHOW = ["DNa02_L", "DNa02_R", "DNp06_L", "DNp06_R", "DNp04_L", "DNp04_R", "TTMn_L", "TTMn_R", "DNp07_L", "DNp07_R"]


def measure(brain, inputs, reps=3, ms=300):
    acc = []
    for s in range(reps):
        brain.seed = 100 + s
        brain.reset()
        brain.run(100)
        for k, v in inputs.items():
            brain.set_input(k, v)
        acc.append(brain.run(ms))
    return {k: float(np.mean([a[k] for a in acc])) for k in acc[0]}


def brain_check(cfg=None, verbose=True):
    w = cfg["brain"]["w_syn"] if cfg else 0.275
    b = Brain(w_syn=w)
    b.run(10)                                   # compile
    ok_all = True
    t0 = time.perf_counter()
    if verbose:
        print(f"brain: {b.n} neurons, {len(b.indices)} connections\n")
        print(f"{'case':16s} {'ok':3s} " + " ".join(f"{s:>8s}" for s in SHOW))
    for name, inp, test, meaning in CASES:
        r = measure(b, inp)
        ok = bool(test(r))
        ok_all &= ok
        if verbose:
            print(f"{name:16s} {'yes' if ok else 'NO':3s} " + " ".join(f"{r[s]:8.0f}" for s in SHOW) + f"   {meaning}")
    speed = (time.perf_counter() - t0) / (len(CASES) * 3 * 0.4)
    fast = speed < 0.5
    ok_all &= fast
    if verbose:
        print(f"\nspeed: {speed:.2f} s of computing per simulated second ({1 / speed:.0f}x faster than real time) "
              f"{'ok' if fast else 'TOO SLOW'}")
        print("ALL OK" if ok_all else "SOMETHING IS OFF")
    return ok_all
