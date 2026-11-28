"""Cut the fly-brain slice out of the MCNS connectome and save it as brain/mcns_slice.npz.

Only needed to rebuild that file; the app itself never downloads the connectome.

    uv run --group tools python tools/make_brain.py
    uv run --group tools python tools/make_brain.py --annotate-only    (only refresh the labels, see below)
    uv run --group tools python tools/make_brain.py --compass-trim-only

Data: Male CNS connectome v1.0 (Janelia FlyEM, Cambridge Connectomics, Google; CC-BY).
https://male-cns.janelia.org  - downloads ~565 MB into data/mcns (git-ignored).

The slice: every neuron on a path of at most 3 strong connections (>= 5 synapses) from the
input neurons we drive (eyes, compass) to the output neurons we read (descending command
neurons and the TTMn jump motor neuron in the nerve cord).

Labels stored with the slice (not used for flying yet; for lesions, the compass and a per-neuron picture):
  types, instances   every neuron's cell type and MCNS instance name ("EPG(PB08)_L4", "FC2A_C3_L",
                     "PFL3(PB12c)_L3_C5": the compass position is in the name), joined with "|"
  eye_h1, eye_h2     for the visual input neurons: where in the eye they look, as the mean eye column
                     (MCNS assignedOlHex1/2) of the columnar neurons that feed them. See eye_columns().
"""
import os
import sys
import time
import urllib.request

import numpy as np
import pandas as pd
import scipy.sparse as sp

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
DATA = os.path.join(ROOT, "data", "mcns")
OUT = os.path.join(ROOT, "brain", "mcns_slice.npz")
URL = "https://storage.googleapis.com/flyem-male-cns/v1.0/connectome-data/flat-connectome/"
FILES = ["body-annotations-male-cns-v1.0-minconf-0.5.feather",
         "body-neurotransmitters-male-cns-v1.0.feather",
         "connectome-weights-male-cns-v1.0-minconf-0.5-traced-only.feather"]

MIN_SYN = 5          # a "strong" connection
MAX_PATH = 3         # max hops input -> slice neuron -> output

# fast transmitters only; neuromodulators (dopamine, serotonin, octopamine) act slowly and are left out
SIGN = {"acetylcholine": 1, "gaba": -1, "glutamate": -1, "histamine": -1}

# neuron groups we drive (by cell type, split by soma side)
INPUTS = {
    "fruit": ["LC10a", "LC10d", "LC10c-1", "LC10c-2"],   # small moving object (courtship pursuit)
    "loom": ["LC4", "LPLC2"],                              # looming / collision (giant fiber pathway)
    "LC4": ["LC4"],                                        # loom speed (angular velocity)
    "LPLC2": ["LPLC2"],                                    # loom size
    "landing": ["LPLC4"],                                  # main visual input of landing neuron DNp07
    "PFL3": ["PFL3"],                                      # goal steering (compares heading with goal)
    "LPLC1": ["LPLC1"],
    "EPG": ["EPG"],                                        # compass (kept for later)
    "FC2": ["FC2A", "FC2B", "FC2C"],                       # goal (kept for later)
}
EYE_INPUTS = ["fruit", "loom", "landing", "LPLC1"]      # visual projection neurons driven only by the camera
SEP = "|"            # joins the label lists: two MCNS type names contain a comma ("DNp51,DNpe019")
# neuron groups we read
OUTPUTS = {
    "DNa02": ["DNa02"], "DNa03": ["DNa03"], "DNa01": ["DNa01"], "DNa04": ["DNa04"], "DNb06": ["DNb06"],
    "GF": ["DNp01"], "DNp02": ["DNp02"], "DNp04": ["DNp04"], "DNp06": ["DNp06"], "DNp11": ["DNp11"],
    "DNp07": ["DNp07"], "DNp10": ["DNp10"], "MDN": ["MDN"], "TTMn": ["TTMn"],
}


def download():
    os.makedirs(DATA, exist_ok=True)
    for f in FILES:
        p = os.path.join(DATA, f)
        if os.path.exists(p):
            continue
        print("downloading", f, flush=True)
        t = time.time()
        urllib.request.urlretrieve(URL + f, p + ".part")
        os.replace(p + ".part", p)
        print(f"  {os.path.getsize(p) / 1e6:.0f} MB in {time.time() - t:.0f} s", flush=True)


def hops(seed, M, n, L):
    d = np.full(n, 99)
    d[seed] = 0
    f = np.zeros(n, np.int8)
    f[seed] = 1
    for h in range(1, L + 1):
        new = ((M @ f) > 0) & (d == 99)
        d[new] = h
        f = new.astype(np.int8)
    return d


def load():
    """The whole connectome: ids, labels, eye columns and the signed synapse matrix W[post, pre]."""
    download()
    ann = pd.read_feather(os.path.join(DATA, FILES[0]))
    nt = pd.read_feather(os.path.join(DATA, FILES[1]))
    con = pd.read_feather(os.path.join(DATA, FILES[2]))
    ids = np.unique(np.r_[con.body_pre.to_numpy(), con.body_post.to_numpy()])
    n = len(ids)
    ix = pd.Series(np.arange(n), index=ids)
    ann = ann.set_index("bodyId").reindex(ids)
    typ = ann["type"].fillna("?").astype(object).to_numpy().astype(str)
    side = ann["somaSide"].fillna("?").astype(object).to_numpy().astype(str)
    inst = ann["instance"].fillna("?").astype(object).to_numpy().astype(str)
    nts = nt.set_index("body")
    tr = nts["consensus_nt"].reindex(ids)
    tr = tr.where(tr.notna() & (tr != "unclear"), nts["celltype_predicted_nt"].reindex(ids))
    sign = tr.map(SIGN).fillna(0).to_numpy().astype(np.int8)
    pre = ix[con.body_pre].to_numpy()
    post = ix[con.body_post].to_numpy()
    W = sp.csr_matrix((con.weight.to_numpy().astype(np.float32) * sign[pre], (post, pre)), shape=(n, n))
    W.eliminate_zeros()
    print(f"MCNS: {n} neurons, {W.nnz} connections")
    return dict(ids=ids, n=n, typ=typ, side=side, inst=inst, W=W,
                h1=ann["assignedOlHex1"].to_numpy(float), h2=ann["assignedOlHex2"].to_numpy(float))


def eye_columns(W, h1, h2, min_direct=20, min_two_step=50):
    """Where in the eye every neuron looks, as (hex1, hex2) eye-column coordinates; NaN if it does not look.

    MCNS gives an eye column only to the small columnar neurons (L1, Mi1, Tm1, Tm2, Tm4, Tm20, ...). A bigger
    visual neuron gets the synapse-weighted mean column of the columnar neurons that feed it: directly if it
    has at least min_direct such synapses (LC4, LPLC2, LPLC1: 80-180 each), otherwise through one neuron in
    between (LC10a/d get their columnar input that way).

    Checked against published wiring: with these positions LC4 -> DNp02 synapses grow toward one end of the
    hex1-hex2 axis (r = +0.8) and LC4 -> DNp11 toward the other (r = -0.8), and LPLC2 -> giant fibre synapses
    grow with hex1+hex2 (r = +0.7) - the gradients of Dombrovski et al. 2023. Directions: hex1+hex2 = up
    (HSN 47, HSE 41, HSS 25), hex1-hex2 = toward the front of the eye."""
    has = np.isfinite(h1)
    A = abs(W).tocsr()
    A1 = (A @ sp.diags(has.astype(np.float32))).tocsr()
    n1 = np.asarray(A1.sum(1)).ravel()
    c1 = np.asarray(A1 @ np.nan_to_num(h1)).ravel() / np.maximum(n1, 1e-9)
    c2 = np.asarray(A1 @ np.nan_to_num(h2)).ravel() / np.maximum(n1, 1e-9)
    ok = n1 >= min_direct
    A2 = (A @ sp.diags(ok.astype(np.float32))).tocsr()
    n2 = np.asarray(A2.sum(1)).ravel()
    d1 = np.asarray(A2 @ np.where(ok, c1, 0.0)).ravel() / np.maximum(n2, 1e-9)
    d2 = np.asarray(A2 @ np.where(ok, c2, 0.0)).ravel() / np.maximum(n2, 1e-9)
    far = n2 >= min_two_step
    return (np.where(ok, c1, np.where(far, d1, np.nan)), np.where(ok, c2, np.where(far, d2, np.nan)))


def labels(m, keep):
    """The label arrays stored with the slice, for the neurons `keep` (indices into the whole connectome)."""
    typ, inst = m["typ"][keep], m["inst"][keep]
    assert not any(SEP in t for t in typ) and not any(SEP in t for t in inst)
    e1, e2 = eye_columns(m["W"], m["h1"], m["h2"])
    eye = np.isin(typ, [t for k in EYE_INPUTS for t in INPUTS[k]])
    return dict(types=np.array(SEP.join(typ)), instances=np.array(SEP.join(inst)),
                eye_h1=np.where(eye, e1[keep], np.nan).astype(np.float32),
                eye_h2=np.where(eye, e2[keep], np.nan).astype(np.float32))


def annotate():
    """Refresh only the labels of an existing slice file (the wiring and the trim are left exactly as they are)."""
    m = load()
    d = dict(np.load(OUT))
    keep = pd.Series(np.arange(m["n"]), index=m["ids"])[d["body_ids"]].to_numpy()
    d.update(labels(m, keep))
    np.savez_compressed(OUT, **d)
    seen = np.isfinite(d["eye_h1"]).sum()
    print(f"labels refreshed in {OUT}: {len(keep)} neurons, {seen} with an eye position")


def build():
    m = load()
    ids, n, typ, side, W = m["ids"], m["n"], m["typ"], m["side"], m["W"]

    def of(types, s=None):
        m = np.isin(typ, types)
        if s:
            m &= side == s
        return np.flatnonzero(m)

    src = np.concatenate([of(t) for t in INPUTS.values()])
    dst = np.concatenate([of(t) for t in OUTPUTS.values()])
    strong = (abs(W) >= MIN_SYN).astype(np.int8).tocsr()
    dist = hops(src, strong, n, MAX_PATH + 1) + hops(dst, strong.T.tocsr(), n, MAX_PATH + 1)
    keep = np.union1d(np.flatnonzero(dist <= MAX_PATH), np.r_[src, dst])
    pos = -np.ones(n, np.int64)
    pos[keep] = np.arange(len(keep))
    S = W[keep][:, keep].tocsr()          # row i = everything neuron i receives
    # The visual input neurons stand in for the eye: in the app their activity comes from the camera.
    # Their real drivers (the optic lobe) are not simulated, and brain feedback onto them forms loops
    # that keep firing after a strong stimulus ends. So they receive input from the camera only.
    eye = pos[np.concatenate([of(INPUTS[k]) for k in EYE_INPUTS])]
    S = sp.diags((~np.isin(np.arange(len(keep)), eye)).astype(np.float32)) @ S
    S.eliminate_zeros()
    S = S.tocsc()                         # column j = everything neuron j sends
    S.sort_indices()
    print(f"slice: {len(keep)} neurons, {S.nnz} connections")
    assert len(keep) < 65536 and np.abs(S.data).max() < 32768

    out = dict(n=np.int64(len(keep)), indptr=S.indptr.astype(np.int32), indices=S.indices.astype(np.uint16),
               weights=S.data.astype(np.int16), body_ids=ids[keep],
               source=np.array("MCNS v1.0 (male-cns.janelia.org, CC-BY), minconf 0.5, traced only"))
    out.update(labels(m, keep))
    for name, types in {**INPUTS, **OUTPUTS}.items():
        for s in ("L", "R"):
            out[f"g_{name}_{s}"] = pos[of(types, s)].astype(np.uint16)
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    np.savez_compressed(OUT, **out)
    print(f"saved {OUT} ({os.path.getsize(OUT) / 1e6:.1f} MB)")


def calibrate_trim(seconds=120):
    """The two brain halves are not perfect mirror images. Measure the left/right imbalance of the
    turning neurons (DNa02) under symmetric random goal-steering input once, and store gains that
    cancel it (like trimming a real drone)."""
    sys.path.insert(0, ROOT)
    from flyfly.brain import Brain
    b = Brain(OUT, seed=1)
    rng = np.random.default_rng(1)
    zl = zr = 0.0
    acc = {"L": 0.0, "R": 0.0}
    a = 0.05 / 0.5
    for _ in range(int(seconds * 20)):
        zl += -a * zl + np.sqrt(2 * a) * rng.standard_normal()
        zr += -a * zr + np.sqrt(2 * a) * rng.standard_normal()
        b.set_input("PFL3_L", max(0.0, 10 + 40 * zl))
        b.set_input("PFL3_R", max(0.0, 10 + 40 * zr))
        r = b.run(50)
        acc["L"] += r["DNa02_L"]
        acc["R"] += r["DNa02_R"]
    mean = (acc["L"] + acc["R"]) / 2
    trim = np.array([mean / max(acc["L"], 1e-9), mean / max(acc["R"], 1e-9)])
    print(f"DNa02 mean rate L {acc['L'] / (seconds * 20):.1f} Hz, R {acc['R'] / (seconds * 20):.1f} Hz -> trim {trim.round(3)}")
    d = dict(np.load(OUT))
    d["trim_DNa02"] = trim
    np.savez_compressed(OUT, **d)


def calibrate_compass_trim(trials=240, peak=150.0):
    """The same for steering with the fly's compass (EPG heading bump, FC2 goal bump: cord.py, compass = true):
    random heading and goal, mean DNa02 rate on each side -> gains that make the two sides equal."""
    sys.path.insert(0, ROOT)
    from flyfly.brain import Brain
    from flyfly.cord import bump, compass_neurons
    b = Brain(OUT, seed=7)
    ei, ed, fi, fd = compass_neurons(b)
    rng = np.random.default_rng(7)
    acc = np.zeros(2)
    for _ in range(trials):
        h, g = rng.uniform(-np.pi, np.pi, 2)
        b.reset()
        b.set_each("EPG", ei, bump(ed, h, peak))
        b.set_each("FC2", fi, bump(fd, g, peak))
        b.run(150)
        r = b.run(500)
        acc += (r["DNa02_L"], r["DNa02_R"])
    trim = acc.mean() / np.maximum(acc, 1e-9)
    print(f"compass: DNa02 mean rate L {acc[0] / trials:.1f} Hz, R {acc[1] / trials:.1f} Hz -> trim {trim.round(3)}")
    d = dict(np.load(OUT))
    d["trim_compass"] = trim
    np.savez_compressed(OUT, **d)


if __name__ == "__main__":
    if "--annotate-only" in sys.argv:
        annotate()
    elif "--compass-trim-only" in sys.argv:
        calibrate_compass_trim()
    else:
        if "--trim-only" not in sys.argv:
            build()
        calibrate_trim()
        calibrate_compass_trim()
