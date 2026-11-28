"""Make the brain picture for the app: brain/mcns_map.npz.

Only needed to rebuild that file; the app itself never downloads anything.

    uv run python tools/make_brain_map.py

1. Downloads the MCNS neuropil (brain region) meshes: 82 in the brain, 24 in the nerve cord (~100 MB,
   cached in data/mcns_rois, git-ignored).
2. Draws them in an isometric view, coloured by region group like the FlyWire Neuropil Guide
   (optic lobe magenta, superior protocerebrum orange, ...), with soft shading and thin outlines.
3. For every neuron of our brain slice, counts where its synapses are (inputs and outputs) from the
   MCNS synapse table (~5 GB streamed, only the counts are kept: data/mcns_syn_regions.npz). The app
   lights up a region by how active the neurons that have their synapses there are.

Data: Male CNS connectome v1.0 (Janelia FlyEM, Cambridge Connectomics, Google; CC-BY).
"""
import gzip
import json
import math
import os
import struct
import sys
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor

import numba as nb
import numpy as np
import cv2

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
DATA = os.path.join(ROOT, "data")
OUT = os.path.join(ROOT, "brain", "mcns_map.npz")
ROIS = "https://storage.googleapis.com/flyem-male-cns/rois/"
LAYERS = ("fullbrain-roi-v5", "malecns-vnc-neuropil-roi-v0")
SYN = "https://storage.googleapis.com/flyem-male-cns/v1.0/male-cns-v1.0-synapses-precomputed"

WIDTH = 760                    # picture width in pixels (shown at half size in the app: sharp on any screen)
YAW, PITCH = 45.0, 35.264      # isometric view
TOP_K = 6                      # regions kept per neuron

# FlyWire Neuropil Guide groups and colours; the nerve cord (not in the guide) gets its own
GROUPS = [
    ("Optic lobe", (205, 45, 140), ["ME", "LO", "LOP", "AME", "LA", "OCG"]),
    ("Lateral complex", (130, 85, 225), ["LAL", "BU", "GA"]),
    ("Superior protocerebrum", (245, 150, 60), ["SMP", "SIP", "SLP"]),
    ("Inferior protocerebrum", (245, 205, 75), ["ATL", "CRE", "SCL", "ICL", "IB"]),
    ("Ventromedial", (35, 180, 150), ["VES", "SPS", "IPS", "EPA", "GOR"]),
    ("Ventrolateral", (60, 125, 235), ["AOTU", "AVLP", "PVLP", "PLP", "WED"]),
    ("Central complex", (35, 150, 195), ["EB", "FB", "PB", "NO", "AB"]),
    ("Mushroom body", (80, 215, 225), ["aL", "a'L", "bL", "b'L", "gL", "PED", "CA"]),
    ("Antennal lobe", (90, 195, 250), ["AL"]),
    ("Lateral horn", (95, 80, 205), ["LH"]),
    ("Periesophageal", (75, 70, 215), ["FLA", "CAN", "PRW", "SAD", "AMMC"]),
    ("Gnathal ganglia", (100, 45, 175), ["GNG"]),
    ("Leg neuropils", (230, 95, 85), ["LegNp"]),
    ("Tectulum (flight, neck)", (150, 205, 95), ["NTct", "WTct", "HTct", "IntTct", "LTct"]),   # wings, halteres, neck
    ("Nerve cord, other", (240, 170, 205), ["mVAC", "Ov", "ANm"]),
    ("Neck connective", (170, 170, 170), ["CV-anterior", "CV-posterior", "CRN"]),
]


def group_of(name):
    base = name.split("(")[0]
    for gi, (_, _, members) in enumerate(GROUPS):
        if base in members or name in members:
            return gi
    return len(GROUPS) - 1


def get(url, rng=None):
    hdr = {"Range": f"bytes={rng[0]}-{rng[1] - 1}"} if rng else {}
    for attempt in range(6):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers=hdr), timeout=120) as r:
                return r.read()
        except Exception:
            if attempt == 5:
                raise
            time.sleep(1 + 2 * attempt)


# ---------------------------------------------------------------------------------------- 1. meshes
def meshes():
    cache = os.path.join(DATA, "mcns_rois")
    os.makedirs(cache, exist_ok=True)
    jobs = []
    for layer in LAYERS:
        props = json.loads(get(ROIS + layer + "/segment_properties/info"))["inline"]
        labels = [p for p in props["properties"] if p["id"] == "source"][0]["values"]
        jobs += [(layer, sid, lab) for sid, lab in zip(props["ids"], labels)]

    def one(job):
        layer, sid, label = job
        path = os.path.join(cache, f"{layer}__{sid}.npz")
        if not os.path.exists(path):
            man = json.loads(get(f"{ROIS}{layer}/mesh/{sid}:0"))
            V, F, off = [], [], 0
            for frag in man["fragments"]:
                b = get(f"{ROIS}{layer}/mesh/{frag}")
                nv = struct.unpack_from("<I", b, 0)[0]
                V.append(np.frombuffer(b, "<f4", nv * 3, 4).reshape(-1, 3))
                F.append(np.frombuffer(b, "<u4", offset=4 + nv * 12).reshape(-1, 3) + off)
                off += nv
            np.savez_compressed(path + ".part.npz", v=np.vstack(V), f=np.vstack(F))
            os.replace(path + ".part.npz", path)
        d = np.load(path)
        return label, d["v"].astype(np.float64), d["f"].astype(np.int64)

    with ThreadPoolExecutor(16) as ex:
        return list(ex.map(one, jobs))


# ---------------------------------------------------------------------------------------- 2. picture
@nb.njit(cache=True)
def _raster(px, py, pz, nrm, F, lab_id, W, H, zbuf, lab, nbuf):
    for t in range(F.shape[0]):
        a, b, c = F[t, 0], F[t, 1], F[t, 2]
        x0, y0, x1, y1, x2, y2 = px[a], py[a], px[b], py[b], px[c], py[c]
        minx = max(int(math.floor(min(x0, min(x1, x2)))), 0)
        maxx = min(int(math.ceil(max(x0, max(x1, x2)))), W - 1)
        miny = max(int(math.floor(min(y0, min(y1, y2)))), 0)
        maxy = min(int(math.ceil(max(y0, max(y1, y2)))), H - 1)
        den = (y1 - y2) * (x0 - x2) + (x2 - x1) * (y0 - y2)
        if abs(den) < 1e-12:
            continue
        for yy in range(miny, maxy + 1):
            for xx in range(minx, maxx + 1):
                fx, fy = xx + 0.5, yy + 0.5
                w0 = ((y1 - y2) * (fx - x2) + (x2 - x1) * (fy - y2)) / den
                w1 = ((y2 - y0) * (fx - x2) + (x0 - x2) * (fy - y2)) / den
                w2 = 1.0 - w0 - w1
                if w0 < 0 or w1 < 0 or w2 < 0:
                    continue
                z = w0 * pz[a] + w1 * pz[b] + w2 * pz[c]
                if z < zbuf[yy, xx]:
                    zbuf[yy, xx] = z
                    lab[yy, xx] = lab_id
                    for k in range(3):
                        nbuf[yy, xx, k] = w0 * nrm[a, k] + w1 * nrm[b, k] + w2 * nrm[c, k]


def picture(ms):
    """Isometric view. Data axes: x = the fly's right -> left, y = down, z = towards the back."""
    ya, pa = math.radians(YAW), math.radians(PITCH)
    S = np.diag([-1.0, -1.0, 1.0])            # screen right = the fly's right, up = dorsal: a true view, not mirrored
    Ry = np.array([[math.cos(ya), 0, math.sin(ya)], [0, 1, 0], [-math.sin(ya), 0, math.cos(ya)]])
    Rx = np.array([[1, 0, 0], [0, math.cos(pa), -math.sin(pa)], [0, math.sin(pa), math.cos(pa)]])
    M = Rx @ Ry @ S
    V = [m[1] @ M.T for m in ms]
    allv = np.vstack(V)
    lo, hi = allv.min(0), allv.max(0)
    pad = 0.03
    s = WIDTH / ((hi[0] - lo[0]) * (1 + 2 * pad))
    W = WIDTH
    H = int(round((hi[1] - lo[1]) * (1 + 2 * pad) * s))
    cx, cy = (lo[0] + hi[0]) / 2, (lo[1] + hi[1]) / 2
    zbuf = np.full((H, W), np.inf)
    lab = np.zeros((H, W), np.int16)
    nbuf = np.zeros((H, W, 3))
    for i, (name, _, F) in enumerate(ms):
        v = V[i]
        fn = np.cross(v[F[:, 1]] - v[F[:, 0]], v[F[:, 2]] - v[F[:, 0]])
        if np.linalg.det(M) > 0:                    # the meshes' triangle order gives inward normals in a true view
            fn = -fn
        vn = np.zeros_like(v)
        for k in range(3):
            np.add.at(vn, F[:, k], fn)
        vn /= np.linalg.norm(vn, axis=1, keepdims=True) + 1e-12
        _raster((v[:, 0] - cx) * s + W / 2, H / 2 - (v[:, 1] - cy) * s, -v[:, 2], vn, F, i + 1, W, H, zbuf, lab, nbuf)
    # soft shading: smoothed normals (the meshes come from voxels: stair steps), light from the upper left front
    n = cv2.GaussianBlur(nbuf.astype(np.float32), (0, 0), 2.0)
    n /= np.linalg.norm(n, axis=2, keepdims=True) + 1e-9
    n[..., 2] *= -1
    light = np.array([-0.35, 0.65, 0.68]); light /= np.linalg.norm(light)
    diffuse = np.clip((n * light).sum(2), 0, 1)
    rim = np.clip(1 - n[..., 2], 0, 1) ** 2                          # darker towards the silhouette
    shade = 0.42 + 0.58 * diffuse - 0.18 * rim
    # thin outlines between regions and around the whole picture
    edge = np.zeros_like(lab, bool)
    edge[:, 1:] |= lab[:, 1:] != lab[:, :-1]
    edge[1:, :] |= lab[1:, :] != lab[:-1, :]
    shade[edge] *= 0.55
    shade = np.clip(shade, 0, 1)
    return lab.astype(np.uint8), (shade * 255).astype(np.uint8)


# ---------------------------------------------------------------------------------------- 3. synapses
def _fmix(h):
    h ^= h >> 16; h = (h * 0x85ebca6b) & 0xFFFFFFFF
    h ^= h >> 13; h = (h * 0xc2b2ae35) & 0xFFFFFFFF
    return h ^ (h >> 16)


def _rotl(x, r):
    return ((x << r) | (x >> (32 - r))) & 0xFFFFFFFF


def murmur3_x86_128_low64(data):
    """MurmurHash3_x86_128 (seed 0), low 64 bits: what neuroglancer sharding uses. Only 8-byte keys here."""
    M, n = 0xFFFFFFFF, len(data)
    c1, c2, c3, c4 = 0x239b961b, 0xab0e9789, 0x38b34ae5, 0xa1e38b93
    h1 = h2 = h3 = h4 = 0
    tail = data
    k1 = k2 = 0
    if len(tail) > 4:
        for i in range(len(tail) - 1, 3, -1):
            k2 ^= tail[i] << ((i - 4) * 8)
        k2 = (k2 * c2) & M; k2 = _rotl(k2, 16); k2 = (k2 * c3) & M; h2 ^= k2
    for i in range(min(len(tail), 4) - 1, -1, -1):
        k1 ^= tail[i] << (i * 8)
    k1 = (k1 * c1) & M; k1 = _rotl(k1, 15); k1 = (k1 * c2) & M; h1 ^= k1
    h1 ^= n; h2 ^= n; h3 ^= n; h4 ^= n
    h1 = (h1 + h2 + h3 + h4) & M
    h2 = (h2 + h1) & M; h3 = (h3 + h1) & M; h4 = (h4 + h1) & M
    h1, h2, h3, h4 = _fmix(h1), _fmix(h2), _fmix(h3), _fmix(h4)
    h1 = (h1 + h2 + h3 + h4) & M
    h2 = (h2 + h1) & M
    return h1 | (h2 << 32)


class Sharded:
    """Reads one key of a neuroglancer 'uint64 sharded v1' index with HTTP range requests."""

    def __init__(self, base, sh):
        self.base, self.sh, self.cache = base, sh, {}

    def get(self, key):
        sh = self.sh
        h = murmur3_x86_128_low64(struct.pack("<Q", key >> sh["preshift_bits"]))
        mini = h & ((1 << sh["minishard_bits"]) - 1)
        shard = (h >> sh["minishard_bits"]) & ((1 << sh["shard_bits"]) - 1)
        url = f"{self.base}/{shard:0{-(-sh['shard_bits'] // 4)}x}.shard"
        idx_end = 16 << sh["minishard_bits"]
        if (url, mini) not in self.cache:
            a, b = struct.unpack("<QQ", get(url, (16 * mini, 16 * mini + 16)))
            table = {}
            if b > a:
                raw = gzip.decompress(get(url, (idx_end + a, idx_end + b)))
                arr = np.frombuffer(raw, "<u8").reshape(3, -1)
                ids, pos = np.cumsum(arr[0]), 0
                for i in range(arr.shape[1]):
                    pos += int(arr[1, i])
                    table[int(ids[i])] = (idx_end + pos, int(arr[2, i]))
                    pos += int(arr[2, i])
            self.cache[(url, mini)] = table
        ent = self.cache[(url, mini)].get(int(key))
        if ent is None:
            return None
        return gzip.decompress(get(url, (ent[0], ent[0] + ent[1])))


def synapse_regions(body_ids, roi_labels):
    """(n_neurons, n_roi_labels) synapse counts per region (inputs + outputs). Cached and resumable."""
    path = os.path.join(DATA, "mcns_syn_regions.npz")
    counts = np.zeros((len(body_ids), len(roi_labels)), np.int32)
    done = np.zeros(len(body_ids), bool)
    if os.path.exists(path):
        d = np.load(path)
        if np.array_equal(d["body_ids"], body_ids):
            counts, done = d["counts"], d["done"]
    info = json.loads(get(SYN + "/info"))
    props = info["properties"]
    # record layout: line geometry (2 x 3 float32), then 4-byte, 2-byte and 1-byte properties, padded to 4
    size = {"float32": 4, "uint32": 4, "int32": 4, "int16": 2, "uint16": 2, "int8": 1, "uint8": 1}
    off, roi_off = 24, None
    for width in (4, 2, 1):
        for p in props:
            if size[p["type"]] == width:
                if p["id"] == "primary_roi":
                    roi_off = off
                off += width
    rec = (off + 3) // 4 * 4
    readers = [Sharded(f"{SYN}/{r['key']}", r["sharding"]) for r in info["relationships"]]

    def one(i):
        c = np.zeros(len(roi_labels), np.int64)
        for rd in readers:
            raw = rd.get(int(body_ids[i]))
            if raw:
                n = struct.unpack_from("<Q", raw, 0)[0]
                a = np.frombuffer(raw, np.uint8, n * rec, 8).reshape(n, rec)
                roi = a[:, roi_off:roi_off + 2].copy().view("<i2").ravel()
                roi = roi[(roi >= 0) & (roi < len(roi_labels))]
                c += np.bincount(roi, minlength=len(roi_labels))
        return i, c

    todo = np.flatnonzero(~done)
    t0 = time.time()
    with ThreadPoolExecutor(24) as ex:
        for k, (i, c) in enumerate(ex.map(one, todo)):
            counts[i], done[i] = c, True
            if (k + 1) % 250 == 0 or k + 1 == len(todo):
                np.savez_compressed(path, body_ids=body_ids, counts=counts, done=done)
                print(f"  synapses: {done.sum()}/{len(done)} neurons ({time.time() - t0:.0f} s)", flush=True)
    return counts


# ---------------------------------------------------------------------------------------- main
def main():
    os.makedirs(DATA, exist_ok=True)
    print("1/3 region meshes")
    ms = meshes()
    names = [m[0] for m in ms]
    print(f"    {len(ms)} regions")
    print("2/3 picture")
    lab, shade = picture(ms)
    print(f"    {lab.shape[1]} x {lab.shape[0]} px")
    print("3/3 where each neuron of the slice has its synapses")
    body_ids = np.load(os.path.join(ROOT, "brain", "mcns_slice.npz"))["body_ids"]
    info = json.loads(get(SYN + "/info"))
    roi_labels = [p for p in info["properties"] if p["id"] == "primary_roi"][0]["enum_labels"]
    counts = synapse_regions(body_ids, roi_labels)
    # synapse region label -> picture region index (1..len(names)); 0 = not drawn (outside, nerves)
    to_pic = np.array([names.index(l) + 1 if l in names else 0 for l in roi_labels])
    per_region = np.zeros((len(body_ids), len(names) + 1))
    np.add.at(per_region.T, to_pic, counts.T.astype(float))
    per_region[:, 0] = 0
    frac = per_region / np.maximum(per_region.sum(1, keepdims=True), 1)
    top = np.argsort(-frac, axis=1)[:, :TOP_K]
    w = np.take_along_axis(frac, top, 1)
    group = np.array([len(GROUPS) - 1] + [group_of(n) for n in names], np.uint8)   # index 0 unused
    np.savez_compressed(OUT, label=lab, shade=shade, region_names=np.array([""] + names),
                        region_group=group, group_names=np.array([g[0] for g in GROUPS]),
                        group_colors=np.array([g[1] for g in GROUPS], np.uint8),
                        neuron_regions=top.astype(np.uint8), neuron_weights=w.astype(np.float16),
                        source=np.array("MCNS v1.0 neuropil meshes + synapse table (Janelia FlyEM, CC-BY)"))
    print("saved", OUT, f"({os.path.getsize(OUT) / 1e3:.0f} kB)")


if __name__ == "__main__":
    main()
