"""The fly brain: a spiking slice of the MCNS (male central nervous system) connectome.

Neuron model = Shiu et al. 2024 (Nature); equations and constants checked against their code
(github.com/philshiu/Drosophila_brain_model, model.py):

    dv/dt = (v_0 - v + g) / t_mbr      dg/dt = -g / tau      (both frozen while refractory)
    spike when v > v_th, then v = v_rst and g = 0, refractory for t_rfc
    a spike adds  w_syn * (synapse count * sign)  to g of each target, t_dly later

One difference, in how the camera drives the input neurons: Shiu et al. add each external Poisson spike
straight to v (and switch off the refractory period of driven neurons), so a neuron driven at 80 Hz fires
at exactly 80 Hz. Here each external spike adds w_syn * f_poi to g, like a very strong synapse. A driven
neuron then fires about 3 ms later and a little less often than the drive: 19 Hz at 20, 36 at 40, 65 at 80.
The drive settings (settings.toml) were tuned with this, so it is kept; tests/test_parts.py pins it.

The slice (brain/mcns_slice.npz) is made by tools/make_brain.py. It holds every neuron on a
short path from the eye/compass input neurons to the descending "command" neurons, plus the
giant fiber -> jump motor neuron (TTMn) escape path in the nerve cord.
"""
import os
import numpy as np
from numba import njit

DEFAULT_FILE = os.path.join(os.path.dirname(__file__), "..", "brain", "mcns_slice.npz")

# Lesions: silence some neurons and see what the fly can no longer do (the app's "Lesion" menu, --lesion).
# name -> (label in the app, neuron groups silenced, safe on a real drone)
LESIONS = {
    "none": ("None (intact)", [], True),
    "giant_fibre": ("Giant fibre: no escape", ["GF_L", "GF_R"], True),
    "landing": ("Landing neuron: never lands", ["DNp07_L", "DNp07_R"], True),
    "turn_left": ("Left turn neuron: no left turns", ["DNa02_L"], False),
    "goal": ("Goal steering (PFL3)", ["PFL3_L", "PFL3_R"], False),
    "fruit": ("Fruit input (LC10): ignores fruit", ["fruit_L", "fruit_R"], False),
    "obstacle": ("Obstacle side (DNp06): hits trees", ["DNp06_L", "DNp06_R"], False),
}


@njit(cache=True)
def _seed(s):
    np.random.seed(s)


@njit(cache=True)
def _run(steps, v, g, ref, buf, t0, indptr, indices, w, drive_idx, drive_p, w_in,
         a, b, c, v_0, v_th, v_rst, n_rfc, counts):
    n = v.shape[0]
    n_dly = buf.shape[0]
    spk = np.empty(n, np.int32)
    for s in range(steps):
        slot = (t0 + s) % n_dly
        arrive = buf[slot]
        # 1) integrate (exact solution of the linear equations over one step)
        ns = 0
        for i in range(n):
            if ref[i] > 0:
                ref[i] -= 1
            else:
                gi = g[i]
                if -1e-6 < gi < 1e-6:        # flush tiny values: "denormal" floats are ~100x slower
                    gi = 0.0
                v[i] = v_0 + (v[i] - v_0 - c * gi) * a + c * gi * b
                g[i] = gi * b
                if v[i] > v_th:
                    spk[ns] = i
                    ns += 1
        # 2) synaptic input that arrives now (spikes from t_dly ago) + external Poisson input
        for i in range(n):
            g[i] += arrive[i]
            arrive[i] = 0.0
        for k in range(drive_idx.shape[0]):
            if np.random.random() < drive_p[k]:
                g[drive_idx[k]] += w_in
        # 3) reset the neurons that spiked, and send their spikes (they arrive n_dly steps later)
        for q in range(ns):
            j = spk[q]
            v[j] = v_rst
            g[j] = 0.0
            ref[j] = n_rfc
            counts[j] += 1
            for k in range(indptr[j], indptr[j + 1]):
                arrive[indices[k]] += w[k]
    return t0 + steps


class Brain:
    """Spiking fly brain. Typical use, once per control tick:

        brain.set_input("fruit_L", 80.0)      # Hz of Poisson drive to that neuron group
        rates = brain.run(50)                 # simulate 50 ms, returns {group: Hz}
    """

    def __init__(self, path=DEFAULT_FILE, w_syn=0.275, f_poi=250.0, dt=0.1, v_0=-52.0, v_rst=-52.0,
                 v_th=-45.0, t_mbr=20.0, tau=5.0, t_rfc=2.2, t_dly=1.8, seed=0, shuffle=False, wiring_seed=None):
        d = np.load(path, allow_pickle=False)
        self.n = int(d["n"])
        indptr = d["indptr"].astype(np.int64)
        indices = d["indices"].astype(np.int32)
        syn = d["weights"].astype(np.float32)
        if shuffle:   # control experiment: same neurons and synapse counts, random wiring
            indices, syn = _shuffle_wiring(indptr, indices, syn, self.n, seed if wiring_seed is None else wiring_seed)
        self.indptr, self.indices = indptr, indices
        self.w = syn * np.float32(w_syn)
        self.groups = {k[2:]: d[k].astype(np.int32) for k in d.files if k.startswith("g_")}
        self.trim = {k[5:]: d[k].astype(float) for k in d.files if k.startswith("trim_")}
        # labels (tools/make_brain.py): cell type and MCNS instance name of every neuron, and for the visual
        # input neurons the eye column they look at (NaN for all others). Not used for flying yet.
        self.types = _labels(d, "types", self.n)
        self.instances = _labels(d, "instances", self.n)
        self.eye_h1 = d["eye_h1"].astype(float) if "eye_h1" in d.files else None
        self.eye_h2 = d["eye_h2"].astype(float) if "eye_h2" in d.files else None
        self.dead = np.zeros(self.n, bool)                       # silenced neurons (lesions)
        self.dt = dt
        self.w_in = np.float32(w_syn * f_poi)
        self.a = np.float32(np.exp(-dt / t_mbr))
        self.b = np.float32(np.exp(-dt / tau))
        self.c = np.float32(tau / (tau - t_mbr))
        self.v_0, self.v_th, self.v_rst = np.float32(v_0), np.float32(v_th), np.float32(v_rst)
        self.n_rfc = int(round(t_rfc / dt))
        self.n_dly = max(1, int(round(t_dly / dt)))
        self.drive = {}
        self.drive_each = {}                                     # name -> (neurons, Hz each): set_each()
        self.seed = seed
        self.reset()

    def reset(self):
        self.v = np.full(self.n, self.v_0, np.float32)
        self.g = np.zeros(self.n, np.float32)
        self.ref = np.zeros(self.n, np.int32)
        self.buf = np.zeros((self.n_dly, self.n), np.float32)
        self.t = 0
        self.drive.clear()
        self.drive_each.clear()
        _seed(self.seed)

    def set_input(self, group, hz):
        """Poisson drive (Hz) to every neuron of a group; 0 removes it."""
        if hz > 0:
            self.drive[group] = float(hz)
        else:
            self.drive.pop(group, None)

    def set_each(self, name, neurons, hz):
        """Poisson drive with its own rate for every neuron (e.g. a bump of activity on the compass neurons).
        hz=None removes it."""
        if hz is None:
            self.drive_each.pop(name, None)
            return
        neurons, hz = np.asarray(neurons, np.int32), np.asarray(hz, float)
        on = hz > 0
        if on.any():
            self.drive_each[name] = (neurons[on], hz[on])
        else:
            self.drive_each.pop(name, None)

    def clear_inputs(self):
        self.drive.clear()
        self.drive_each.clear()

    def silence(self, neurons=None):
        """Lesion: these neurons (indices, or a group name like "GF_L") never fire again, as if cut out.
        silence() without anything brings all of them back."""
        was = self.dead.copy()
        self.dead[:] = False
        if neurons is not None:
            for x in ([neurons] if isinstance(neurons, str) else neurons):
                self.dead[self.groups[x] if isinstance(x, str) else x] = True
        back = was & ~self.dead                    # back from a lesion: awake again, starting from rest
        self.ref[back] = 0
        self.g[back] = 0.0
        self.v[back] = self.v_0

    def where(self, cell_type):
        """Indices of the neurons of one cell type (e.g. "EPG", "DNp01")."""
        return np.flatnonzero(np.array(self.types) == cell_type)

    def run(self, ms):
        """Simulate `ms` milliseconds. Returns firing rate (Hz) of every named group."""
        counts = self.run_counts(ms)
        self.last_counts, self.last_ms = counts, ms          # every neuron's spikes (for the brain map)
        sec = ms / 1000.0
        return {k: counts[idx].sum() / (len(idx) * sec) if len(idx) else 0.0 for k, idx in self.groups.items()}

    def run_counts(self, ms):
        steps = int(round(ms / self.dt))
        parts = [(self.groups[k], np.full(len(self.groups[k]), hz)) for k, hz in self.drive.items()]
        parts += list(self.drive_each.values())
        if parts:
            idx = np.concatenate([n for n, _ in parts]).astype(np.int32)
            p = np.concatenate([h for _, h in parts]).astype(np.float64) * self.dt * 1e-3
        else:
            idx, p = np.zeros(0, np.int32), np.zeros(0, np.float64)
        counts = np.zeros(self.n, np.int32)
        if self.dead.any():                  # a silenced neuron stays "refractory": it takes no input and never fires
            self.ref[self.dead] = 1 << 30
            self.g[self.dead] = 0.0
        self.t = _run(steps, self.v, self.g, self.ref, self.buf, self.t, self.indptr, self.indices, self.w,
                      idx, p, self.w_in, self.a, self.b, self.c, self.v_0, self.v_th, self.v_rst, self.n_rfc, counts)
        return counts


def _labels(d, key, n):
    """A stored label list (one entry per neuron), or None if the file has none or an old, unusable one
    (files made before the labels were joined with "|" used commas, which two MCNS type names contain)."""
    if key not in d.files:
        return None
    out = str(d[key]).split("|")
    return out if len(out) == n else None


def eye_direction(h1, h2):
    """Eye column (MCNS hex coordinates) -> roughly where that neuron looks: (azimuth, elevation) in degrees.
    Azimuth 0 = straight ahead, + = toward that eye's own side (so the left eye's + is the fly's left), up to
    about 165 at the back and -15 across the midline (both eyes see the front). Elevation + = up.
    hex1 - hex2 runs from the back (-19) to the front (+16) of the eye, hex1 + hex2 from the bottom (7) to
    the top (72), the equator is near 39.5 (tools/make_brain.py, eye_columns). The scale (5.1 and 2.5 degrees
    per step) assumes the eye spans 180 degrees side to side and 165 top to bottom: approximate."""
    h1, h2 = np.asarray(h1, float), np.asarray(h2, float)
    return 5.1 * (16.0 - (h1 - h2)) - 15.0, 2.5 * ((h1 + h2) - 39.5)


def _shuffle_wiring(indptr, indices, syn, n, seed):
    """Control brain: who connects to whom is random, everything else stays.

    The targets of all exciting synapses are shuffled among themselves, and those of all inhibiting ones
    among themselves. So every neuron keeps how many connections it sends and receives (exciting and
    inhibiting counted apart) and how strong each outgoing one is; only the partners change. Neurons that get
    no input in the real slice (the camera-driven eye neurons) get none here either."""
    rng = np.random.default_rng(seed + 12345)
    new = indices.copy()
    for m in (syn > 0, syn < 0):
        new[m] = rng.permutation(indices[m])
    return new, syn
