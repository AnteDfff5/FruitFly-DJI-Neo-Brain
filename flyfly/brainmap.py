"""The MCNS brain picture for the app: every brain region (neuropil) in its FlyWire-guide colour,
muted when the neurons that have their synapses there are quiet, bright when they fire.

The picture and the neuron -> region table come from tools/make_brain_map.py (brain/mcns_map.npz):
an isometric view of the MCNS neuropil meshes (brain + nerve cord), and for each neuron of our brain
slice the regions where most of its synapses are (from the MCNS synapse table).
"""
import os

import numpy as np

MAP_FILE = os.path.join(os.path.dirname(__file__), "..", "brain", "mcns_map.npz")
FULL_HZ = 30.0       # mean firing (Hz) of a region's neurons that shows it fully bright
WINDOW_TICKS = 2     # firing counted over the last 2 brain steps (100 ms): bright at once, without flicker


class BrainMap:
    def __init__(self, path=MAP_FILE):
        d = np.load(path)
        self.label = d["label"].astype(np.intp)                       # region index per pixel, 0 = background
        self.shade = d["shade"].astype(np.float32)[..., None] / 255.0
        self.alpha = (self.label > 0).astype(np.float32)[..., None]
        self.region_names = [str(s) for s in d["region_names"]]
        self.region_group = d["region_group"].astype(int)
        self.group_names = [str(s) for s in d["group_names"]]
        self.group_colors = d["group_colors"].astype(np.float32) / 255.0
        self.nr = d["neuron_regions"].astype(np.intp)                 # (n_neurons, k) region indices
        self.nw = d["neuron_weights"].astype(np.float32)              # (n_neurons, k) share of its synapses
        n_reg = len(self.region_names)
        # neighbouring regions of one group get slightly different shades (like the FlyWire guide)
        seen = {}
        bright = np.zeros((n_reg, 3), np.float32)
        for r in range(1, n_reg):
            g = self.region_group[r]
            k = seen.get(g, 0)
            seen[g] = k + 1
            bright[r] = np.clip(self.group_colors[g] * (1.0, 0.86, 1.1, 0.93, 1.05)[k % 5], 0, 1)
        grey = bright.mean(1, keepdims=True)
        self.bright = np.clip(grey + (bright - grey) * 1.25, 0, 1)        # active: a bit more saturated
        self.muted = 0.40 * (0.5 * bright + 0.5 * grey) + 0.05              # dim and greyish when quiet
        self.used = np.bincount(self.nr.ravel(), self.nw.ravel(), minlength=n_reg) > 0.5   # regions our slice uses
        self.norm = np.maximum(np.bincount(self.nr.ravel(), self.nw.ravel(), minlength=n_reg), 1e-6)
        self.level = np.zeros(n_reg, np.float32)                      # 0 = quiet .. 1 = fully active
        self.recent = []                                              # the last few steps' firing rates
        self.height, self.width = self.label.shape

    def update(self, counts, ms, dt=None):
        """counts: spikes of every neuron during the last `ms` milliseconds (Brain.last_counts).
        No fading: a region shows how its neurons fire right now (the last 100 ms)."""
        self.recent = (self.recent + [counts.astype(np.float32) / (ms / 1000.0)])[-WINDOW_TICKS:]
        rate = sum(self.recent) / len(self.recent)
        mean = np.bincount(self.nr.ravel(), (self.nw * rate[:, None]).ravel(), minlength=len(self.norm)) / self.norm
        self.level = np.clip(np.log1p(mean) / np.log1p(FULL_HZ), 0, 1).astype(np.float32)
        self.level[0] = 0.0

    def colors(self):
        lv = self.level[:, None]
        return self.muted * (1 - lv) + self.bright * lv

    def rgba(self):
        """(H, W, 4) float32 picture, 0..1, transparent background."""
        rgb = self.colors()[self.label] * self.shade
        return np.concatenate([rgb, self.alpha], axis=2)

    def bgr(self, background=(25, 25, 25)):
        """(H, W, 3) uint8 picture for OpenCV (recordings)."""
        rgb = self.colors()[self.label] * self.shade
        bg = np.array(background[::-1], np.float32) / 255.0
        out = rgb * self.alpha + bg * (1 - self.alpha)
        return (out[..., ::-1] * 255).astype(np.uint8)

    def legend(self):
        """[(group name, (r, g, b) 0..1, used by our brain slice)] for the groups in the picture."""
        out = []
        for g, name in enumerate(self.group_names):
            regs = np.flatnonzero(self.region_group == g)
            regs = regs[regs > 0]
            if len(regs):
                out.append((name, tuple(self.group_colors[g]), bool(self.used[regs].any())))
        return out
