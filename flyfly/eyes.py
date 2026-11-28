"""The fly's eyes: camera frame -> what the fly's visual neurons would report.

We do not simulate the fly's optic lobe. Instead this code measures the things its
visual projection neurons are known to signal, and the nerve cord (cord.py) feeds them
to those neurons in the brain:

  fruit      best red, round, solid blob (seen for >= 0.3 s)  -> LC10 (small object)
  expansion  how fast the image grows on the left / centre / right -> LPLC1 (approach)
             and, when it grows fast, LC4 + LPLC2 (looming -> escape)
  blank      the centre of the view has no detail (plain wall close ahead)

Expansion = divergence of the optic flow (1/s). For a surface straight ahead it is about
2 / time-to-contact. The drone's own turning is removed first (like the fly's
efference copy), so turning in place does not look like something approaching.
"""
import numpy as np
import cv2


class Eyes:
    def __init__(self, cfg, hfov_deg, mask=None):
        """mask: optional True/False image (same shape as the frames): False = ignore these pixels
        (e.g. the DJI Fly joysticks drawn over the camera picture)."""
        self.cfg = cfg
        self.hfov = np.radians(hfov_deg)
        self.mask = mask
        self._mask_small = {}        # mask resized to each image size used (fruit, optic flow)
        self.prev = None
        self.track = None            # current fruit candidate: dict(x, y, r, since, last)
        self.fruit_search = cfg["fruit"].get("search", True)   # B key toggles
        self.fruit_on = False
        self.exp = np.zeros(3)       # smoothed expansion L, C, R (obstacles)
        self.exp_esc = np.zeros(3)   # same, but several tiles must agree (escape decision)
        self.yaw_rate_seen = 0.0     # turn rate used for de-rotation (from the gyro, or measured from the image)
        self.yaw_measured = False    # True when this picture's turn was measured from the image (no gyro)
        self.t = 0.0

    # ------------------------------------------------------------------ fruit
    def find_red_circles(self, img):
        c = self.cfg["fruit"]
        h, w = img.shape[:2]
        scale = 320.0 / w
        small = cv2.resize(img, (320, int(round(h * scale))), interpolation=cv2.INTER_AREA)
        hsv = cv2.cvtColor(small, cv2.COLOR_BGR2HSV)
        lo1 = np.array([0, c["min_sat"], c["min_val"]], np.uint8)
        hi1 = np.array([c["hue_low"], 255, 255], np.uint8)
        lo2 = np.array([c["hue_high"], c["min_sat"], c["min_val"]], np.uint8)
        hi2 = np.array([180, 255, 255], np.uint8)
        mask = cv2.inRange(hsv, lo1, hi1) | cv2.inRange(hsv, lo2, hi2)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
        if self.mask is not None:                     # ignore masked parts (DJI Fly's joysticks and buttons)
            mask[~self._small_mask(small.shape[1], small.shape[0])] = 0
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        sw, sh = small.shape[1], small.shape[0]
        out = []
        for cnt in contours:
            area = cv2.contourArea(cnt)
            if area < c["min_area_px"]:
                continue
            per = cv2.arcLength(cnt, True)
            circ = 4 * np.pi * area / (per * per + 1e-9)
            (cx, cy), rad = cv2.minEnclosingCircle(cnt)
            fill = area / (np.pi * rad * rad + 1e-9)
            if circ < c["min_roundness"] or fill < c["min_fill"]:
                continue
            score = circ * fill * np.sqrt(area)
            out.append(dict(x=2 * cx / sw - 1, y=2 * cy / sh - 1, r=rad / sw, score=score,
                            box=(cx / scale, cy / scale, rad / scale)))
        return sorted(out, key=lambda d: -d["score"])

    def update_fruit(self, img):
        c = self.cfg["fruit"]
        cands = self.find_red_circles(img)
        best = None
        if self.track is not None and cands:
            # prefer the blob closest to the one we are already following (no target hopping)
            near = [d for d in cands if np.hypot(d["x"] - self.track["x"], d["y"] - self.track["y"]) < 0.3 + 4 * self.track["r"]]
            best = near[0] if near else None
        if best is None and cands:
            best = cands[0]
            self.track = dict(since=self.t)           # the first blob, or a different one: confirm it from scratch
        if best is not None:
            self.track.update(best, last=self.t)
        if self.track is not None and self.t - self.track.get("last", -1e9) > c["lost_after_s"]:
            self.track = None
        seen_long = self.track is not None and self.t - self.track["since"] >= c["confirm_s"]
        visible_now = self.track is not None and self.track.get("last") == self.t
        self.fruit_on = bool(seen_long and (visible_now or self.fruit_on))
        if self.track is None:
            self.fruit_on = False
        return self.track if self.fruit_on else None

    # ------------------------------------------------------------------ looming
    def _small_mask(self, W, H):
        if self.mask is None:
            return None
        if (H, W) not in self._mask_small:
            m = cv2.resize(self.mask.astype(np.uint8), (W, H), interpolation=cv2.INTER_NEAREST) > 0
            k = int(self.cfg["loom"].get("mask_margin_px", 5))
            self._mask_small[(H, W)] = cv2.erode(m.astype(np.uint8), np.ones((k, k), np.uint8)) > 0
        return self._mask_small[(H, W)]

    def _rotation_homography(self, W, H, f, yaw, pitch, roll):
        """Pixel mapping previous -> current frame for a pure camera rotation
        (yaw + = turned right, pitch + = nose up, roll + = right side down; radians)."""
        K = np.array([[f, 0, (W - 1) / 2], [0, f, (H - 1) / 2], [0, 0, 1.0]])
        cy, sy = np.cos(yaw), np.sin(yaw)
        cp, sp = np.cos(pitch), np.sin(pitch)
        cr, sr = np.cos(roll), np.sin(roll)
        # camera axes: x right, y down, z forward. World points rotate opposite to the camera.
        Ry = np.array([[cy, 0, -sy], [0, 1, 0], [sy, 0, cy]])
        Rx = np.array([[1, 0, 0], [0, cp, sp], [0, -sp, cp]])
        Rz = np.array([[cr, sr, 0], [-sr, cr, 0], [0, 0, 1]])
        return K @ (Rz @ Rx @ Ry) @ np.linalg.inv(K)

    def _not_world(self, W, H, w, fruit):
        """Pixels that do not show the still world: the fruit, and patches that loomed fast in the last picture
        (a swatter coming at the drone). They would be taken for the world turning."""
        out = np.zeros((H, W), bool)
        if fruit is not None:
            cx, cy, rr = fruit["box"]
            sx = W / w
            out |= np.hypot(np.arange(W)[None, :] - cx * sx, np.arange(H)[:, None] - cy * sx) < 1.6 * rr * sx + 2
        last = getattr(self, "tiles", None)
        if last is not None:
            ex, ex_x, ex_y = last
            for j, i in zip(*np.nonzero(np.nan_to_num(ex) > self.cfg["loom"]["escape_start"])):
                out[ex_y[j]:ex_y[j + 1], ex_x[i]:ex_x[i + 1]] = True
        return out

    def _visual_yaw(self, prev, g, f, dt, exclude=None):
        """Estimate how fast we turn from the whole image (like the fly's wide-field motion neurons).
        1) coarse: the overall sideways shift of the picture (phase correlation copes with big jumps);
        2) fine: after undoing that, fit the leftover flow with u = a*(1+X^2) + b*X
           (a turn moves everything sideways by (1+X^2)*angle; forward motion spreads things symmetrically)."""
        H, W = g.shape
        win = cv2.createHanningWindow((W, H), cv2.CV_32F)
        (dx, _), resp = cv2.phaseCorrelate(prev.astype(np.float32), g.astype(np.float32), win)
        yaw0 = -np.arctan(dx / f) if resp > 0.05 else 0.0           # radians turned this frame (+ = right)
        Hm = self._rotation_homography(W, H, f, yaw0, 0.0, 0.0)
        warped = cv2.warpPerspective(prev, Hm, (W, H), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        flow = cv2.calcOpticalFlowFarneback(warped, g, None, 0.5, 3, 15, 3, 5, 1.2, 0)
        X = ((np.arange(W) - (W - 1) / 2) / f)[None, :].repeat(H, 0)
        tex = np.hypot(cv2.Sobel(g, cv2.CV_32F, 1, 0, ksize=3), cv2.Sobel(g, cv2.CV_32F, 0, 1, ksize=3))
        m = tex > self.cfg["loom"]["min_texture"]
        m[:, :int(0.12 * W)] = m[:, int(0.88 * W):] = False      # edges: new scenery, no match
        mk = self._small_mask(W, H)
        if mk is not None:
            m &= mk
        if exclude is not None:
            m &= ~exclude
        if m.sum() < 200:
            return float(yaw0 / dt)
        A = np.stack([1 + X[m] ** 2, X[m]], 1)
        coef, *_ = np.linalg.lstsq(A, flow[..., 0][m] / f, rcond=None)
        return float((yaw0 - coef[0]) / dt)                        # + = turning right

    def update_expansion(self, img, dt, yaw_rate, pitch_rate, roll_rate, fruit):
        c = self.cfg["loom"]
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if img.ndim == 3 else img
        h, w = gray.shape
        W = c["flow_width"]
        H = int(round(h * W / w))
        g = cv2.GaussianBlur(cv2.resize(gray, (W, H), interpolation=cv2.INTER_AREA), (3, 3), 0)
        mk = self._small_mask(W, H)
        self.yaw_measured = False
        if self.prev is None or self.prev.shape != g.shape or dt <= 0:
            self.prev = g
            return self.exp.copy(), [False, False, False]
        f = (W / 2) / np.tan(self.hfov / 2)                       # focal length in pixels
        if yaw_rate is None:                                      # no gyro: measure our turning from the image
            yaw_rate = self._visual_yaw(self.prev, g, f, dt, self._not_world(W, H, w, fruit))
            pitch_rate = roll_rate = 0.0
            self.yaw_measured = True
        self.yaw_rate_seen = yaw_rate
        # remove our own rotation (the fly's efference copy): turn the previous frame by the
        # rotation measured by the gyro, so the flow only has to explain translation
        Hm = self._rotation_homography(W, H, f, yaw_rate * dt, pitch_rate * dt, roll_rate * dt)
        prev = cv2.warpPerspective(self.prev, Hm, (W, H), flags=cv2.INTER_LINEAR, borderValue=0)
        seen = cv2.warpPerspective(np.full((H, W), 255, np.uint8), Hm, (W, H), flags=cv2.INTER_NEAREST, borderValue=0) > 0
        prev = np.where(seen, prev, g)            # scenery that just came into view: no motion info
        valid = cv2.erode(seen.astype(np.uint8), np.ones((1, 25), np.uint8)) > 0
        self.prev = g
        flow = cv2.calcOpticalFlowFarneback(prev, g, None, 0.5, 3, 11, 3, 5, 1.1, 0)
        xs = (np.arange(W) - (W - 1) / 2) / f                     # normalised image coords
        ys = (np.arange(H) - (H - 1) / 2) / f
        X, Y = np.meshgrid(xs, ys)
        u = flow[..., 0] / f
        v = flow[..., 1] / f
        gx = cv2.Sobel(g, cv2.CV_32F, 1, 0, ksize=3)
        gy = cv2.Sobel(g, cv2.CV_32F, 0, 1, ksize=3)
        tex = np.hypot(gx, gy)
        ok = (tex > c["min_texture"]) & valid
        if mk is not None:
            ok &= mk
        if fruit is not None:                                      # the fruit is not an obstacle
            cx, cy, rr = fruit["box"]
            sx = W / w
            m = np.hypot(np.arange(W)[None, :] - cx * sx, np.arange(H)[:, None] - cy * sx) < 1.6 * rr * sx + 2
            ok &= ~m
        r0, r1 = int(c["band_top"] * H), int(c["band_bottom"] * H)
        nx, ny = c["tiles_x"], c["tiles_y"]
        ex = np.full((ny, nx), np.nan)
        edges_x = np.linspace(0, W, nx + 1).astype(int)
        edges_y = np.linspace(r0, r1, ny + 1).astype(int)
        for j in range(ny):
            for i in range(nx):
                sl = (slice(edges_y[j], edges_y[j + 1]), slice(edges_x[i], edges_x[i + 1]))
                m = ok[sl]
                if m.sum() < c["min_tile_px"]:
                    continue
                A = np.stack([np.ones(m.sum()), X[sl][m], Y[sl][m]], 1)
                cu, *_ = np.linalg.lstsq(A, u[sl][m], rcond=None)
                cv_, *_ = np.linalg.lstsq(A, v[sl][m], rcond=None)
                ex[j, i] = (cu[1] + cv_[2]) / dt                  # divergence, 1/s
        self.tiles = (ex, edges_x, edges_y)
        # left / centre / right: the second-strongest tile in each third of the view
        # (an object covers several tiles; a single noisy tile should not look like one)
        thirds = np.array_split(np.arange(nx), 3)
        def kth(v, k):                                            # the k-th strongest tile
            v = np.sort(v[np.isfinite(v)])
            return float(v[-k]) if len(v) >= k else 0.0
        # obstacles: a trunk covers only a few small tiles -> the 2nd strongest tile (narrow, like an LPLC1
        # receptive field). Escape: needs several tiles to agree (3rd strongest), so a single noisy tile
        # never makes the fly panic.
        raw = np.clip([kth(ex[:, t].ravel(), int(c.get("pick", 2))) for t in thirds], 0, None)
        raw_esc = np.clip([kth(ex[:, t].ravel(), int(c.get("pick_escape", 3))) for t in thirds], 0, None)
        a = min(1.0, dt / c["smooth_s"])
        self.exp += a * (raw - self.exp)
        self.exp_esc += a * (raw_esc - self.exp_esc)
        # plain wall close by: almost no detail in that third of the view (left, centre, right)
        cy0, cy1 = int(0.25 * H), int(0.75 * H)
        cols = np.array_split(np.arange(W), 3)
        smooth = tex[cy0:cy1] < c["min_texture"]
        use = mk[cy0:cy1] if mk is not None else np.ones_like(smooth)
        blank = [bool(smooth[:, cs[0]:cs[-1] + 1][use[:, cs[0]:cs[-1] + 1]].mean() > c["blank_fraction"])
                 if use[:, cs[0]:cs[-1] + 1].any() else False for cs in cols]
        return self.exp.copy(), blank

    def __call__(self, img, dt, yaw_rate=0.0, pitch_rate=0.0, roll_rate=0.0):
        """img: BGR frame. Rates in rad/s: yaw + = turning right, pitch + = nose up,
        roll + = right side going down. Returns a dict."""
        self.t += dt
        if self.fruit_search:
            fruit = self.update_fruit(img)
        else:
            fruit, self.track, self.fruit_on = None, None, False
        exp, blank = self.update_expansion(img, dt, yaw_rate, pitch_rate, roll_rate, fruit)
        e2 = self.exp_esc
        return dict(fruit=fruit, exp_L=exp[0], exp_C=exp[1], exp_R=exp[2],
                    esc_L=float(e2[0]), esc_C=float(e2[1]), esc_R=float(e2[2]),
                    blank=blank[1], blank_L=blank[0], blank_R=blank[2],
                    yaw_rate=float(self.yaw_rate_seen) if self.yaw_measured else None)
