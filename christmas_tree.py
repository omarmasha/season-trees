"""
"Christmas tree" with Python 🎄🎁  — detailed edition
A shaded 3D Christmas tree rendered onto a fine character grid
(terminal-style pixel art). The tree grows, then the star, garlands,
skirt and presents appear, then ornaments pop in and the lights twinkle,
all while it spins and snow falls.

Requirements:  pip install numpy pygame
Run:           python christmas_tree.py
Keys:          F11 or F = full screen on/off | R = replay | SPACE = pause spin
               UP/DOWN = spin speed | ESC = leave full screen / quit
"""
import math
import sys

import numpy as np
import pygame

# ------------------------------------------------------------------ settings
W, H = 1000, 980
CELL_W, CELL_H = 5, 7             # smaller cells = more detail
FONT_SIZE = 9
FPS = 30
CHARS = " .,:;-=+*%#@"            # dark -> bright
CAM_DIST = 6.5
TILT = 0.36                       # camera looks down at the tree
SPIN_SPEED = 1.1                  # radians per second
LIGHT = np.array([-0.55, 0.65, -0.6]); LIGHT /= np.linalg.norm(LIGHT)
HALF = LIGHT + np.array([0, 0, -1.0]); HALF /= np.linalg.norm(HALF)

# build timeline (seconds)
T_TREE, T_STAR, T_GARLAND, T_SKIRT, T_GIFTS, T_LIGHTS, T_ORN = 0.0, 3.0, 3.2, 3.4, 3.8, 5.0, 5.6

rng = np.random.default_rng(3)

NEEDLE = np.array([(28, 110, 38), (38, 135, 48), (55, 160, 58), (32, 120, 42),
                   (75, 185, 72), (22, 92, 32), (95, 200, 85)], float)
ORN_COLS = [(225, 35, 40), (250, 185, 40), (55, 105, 235), (240, 120, 190),
            (150, 70, 215), (245, 130, 35), (215, 215, 230), (190, 25, 55), (40, 180, 170)]
LIGHT_COLS = [(255, 230, 120), (255, 80, 80), (90, 160, 255), (120, 255, 140), (255, 140, 230)]
GIFTS = [  # (box, ribbon, pattern color)
    ((140, 70, 205), (250, 205, 70), (190, 130, 240)), ((40, 150, 70), (225, 40, 40), (230, 230, 230)),
    ((225, 45, 45), (250, 215, 90), (250, 250, 250)), ((45, 95, 225), (250, 195, 55), (150, 190, 255)),
    ((235, 120, 40), (245, 245, 245), (255, 200, 120)), ((210, 50, 130), (255, 225, 120), (255, 150, 200)),
    ((60, 170, 160), (230, 50, 60), (220, 250, 240)), ((230, 200, 60), (200, 40, 40), (255, 240, 170)),
    ((180, 30, 40), (40, 150, 70), (240, 240, 240)), ((70, 60, 180), (230, 230, 240), (140, 130, 230))]
GOLD = np.array((255, 200, 45), float)

# kinds: 0 tree grow-in, 1 pop, 2 drop, 3 skirt spread, 4 shiny pop, 5 star, 6 light
class Cloud:
    def __init__(self):
        self.d = {k: [] for k in ("p", "n", "c", "t0", "dur", "kind", "anchor", "phase")}

    def add(self, p, n, c, t0, dur, kind, anchor=None, phase=None):
        k = len(p)
        self.d["p"].append(np.asarray(p, float))
        self.d["n"].append(np.asarray(n, float))
        self.d["c"].append(np.broadcast_to(np.asarray(c, float), (k, 3)))
        self.d["t0"].append(np.broadcast_to(np.asarray(t0, float), (k,)))
        self.d["dur"].append(np.full(k, dur))
        self.d["kind"].append(np.full(k, kind))
        self.d["anchor"].append(np.asarray(p, float) if anchor is None
                                else np.broadcast_to(np.asarray(anchor, float), (k, 3)))
        self.d["phase"].append(np.zeros(k) if phase is None else np.broadcast_to(np.asarray(phase, float), (k,)))

    def done(self):
        out = {}
        for k, v in self.d.items():
            a = np.concatenate(v)
            out[k] = a if k == "kind" else a.astype(np.float32)
        return out


TREE_TOP, TREE_BOT = 1.6, -0.7
TIERS = 7


def tree_radius(h):                       # h: 0 top .. 1 bottom
    frac = (h * TIERS) % 1.0
    return 1.15 * h * (0.66 + 0.34 * frac ** 1.3) + 0.03


def h_to_y(h):
    return TREE_TOP - h * (TREE_TOP - TREE_BOT)


def unit(v):
    return v / np.linalg.norm(v, axis=-1, keepdims=True)


def build_tree(cloud):
    # 1) dense inner foliage so there are no holes
    n = 22000
    h = rng.random(n) ** 0.75
    a = rng.uniform(0, 2 * np.pi, n)
    r = tree_radius(h) * rng.uniform(0.75, 0.97, n)
    p = np.column_stack([r * np.cos(a), h_to_y(h), r * np.sin(a)])
    nrm = unit(np.column_stack([np.cos(a), np.full(n, 0.5), np.sin(a)]) + rng.normal(0, 0.4, (n, 3)))
    col = NEEDLE[rng.integers(0, len(NEEDLE), n)] * 0.75
    cloud.add(p, nrm, col, T_TREE + h * 2.4, 0.6, 0)

    # 2) branches: drooping fronds per tier, each with needle tufts
    for tier in range(TIERS):
        h0 = (tier + 0.15) / TIERS
        h1 = (tier + 1.0) / TIERS
        nb = 14 + tier * 7
        for b in range(nb):
            a0 = (b + rng.random() * 0.6) / nb * 2 * np.pi + tier * 0.37
            hs = rng.uniform(h0, h1)
            length = tree_radius(min(hs + 0.02, 1.0))
            steps = 40
            s = np.linspace(0.15, 1.0, steps)
            droop = 0.10 * s ** 2 + 0.03 * s
            bx, bz = np.cos(a0) * length * s, np.sin(a0) * length * s
            by = h_to_y(hs) - droop
            # needle tufts around the branch spine
            m = steps * 9
            idx = rng.integers(0, steps, m)
            spread = 0.02 + 0.055 * s[idx]
            off = rng.normal(0, 1, (m, 3)) * spread[:, None]
            off[:, 1] *= 0.55
            pts = np.column_stack([bx[idx], by[idx], bz[idx]]) + off
            out = unit(np.column_stack([np.cos(a0) * np.ones(m), 0.9 * np.ones(m), np.sin(a0) * np.ones(m)]))
            nrm = unit(out + off * 9)
            shade = rng.uniform(0.85, 1.2, (m, 1))
            col = NEEDLE[rng.integers(0, len(NEEDLE), m)] * shade
            # lighter green at the tips, snow dusting on top of the tips
            tip = s[idx] > 0.8
            col[tip] = col[tip] * 1.15 + 15
            snow = (s[idx] > 0.88) & (off[:, 1] > 0.02) & (rng.random(m) < 0.12)
            col[snow] = rng.uniform(215, 250, (snow.sum(), 1)) * [0.95, 0.97, 1.0]
            nrm[snow] = unit(nrm[snow] + [0, 2.5, 0])
            cloud.add(pts, nrm, col, T_TREE + hs * 2.4 + rng.uniform(0, 0.2), 0.6, 0)

    # 3) trunk peeking out under the lowest branches
    n = 2500
    a = rng.uniform(0, 2 * np.pi, n)
    y = rng.uniform(TREE_BOT - 0.08, TREE_BOT + 0.15, n)
    p = np.column_stack([0.11 * np.cos(a), y, 0.11 * np.sin(a)])
    nrm = np.column_stack([np.cos(a), np.zeros(n), np.sin(a)])
    col = np.array([95, 60, 30]) * rng.uniform(0.7, 1.1, (n, 1))
    cloud.add(p, nrm, col, T_TREE + 2.4, 0.5, 0)


def sphere(center, rad, k):
    v = unit(rng.normal(0, 1, (k, 3)))
    return np.asarray(center) + v * rad, v


def build_star(cloud):
    top = np.array([0, TREE_TOP + 0.2, 0])
    n = 5000
    ang = rng.uniform(0, 2 * np.pi, n)
    seg = 2 * np.pi / 5
    k = ((ang + np.pi / 2) % seg) / seg
    edge = 0.42 + 0.58 * np.abs(1 - 2 * k) ** 1.6
    rr = 0.23 * edge * np.sqrt(rng.random(n))
    # beveled 3D star: thickness shrinks toward the edges
    thick = 0.07 * (1 - rr / (0.23 * edge + 1e-6)) + 0.008
    side = rng.choice([-1, 1], n)
    z = side * thick
    p = top + np.column_stack([rr * np.cos(ang), -rr * np.sin(ang), z])
    # facet normals: each arm has two faces (left/right of its ridge)
    ridge = np.round((ang + np.pi / 2) / seg) * seg - np.pi / 2
    facet = ridge + np.sign(ang - ridge) * 0.6
    nrm = unit(np.column_stack([np.cos(facet) * 0.7, -np.sin(facet) * 0.7, side * 1.0]))
    cloud.add(p, nrm, GOLD, T_STAR, 0.5, 5, top)


def build_garlands(cloud):
    # red/gold bead garland
    turns, n = 4.5, 6000
    t = np.sort(rng.random(n))
    h = 0.08 + 0.9 * t
    a = t * turns * 2 * np.pi
    r = tree_radius(h) + 0.04
    y = h_to_y(h) - 0.05
    bead = (t * 220).astype(int)
    tc = (bead + 0.5) / 220
    cen = np.column_stack([(tree_radius(0.08 + 0.9 * tc) + 0.085) * np.cos(tc * turns * 2 * np.pi),
                           h_to_y(0.08 + 0.9 * tc) - 0.05,
                           (tree_radius(0.08 + 0.9 * tc) + 0.085) * np.sin(tc * turns * 2 * np.pi)])
    v = unit(rng.normal(0, 1, (n, 3)))
    p = cen + v * 0.03
    col = np.where((bead % 2)[:, None] == 0, (225, 35, 35), (250, 195, 60))
    cloud.add(p, v, col, T_GARLAND + t * 1.2, 0.25, 4, cen)

    # gold tinsel, opposite direction, fuzzy
    n = 6000
    t = np.sort(rng.random(n))
    h = 0.15 + 0.82 * t
    a = -t * 3.5 * 2 * np.pi + 1.3
    r = tree_radius(h) + 0.08
    fuzz = rng.normal(0, 1, (n, 3)) * 0.014
    p = np.column_stack([r * np.cos(a), h_to_y(h) - 0.02, r * np.sin(a)]) + fuzz
    nrm = unit(rng.normal(0, 1, (n, 3)))
    col = np.array([235, 205, 120]) * rng.uniform(0.75, 1.15, (n, 1))
    cloud.add(p, nrm, col, T_GARLAND + 0.3 + t * 1.2, 0.25, 4)


def build_skirt(cloud, n=20000):
    r = 1.75 * np.sqrt(rng.random(n))
    a = rng.uniform(0, 2 * np.pi, n)
    wave = np.sin(a * 16)
    y = TREE_BOT - 0.12 + 0.018 * wave * (r / 1.75)
    p = np.column_stack([r * np.cos(a), y, r * np.sin(a)])
    nrm = unit(np.column_stack([0.25 * wave * np.cos(a), np.ones(n), 0.25 * wave * np.sin(a)]))
    col = np.array([205, 210, 228]) * rng.uniform(0.78, 1.0, (n, 1))
    # red trim band near the edge + white fluffy edge
    trim = (r > 1.45) & (r < 1.58)
    col[trim] = np.array([200, 35, 45]) * rng.uniform(0.85, 1.0, (trim.sum(), 1))
    edge = r >= 1.62
    col[edge] = rng.uniform(235, 255, (edge.sum(), 1))
    cloud.add(p, nrm, col, T_SKIRT + r / 1.75 * 0.5, 0.4, 3, p)


def box_faces(size, step):
    sx, sy, sz = size
    faces = [((-sx/2, sy, -sz/2), (sx, 0, 0), (0, 0, sz), (0, 1, 0)),
             ((-sx/2, 0, sz/2), (sx, 0, 0), (0, sy, 0), (0, 0, 1)),
             ((-sx/2, 0, -sz/2), (sx, 0, 0), (0, sy, 0), (0, 0, -1)),
             ((sx/2, 0, -sz/2), (0, 0, sz), (0, sy, 0), (1, 0, 0)),
             ((-sx/2, 0, -sz/2), (0, 0, sz), (0, sy, 0), (-1, 0, 0))]
    pts, nr = [], []
    for o, u, v, n in faces:
        o, u, v = map(np.array, (o, u, v))
        nu = max(2, int(np.linalg.norm(u) / step) + 1)
        nv = max(2, int(np.linalg.norm(v) / step) + 1)
        su, sv = np.meshgrid(np.linspace(0, 1, nu), np.linspace(0, 1, nv))
        pts.append(o + su.reshape(-1, 1) * u + sv.reshape(-1, 1) * v)
        nr.append(np.tile(np.array(n, float), (nu * nv, 1)))
    return np.concatenate(pts), np.concatenate(nr)


def build_gifts(cloud):
    #        angle  dist  (w, h, d)          rot   pattern
    specs = [(20, 1.32, (0.36, 0.30, 0.34), 0.3, "stripes"), (55, 1.50, (0.26, 0.20, 0.26), 1.1, "dots"),
             (95, 1.28, (0.42, 0.36, 0.32), -0.4, "plain"), (130, 1.48, (0.28, 0.26, 0.28), 0.7, "check"),
             (170, 1.30, (0.38, 0.28, 0.36), 0.2, "dots"), (205, 1.52, (0.24, 0.40, 0.24), -0.8, "stripes"),
             (240, 1.28, (0.34, 0.24, 0.42), 0.5, "plain"), (275, 1.48, (0.30, 0.30, 0.30), -0.2, "check"),
             (310, 1.30, (0.36, 0.22, 0.30), 0.9, "stripes"), (345, 1.52, (0.22, 0.18, 0.22), 0.1, "dots")]
    for i, (deg, dist, size, rot, pat) in enumerate(specs):
        box_c, rib_c, pat_c = GIFTS[i % len(GIFTS)]
        a = math.radians(deg)
        base = np.array([dist * math.cos(a), TREE_BOT - 0.11, dist * math.sin(a)])
        p, n = box_faces(size, 0.011)
        col = np.tile(np.array(box_c, float), (len(p), 1))
        u = p[:, 0] + p[:, 2] + p[:, 1]
        if pat == "stripes":
            m = (np.floor(u / 0.04) % 2) == 0
        elif pat == "dots":
            m = ((np.mod(p[:, 0], 0.06) - 0.03) ** 2 + (np.mod(p[:, 1] + p[:, 2], 0.06) - 0.03) ** 2) < 0.011 ** 2
        elif pat == "check":
            m = ((np.floor(p[:, 0] / 0.05) + np.floor(p[:, 1] / 0.05) + np.floor(p[:, 2] / 0.05)) % 2) == 0
        else:
            m = np.zeros(len(p), bool)
        col[m] = pat_c
        rib = (np.abs(p[:, 0]) < size[0] * 0.08) | (np.abs(p[:, 2]) < size[2] * 0.08)
        col[rib] = rib_c
        # bow: two loops + knot + tails
        parts = []
        for dx in (-0.05, 0.05):
            t = rng.uniform(0, 2 * np.pi, 400)
            tube = unit(rng.normal(0, 1, (400, 3))) * 0.012
            loop = np.column_stack([dx + 0.045 * np.cos(t) * np.sign(dx), size[1] + 0.04 + 0.035 * np.sin(t), np.zeros(400)])
            parts.append((loop + tube, unit(tube + [0, 0.004, 0])))
        kp, kn = sphere((0, size[1] + 0.02, 0), 0.02, 200)
        parts.append((kp, kn))
        bp = np.concatenate([q[0] for q in parts]); bn = np.concatenate([q[1] for q in parts])
        p = np.concatenate([p, bp]); n = np.concatenate([n, bn])
        col = np.concatenate([col, np.tile(rib_c, (len(bp), 1))])
        c, s = math.cos(rot), math.sin(rot)
        R = np.array([[c, 0, -s], [0, 1, 0], [s, 0, c]])
        p = p @ R.T + base; n = n @ R.T
        cloud.add(p, n, col, T_GIFTS + i * 0.15, 0.6, 2, base)


def build_ornaments(cloud, count=80):
    placed = []
    tries = 0
    while len(placed) < count and tries < 8000:
        tries += 1
        h = rng.uniform(0.08, 0.97) ** 0.8
        a = rng.uniform(0, 2 * np.pi)
        r = tree_radius(h) + 0.075
        c = np.array([r * math.cos(a), h_to_y(h) - 0.1, r * math.sin(a)])
        rad = rng.uniform(0.065, 0.1)
        if any(np.linalg.norm(c - q) < rad + qr + 0.015 for q, qr in placed):
            continue
        placed.append((c, rad))
        t0 = T_ORN + h * 2.2 + rng.uniform(0, 0.4)
        style = rng.choice(["plain", "band", "dots", "cane"], p=[0.45, 0.25, 0.18, 0.12])
        if style == "cane":                     # candy cane hanging on a branch
            k = 900
            s = rng.random(k)
            hook = s > 0.72
            ang = (s - 0.72) / 0.28 * np.pi
            centre = np.column_stack([np.zeros(k), -0.16 + s * 0.16, np.zeros(k)])
            centre[hook] = np.column_stack([0.035 - 0.035 * np.cos(ang[hook]), 0.035 * np.sin(ang[hook]), np.zeros(hook.sum())])
            tube = unit(rng.normal(0, 1, (k, 3)))
            q = centre + tube * 0.016
            rot = rng.uniform(0, np.pi)
            R = np.array([[math.cos(rot), 0, -math.sin(rot)], [0, 1, 0], [math.sin(rot), 0, math.cos(rot)]])
            q = q @ R.T + c + [0, 0.07, 0]
            stripe = (np.floor((s * 9 + tube[:, 0] * 0.4) * 2) % 2) == 0
            col = np.where(stripe[:, None], (230, 35, 40), (245, 245, 245))
            cloud.add(q, tube @ R.T, col, t0, 0.35, 4, c)
            continue
        base = np.array(ORN_COLS[rng.integers(len(ORN_COLS))], float)
        k = 750
        p, n = sphere(c, rad, k)
        col = np.tile(base, (k, 1))
        if style == "band":
            band = np.abs(n[:, 1]) < 0.18
            col[band] = (250, 215, 90) if base[0] < 240 or base[1] < 150 else (240, 240, 250)
            thin = np.abs(np.abs(n[:, 1]) - 0.45) < 0.06
            col[thin] = (250, 250, 250)
        elif style == "dots":
            g = np.abs(np.sin(n[:, 0] * 9) * np.sin(n[:, 1] * 9) * np.sin(n[:, 2] * 9)) > 0.55
            col[g] = (250, 250, 250)
        cap_p, cap_n = sphere(c + [0, rad, 0], rad * 0.28, 120)
        cloud.add(np.concatenate([p, cap_p]), np.concatenate([n, cap_n]),
                  np.concatenate([col, np.tile((200, 175, 90), (120, 1))]), t0, 0.35, 4, c)


def build_lights(cloud, count=170):
    t = rng.random(count)
    h = 0.06 + 0.92 * t
    a = rng.uniform(0, 2 * np.pi, count)
    r = tree_radius(h) + 0.07
    cen = np.column_stack([r * np.cos(a), h_to_y(h) - rng.uniform(0.02, 0.1, count), r * np.sin(a)])
    for i in range(count):
        p, n = sphere(cen[i], 0.022, 90)
        cloud.add(p, n, LIGHT_COLS[rng.integers(len(LIGHT_COLS))],
                  T_LIGHTS + h[i] * 0.8, 0.2, 6, cen[i], rng.uniform(0, 2 * np.pi))


cloud = Cloud()
build_tree(cloud); build_star(cloud); build_garlands(cloud); build_skirt(cloud)
build_gifts(cloud); build_ornaments(cloud); build_lights(cloud)
S = cloud.done()
N = len(S["p"])
SCATTER = (rng.normal(0, 1, (N, 3)) * 0.6).astype(np.float32)
KIND = S["kind"]
IS_TREE, IS_POP, IS_DROP, IS_SKIRT = KIND == 0, np.isin(KIND, (1, 4, 5, 6)), KIND == 2, KIND == 3
IS_SHINY, IS_STAR, IS_LIGHT = KIND == 4, KIND == 5, KIND == 6
T_END = float((S["t0"] + S["dur"]).max()) + 0.05
ALL = np.arange(N)

# ------------------------------------------------------------------ pygame
pygame.init()
# SCALED keeps the drawing at W x H and stretches it to fit the window/monitor,
# RESIZABLE enables the maximize button.
screen = pygame.display.set_mode((W, H), pygame.SCALED | pygame.RESIZABLE)
pygame.display.set_caption("Christmas Tree")
clock = pygame.time.Clock()
font = pygame.font.SysFont("consolas,dejavusansmono,couriernew,monospace", FONT_SIZE, bold=True)
COLS, ROWS = W // CELL_W, H // CELL_H

_glyphs = {}
def glyph(ch, q):
    g = _glyphs.get((ch, q))
    if g is None:
        col = ((q >> 10) * 8 + 4, ((q >> 5) & 31) * 8 + 4, (q & 31) * 8 + 4)
        g = _glyphs[(ch, q)] = font.render(ch, True, col)
    return g

snow = np.column_stack([rng.uniform(0, W, 420), rng.uniform(0, H, 420), rng.uniform(0.3, 1.5, 420)])


def ease_out(t):
    t = np.clip(t, 0, 1)
    return 1 - (1 - t) ** 3


def ease_back(t):
    t = np.clip(t, 0, 1)
    return 1 + 2.7 * (t - 1) ** 3 + 1.7 * (t - 1) ** 2


def render(t, angle):
    if t > T_END:                       # build finished: skip all animation work
        sel = ALL
        p = S["p"]
        kind = KIND
        n, c = S["n"], S["c"]
        return draw(t, angle, sel, p, kind, n, c)
    prog = (t - S["t0"]) / S["dur"]
    vis = prog > 0
    if not vis.any():
        return
    sel = np.nonzero(vis)[0]
    p = S["p"][sel].copy()
    pr = prog[sel]
    kind = KIND[sel]
    anc = S["anchor"][sel]

    m = IS_TREE[sel]
    if m.any():
        p[m] += SCATTER[sel][m] * (1 - ease_out(pr[m]))[:, None]
    m = IS_POP[sel]
    if m.any():
        p[m] = anc[m] + (p[m] - anc[m]) * ease_back(pr[m])[:, None]
    m = IS_DROP[sel]
    if m.any():
        p[m, 1] += (1 - ease_out(pr[m])) ** 2 * 2.5
    m = IS_SKIRT[sel]
    if m.any():
        k = ease_out(pr[m])[:, None]
        p[m] = anc[m] * np.array([1, 0, 1]) * k + anc[m] * [0, 1, 0]

    n, c = S["n"][sel], S["c"][sel]
    draw(t, angle, sel, p, kind, n, c)


def draw(t, angle, sel, p, kind, n, c):
    ca, sa = math.cos(angle), math.sin(angle)
    ct, st = math.cos(TILT), math.sin(TILT)
    still = kind == 5

    def xform(v):
        x = np.where(still, v[:, 0], v[:, 0] * ca - v[:, 2] * sa)
        z = np.where(still, -v[:, 2], v[:, 0] * sa + v[:, 2] * ca)
        y = v[:, 1]
        return np.column_stack([x, y * ct + z * st, -y * st + z * ct])

    pv, nv = xform(p), xform(n)

    # back-face culling (keeps it fast, z-buffer handles the rest)
    keep = (nv[:, 2] < 0.45) | (kind == 0) | (kind == 6)
    pv, nv, c, kind = pv[keep], nv[keep], c[keep], kind[keep]
    ph = S["phase"][sel][keep]

    lam = np.clip(nv @ LIGHT, 0, 1)
    inten = 0.32 + 0.85 * lam
    shiny = (kind == 4) | (kind == 5)
    if shiny.any():
        inten[shiny] += 1.3 * np.clip(nv[shiny] @ HALF, 0, 1) ** 28
    col = c * inten[:, None]
    st_m = kind == 5
    if st_m.any():
        col[st_m] = GOLD * (0.7 + 0.55 * lam[st_m, None]) + 25 * math.sin(t * 5)
    lt = kind == 6
    if lt.any():                                   # twinkling fairy lights (emissive)
        tw = 0.35 + 0.65 * (0.5 + 0.5 * np.sin(t * 3.2 + ph[lt])) ** 2
        col[lt] = c[lt] * tw[:, None] + 40 * tw[:, None]

    depth = CAM_DIST + pv[:, 2]
    f = 3.2 / depth * W / 2.4
    sx = W / 2 + pv[:, 0] * f
    sy = H / 2 + 80 - pv[:, 1] * f
    cx = (sx // CELL_W).astype(np.int32)
    cy = (sy // CELL_H).astype(np.int32)
    ok = (cx >= 0) & (cx < COLS - 1) & (cy >= 0) & (cy < ROWS - 1)
    cx, cy, depth, col = cx[ok], cy[ok], depth[ok], col[ok]
    # z-buffer: pack (quantized depth, point index) into one int64 and keep
    # the minimum per cell -> nearest point wins. Each point also covers the
    # cell to its right so surfaces look solid.
    dq = np.clip((depth - 3.0) * 4000, 0, 2**30).astype(np.int64)
    key = (dq << 32) | np.arange(len(dq), dtype=np.int64)
    zbuf = np.full(COLS * ROWS, np.iinfo(np.int64).max, np.int64)
    base = cy * COLS + cx
    np.minimum.at(zbuf, base, key)
    np.minimum.at(zbuf, base + 1, key + (1 << 32))
    cells = np.nonzero(zbuf != np.iinfo(np.int64).max)[0]
    idx = (zbuf[cells] & 0xFFFFFFFF).astype(np.int64)

    colr = np.clip(col[idx], 0, 255)
    bright = colr.max(axis=1) / 255
    chars = (3 + np.clip(bright, 0, 0.999) * (len(CHARS) - 3)).astype(int)
    ci = colr.astype(int)
    q = ((ci[:, 0] >> 3) << 10) | ((ci[:, 1] >> 3) << 5) | (ci[:, 2] >> 3)

    # dim background tint behind every character, drawn as one scaled image
    bg = np.zeros((COLS, ROWS, 3), np.uint8)
    bg[cells % COLS, cells // COLS] = np.maximum(colr * 0.42, 1).astype(np.uint8)
    bg_surf = pygame.transform.scale(pygame.surfarray.make_surface(bg), (COLS * CELL_W, ROWS * CELL_H))
    bg_surf.set_colorkey((0, 0, 0))
    screen.blit(bg_surf, (0, 0))

    xs = ((cells % COLS) * CELL_W).tolist()
    ys = ((cells // COLS) * CELL_H).tolist()
    screen.blits([(glyph(CHARS[ch], qq), (x, y - 2)) for x, y, ch, qq in zip(xs, ys, chars.tolist(), q.tolist())],
                 doreturn=False)


def main():
    t0 = pygame.time.get_ticks() / 1000
    angle, spinning, speed = 0.4, True, SPIN_SPEED
    fullscreen = False
    while True:
        dt = clock.tick(FPS) / 1000
        for e in pygame.event.get():
            if e.type == pygame.QUIT:
                pygame.quit(); sys.exit()
            if e.type == pygame.KEYDOWN and e.key == pygame.K_ESCAPE:
                if fullscreen:
                    pygame.display.toggle_fullscreen(); fullscreen = False
                else:
                    pygame.quit(); sys.exit()
            if e.type == pygame.KEYDOWN and e.key in (pygame.K_F11, pygame.K_f):
                pygame.display.toggle_fullscreen(); fullscreen = not fullscreen
            if e.type == pygame.KEYDOWN and e.key == pygame.K_r:
                t0 = pygame.time.get_ticks() / 1000
            if e.type == pygame.KEYDOWN and e.key == pygame.K_SPACE:
                spinning = not spinning
            if e.type == pygame.KEYDOWN and e.key == pygame.K_UP:
                speed = min(speed + 0.3, 6.0)
            if e.type == pygame.KEYDOWN and e.key == pygame.K_DOWN:
                speed = max(speed - 0.3, -6.0)
        t = pygame.time.get_ticks() / 1000 - t0
        if spinning:
            angle += dt * speed

        screen.fill((0, 0, 0))
        snow[:, 1] += snow[:, 2] * 45 * dt
        snow[:, 0] += np.sin(t * 0.8 + snow[:, 1] * 0.02) * 10 * dt
        wrap = snow[:, 1] > H
        snow[wrap, 1] = 0; snow[wrap, 0] = rng.uniform(0, W, wrap.sum())
        for x, y, s in snow.tolist():
            v = int(140 + 75 * s)
            screen.fill((v, v, min(255, v + 12)), (x, y, 2 if s > 0.8 else 1, 2 if s > 0.8 else 1))

        render(t, angle)
        pygame.display.flip()


if __name__ == "__main__":
    main()
