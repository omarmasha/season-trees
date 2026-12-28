"""
Rainy Tree with Python 🌧️🌳
A shaded 3D tree rendered onto a character grid (terminal-style pixel art),
standing in a storm: rain streaks fall through the scene, puddles ripple,
drops splash, water drips from the leaves and lightning flashes now and then.

Requirements:  pip install numpy pygame
Run:           python rainy_tree.py
A car drives along a wet road behind the tree, headlights cutting through
the rain, its windows flashing when lightning strikes.

Gusty wind slants the rain, sways the tree and makes the leaves flutter.

Keys:          F11 or F = full screen on/off | L = lightning | T = heavy/light rain
               W = stormy wind on/off
               R = replay | ESC = leave full screen / quit
"""
import math
import sys

import numpy as np
import pygame

# ------------------------------------------------------------------ settings
W, H = 1000, 980
CELL_W, CELL_H = 5, 7
FONT_SIZE = 9
FPS = 30
CHARS = " .,:;-=+*%#@"            # dark -> bright
CAM_DIST = 6.5
TILT = 0.30
VIEW_ANGLE = 0.0                  # the tree doesn't spin
LIGHT = np.array([-0.3, 0.9, -0.3]); LIGHT /= np.linalg.norm(LIGHT)   # overcast: from above
HALF = LIGHT + np.array([0, 0, -1.0]); HALF /= np.linalg.norm(HALF)

RAIN_DROPS = 1300                 # drops in the 3D scene
GROUND_Y = -1.05
GROUND_R = 2.1
RAIN_DRIFT = 2.2                  # how much the wind pushes the rain sideways

# build timeline (seconds)
T_GROUND, T_TRUNK, T_LEAVES, T_RAIN = 0.0, 0.3, 2.6, 3.6
T_CAR = 4.5                       # car starts driving
CAR_SPEED = 0.55                  # units per second
CAR_SCALE = 1.5
LANE_Z = 6.3                     # distance of the car lane behind the tree

rng = np.random.default_rng(21)

LEAF_COLS = np.array([(30, 105, 45), (40, 125, 50), (55, 145, 60), (25, 90, 40),
                      (70, 160, 70), (45, 115, 65), (35, 100, 55)], float)
BARK = np.array([(95, 70, 50), (80, 58, 42), (110, 82, 58), (70, 50, 38)], float)


def unit(v):
    return v / np.linalg.norm(v, axis=-1, keepdims=True)


# kinds: 0 appear (growth via timing), 1 pop from anchor, 3 spread radially
class Cloud:
    def __init__(self):
        self.d = {k: [] for k in ("p", "n", "c", "t0", "dur", "kind", "anchor", "shine")}

    def add(self, p, n, c, t0, dur, kind, anchor=None, shine=0.0):
        k = len(p)
        self.d["p"].append(np.asarray(p, float))
        self.d["n"].append(np.asarray(n, float))
        self.d["c"].append(np.broadcast_to(np.asarray(c, float), (k, 3)))
        self.d["t0"].append(np.broadcast_to(np.asarray(t0, float), (k,)))
        self.d["dur"].append(np.full(k, dur))
        self.d["kind"].append(np.full(k, kind))
        self.d["anchor"].append(np.asarray(p, float) if anchor is None
                                else np.broadcast_to(np.asarray(anchor, float), (k, 3)))
        self.d["shine"].append(np.broadcast_to(np.asarray(shine, float), (k,)))

    def done(self):
        out = {}
        for k, v in self.d.items():
            a = np.concatenate(v)
            out[k] = a if k == "kind" else a.astype(np.float32)
        return out


# ------------------------------------------------------------------ tree
def make_branches():
    segs = []

    def grow(start, direction, length, radius, depth, t_start):
        end = start + direction * length
        r1 = radius * 0.68
        segs.append((start, end, radius, r1, depth, t_start))
        if depth >= 4:
            return
        kids = 3 if depth < 2 else rng.integers(2, 4)
        base_ang = rng.uniform(0, 2 * np.pi)
        for k in range(kids):
            az = base_ang + k * 2 * np.pi / kids + rng.uniform(-0.4, 0.4)
            spread = rng.uniform(0.5, 0.85)
            side = np.array([math.cos(az), 0, math.sin(az)])
            nd = unit(direction * math.cos(spread) + side * math.sin(spread) + [0, 0.1, 0])
            grow(end, nd, length * rng.uniform(0.62, 0.78), r1, depth + 1, t_start + 0.45)

    grow(np.array([0, GROUND_Y, 0.0]), np.array([0, 1.0, 0]), 0.9, 0.14, 0, T_TRUNK)
    return segs


def build_wood(cloud, segs):
    tips = []
    for (a, b, r0, r1, depth, ts) in segs:
        axis = b - a
        L = np.linalg.norm(axis)
        d = axis / L
        tmp = np.array([1, 0, 0]) if abs(d[0]) < 0.9 else np.array([0, 0, 1])
        u = unit(np.cross(d, tmp)); v = np.cross(d, u)
        n = int(max(150, 5500 * L * (r0 + r1)))
        s = rng.random(n)
        ang = rng.uniform(0, 2 * np.pi, n)
        rad = r0 + (r1 - r0) * s
        nrm = np.outer(np.cos(ang), u) + np.outer(np.sin(ang), v)
        p = a + np.outer(s, axis) + nrm * rad[:, None]
        groove = np.sin(ang * 9 + s * 3) > 0.55
        col = BARK[rng.integers(0, len(BARK), n)] * rng.uniform(0.85, 1.15, (n, 1))
        col[groove] *= 0.55
        # wet bark: darker, with a shine streak
        col *= 0.8
        cloud.add(p, unit(nrm + rng.normal(0, 0.15, (n, 3))), col, ts + s * 0.45, 0.08, 0, shine=0.6)
        if depth >= 3:
            tips.append((b, depth))
        if depth == 0:
            m = 2500
            ang = rng.uniform(0, 2 * np.pi, m)
            hgt = rng.random(m) ** 2 * 0.18
            flare = r0 * (1 + 0.9 * (1 - hgt / 0.18) ** 2 * (0.6 + 0.4 * np.abs(np.sin(ang * 2.5))))
            p = np.column_stack([flare * np.cos(ang), GROUND_Y + hgt, flare * np.sin(ang)])
            nrm = unit(np.column_stack([np.cos(ang), np.full(m, 0.4), np.sin(ang)]))
            col = BARK[rng.integers(0, len(BARK), m)] * rng.uniform(0.7, 1.0, (m, 1)) * 0.8
            cloud.add(p, nrm, col, ts, 0.3, 0, shine=0.5)
    return tips


CANOPY_C = np.array([0, 0.7, 0])
CANOPY_R = np.array([1.4, 0.95, 1.4])


def build_canopy(cloud, tips):
    under = []
    for (tip, depth) in tips:
        for _ in range(3 if depth == 4 else 2):
            c = tip + rng.normal(0, 0.12, 3)
            e = (c - CANOPY_C) / CANOPY_R
            if np.linalg.norm(e) > 1.0:
                c = CANOPY_C + e / np.linalg.norm(e) * 0.97 * CANOPY_R
            rad = rng.uniform(0.22, 0.34)
            k = 520
            v = unit(rng.normal(0, 1, (k, 3)))
            r = rad * rng.random(k) ** 0.25
            p = c + v * r[:, None] * [1, 0.8, 1]
            hfac = np.clip(p[:, 1] / 1.6, 0, 1)
            pick = rng.integers(0, len(LEAF_COLS), k)
            col = LEAF_COLS[pick] * (0.75 + 0.4 * hfac)[:, None] * rng.uniform(0.85, 1.15, (k, 1))
            out = unit(p - CANOPY_C + [0, 0.3, 0])
            nrm = unit(out * 0.8 + v * 0.5 + rng.normal(0, 0.45, (k, 3)))
            cloud.add(p, nrm, col, T_LEAVES + rng.uniform(0, 1.2), 0.35, 1, c, shine=1.0)
            under.append(p[p[:, 1] < c[1] - rad * 0.4])
    return np.concatenate(under)


PUDDLES = [((0.9, 0.55), (0.55, 0.32)), ((-1.0, -0.4), (0.45, 0.6)), ((0.3, -1.25), (0.5, 0.3)),
           ((-0.6, 1.15), (0.38, 0.28)), ((1.35, -0.6), (0.3, 0.25))]


FIELD_NEAR, FIELD_FAR = -2.2, LANE_Z - 0.62          # grass between the camera and the road
FAR_GRASS = (LANE_Z + 1.85, 13.0)                       # grass beyond the sidewalk


def _field_samples(n, z0, z1):
    """Points spread so every character cell on screen gets covered."""
    z = rng.uniform(z0, z1, n * 3)
    depth = CAM_DIST + 0.31 + 0.955 * z
    keep = rng.random(len(z)) < (depth.min() / depth)
    z = z[keep][:n]
    hw = 0.375 * (CAM_DIST + 0.31 + 0.955 * z) + 0.4
    x = rng.uniform(-1, 1, len(z)) * hw
    return x, z


def build_ground(cloud):
    x1, z1 = _field_samples(72000, FIELD_NEAR, FIELD_FAR)
    x2, z2 = _field_samples(14000, *FAR_GRASS)
    x, z = np.concatenate([x1, x2]), np.concatenate([z1, z2])
    n = len(x)
    y = GROUND_Y + rng.normal(0, 0.004, n)
    p = np.column_stack([x, y, z])
    nrm = unit(np.column_stack([rng.normal(0, 0.3, n), np.ones(n), rng.normal(0, 0.3, n)]))
    grass = np.array([(35, 80, 35), (45, 95, 40), (30, 70, 32), (55, 100, 45)], float)
    col = grass[rng.integers(0, 4, n)] * rng.uniform(0.7, 1.05, (n, 1))
    # longer, lighter grass tufts here and there
    tuft = rng.random(n) < 0.12
    col[tuft] = col[tuft] * 1.3 + 10
    nrm[tuft] = unit(nrm[tuft] + [0, 0, -0.6])
    near = z < FIELD_FAR
    mud = near & (np.sin(x * 3.1) * np.cos(z * 2.7) > 0.6) & (rng.random(n) < 0.7) & (np.abs(x) < 2.2)
    col[mud] = np.array([80, 60, 40]) * rng.uniform(0.7, 1.0, (mud.sum(), 1))
    puddle = np.zeros(n, bool)
    for (px, pz), (rx, rz) in PUDDLES:
        puddle |= ((x - px) / rx) ** 2 + ((z - pz) / rz) ** 2 < 1
    col[puddle] = (55, 70, 95)
    nrm[puddle] = (0, 1, 0)
    p[puddle, 1] = GROUND_Y - 0.005
    far = z >= FAR_GRASS[0]
    col[far] = np.array([70, 72, 78]) * rng.uniform(0.6, 0.9, (far.sum(), 1))   # pavement in front of the buildings
    shine = np.where(puddle, 0.9, 0.3)
    r = np.sqrt(x ** 2 + z ** 2)
    cloud.add(p, nrm, col, T_GROUND + np.clip(r / 4.5, 0, 1) * 0.8, 0.4, 3, p, shine=shine)
    return puddle


# ------------------------------------------------------------------ town in the background
BUILDINGS_Z = LANE_Z + 2.4


def build_town(cloud):
    """Row of buildings behind the road. kind 7 = facade (rises up), kind 8 = lit window."""
    x = -7.2
    i = 0
    while x < 7.2:
        w = rng.uniform(0.8, 1.6)
        h = rng.uniform(1.6, 4.6) if abs(x + w / 2) > 1.0 else rng.uniform(2.6, 4.8)
        d = rng.uniform(0.8, 1.4)
        z0 = BUILDINGS_Z + rng.uniform(0, 0.8)
        x0, x1 = x, x + w
        y0, y1 = GROUND_Y, GROUND_Y + h
        tone = rng.uniform(0.75, 1.1)
        facade = np.array(rng.choice([(165, 155, 150), (145, 152, 168), (175, 160, 140), (135, 140, 150)])) * tone
        t0 = T_GROUND + 0.4 + i * 0.08
        # front face with a window grid
        k = int(w * h * 900)
        fx = rng.uniform(x0, x1, k); fy = rng.uniform(y0, y1, k)
        p = np.column_stack([fx, fy, np.full(k, z0)])
        nrm = np.tile([0, 0, -1.0], (k, 1))
        col = np.tile(facade, (k, 1)) * rng.uniform(0.85, 1.1, (k, 1))
        cw, ch = 0.2, 0.26
        gx = ((fx - x0) % cw) / cw; gy = ((fy - y0) % ch) / ch
        win = (gx > 0.25) & (gx < 0.8) & (gy > 0.3) & (gy < 0.8) & (fy > y0 + 0.25) & (fy < y1 - 0.12) \
              & (fx > x0 + 0.08) & (fx < x1 - 0.08)
        # each window cell decides once if it's lit
        cell_id = (np.floor((fx - x0) / cw) * 97 + np.floor((fy - y0) / ch) * 31 + i * 7).astype(int)
        lit_cells = {c for c in np.unique(cell_id) if rng.random() < 0.38}
        lit = win & np.isin(cell_id, list(lit_cells))
        warm = (np.sin(cell_id * 1.7) > -0.6)
        col[win] = (35, 42, 55)
        lit_col = np.where(warm[:, None], (255, 205, 120), (170, 200, 255))
        cloud.add(p[~lit], nrm[~lit], col[~lit], t0, 0.6, 7, shine=np.where(win[~lit], 1.2, 0.1))
        cloud.add(p[lit], nrm[lit], lit_col[lit] * rng.uniform(0.8, 1.0, (lit.sum(), 1)), t0 + 0.6, 0.3, 8)
        # side face and roof (darker)
        k = int(d * h * 500)
        side_x = x0 if x0 > 0 else x1
        p = np.column_stack([np.full(k, side_x), rng.uniform(y0, y1, k), rng.uniform(z0, z0 + d, k)])
        nrm = np.tile([1.0 if x0 <= 0 else -1.0, 0, 0], (k, 1))
        cloud.add(p, nrm, facade * 0.7, t0, 0.6, 7, shine=0.1)
        k = int(w * d * 700)
        p = np.column_stack([rng.uniform(x0, x1, k), np.full(k, y1), rng.uniform(z0, z0 + d, k)])
        cloud.add(p, np.tile([0, 1.0, 0], (k, 1)), facade * 0.55, t0, 0.6, 7, shine=0.1)
        # rooftop antenna / water tank on some
        if rng.random() < 0.4:
            k = 300
            ax = rng.uniform(x0 + 0.2, x1 - 0.2)
            p = np.column_stack([np.full(k, ax) + rng.normal(0, 0.01, k), y1 + rng.uniform(0, 0.5, k), np.full(k, z0 + 0.2)])
            cloud.add(p, np.tile([0, 0, -1.0], (k, 1)), (60, 60, 65), t0, 0.6, 7)
            # blinking red light on top
            cloud.add(np.array([[ax, y1 + 0.52, z0 + 0.2]] * 30) + rng.normal(0, 0.012, (30, 3)),
                      np.tile([0, 0, -1.0], (30, 1)), (255, 40, 40), t0 + 0.8, 0.2, 9)
        x = x1 + rng.uniform(0.0, 0.25)
        i += 1


SEGS = make_branches()
cloud = Cloud()
PUDDLE_MASK_GROUND = build_ground(cloud)
build_town(cloud)
TIPS = build_wood(cloud, SEGS)
UNDER = build_canopy(cloud, TIPS)          # underside of the canopy, for drips
S = cloud.done()
N = len(S["p"])
KIND = S["kind"]
IS_PUDDLE = np.zeros(N, bool); IS_PUDDLE[:len(PUDDLE_MASK_GROUND)] = PUDDLE_MASK_GROUND
PUDDLE_IDX = np.nonzero(IS_PUDDLE)[0]
T_END = float((S["t0"] + S["dur"]).max()) + 0.05


def in_puddle(x, z):
    for (px, pz), (rx, rz) in PUDDLES:
        if ((x - px) / rx) ** 2 + ((z - pz) / rz) ** 2 < 1:
            return True
    return False


# ------------------------------------------------------------------ road + car
# These don't spin with the tree: they stay behind it, facing the camera.
def quad(c0, c1, c2, c3, density, center):
    c0, c1, c2, c3 = map(np.asarray, (c0, c1, c2, c3))
    area = np.linalg.norm(np.cross(c1 - c0, c3 - c0))
    k = max(40, int(area * density))
    u, v = rng.random(k)[:, None], rng.random(k)[:, None]
    p = (1 - u) * (1 - v) * c0 + u * (1 - v) * c1 + u * v * c2 + (1 - u) * v * c3
    n = unit(np.cross(c1 - c0, c3 - c0))
    if np.dot(n, p.mean(axis=0) - center) < 0:
        n = -n
    return p, np.tile(n, (k, 1)), u[:, 0], v[:, 0]


def build_road():
    n = 34000
    x = rng.uniform(-6.5, 6.5, n)
    z = rng.uniform(LANE_Z - 0.62, LANE_Z + 1.45, n)
    p = np.column_stack([x, np.full(n, GROUND_Y - 0.04), z])
    nrm = unit(np.column_stack([rng.normal(0, 0.08, n), np.ones(n), rng.normal(0, 0.08, n)]))
    col = np.array([42, 44, 50]) * rng.uniform(0.75, 1.15, (n, 1))
    mid = LANE_Z + 0.55
    dash = (np.abs(z - mid) < 0.02) & ((x % 0.55) < 0.3)
    edge = (np.abs(z - (LANE_Z - 0.55)) < 0.02) | (np.abs(z - (LANE_Z + 1.38)) < 0.02)
    col[dash] = (200, 190, 120); col[edge] = (190, 190, 195)
    # sidewalk on the far side
    m = 6000
    sx = rng.uniform(-6.5, 6.5, m); sz = rng.uniform(LANE_Z + 1.47, LANE_Z + 1.85, m)
    sp = np.column_stack([sx, np.full(m, GROUND_Y + 0.02), sz])
    sn = np.tile([0, 1.0, 0], (m, 1))
    tiles = ((sx % 0.3) < 0.012) | ((sz % 0.3) < 0.012)
    sc = np.array([95, 95, 102]) * rng.uniform(0.85, 1.1, (m, 1)); sc[tiles] *= 0.6
    p = np.concatenate([p, sp]); nrm = np.concatenate([nrm, sn]); col = np.concatenate([col, sc])
    shine = np.concatenate([np.full(n, 1.4), np.full(m, 0.4)])
    return p, nrm, col, shine


def build_car():
    P, Nn, C, SH, GL, EM = [], [], [], [], [], []
    ctr = np.array([0, 0.25, 0])
    D = 26000 / CAR_SCALE ** 2 * 0.7          # car is far away: fewer points needed
    body = np.array([175, 28, 32], float)

    def put(p, n, c, shine=1.2, glass=False, emit=False):
        k = len(p)
        P.append(p); Nn.append(n); C.append(np.broadcast_to(np.asarray(c, float), (k, 3)))
        SH.append(np.full(k, shine)); GL.append(np.full(k, glass)); EM.append(np.full(k, emit))

    x0, x1, y0, y1, zw = -0.58, 0.58, 0.09, 0.3, 0.26
    for corners in [((x0, y1, -zw), (x1, y1, -zw), (x1, y1, zw), (x0, y1, zw)),       # hood/trunk top
                    ((x1, y0, -zw), (x1, y1, -zw), (x1, y1, zw), (x1, y0, zw)),       # front
                    ((x0, y0, -zw), (x0, y1, -zw), (x0, y1, zw), (x0, y0, zw)),       # back
                    ((x0, y0, zw), (x1, y0, zw), (x1, y1, zw), (x0, y1, zw)),         # side
                    ((x0, y0, -zw), (x1, y0, -zw), (x1, y1, -zw), (x0, y1, -zw))]:    # side
        p, n, u, v = quad(*corners, D, ctr)
        c = np.tile(body, (len(p), 1)) * rng.uniform(0.92, 1.05, (len(p), 1))
        trim = np.abs(p[:, 1] - 0.17) < 0.012                       # chrome trim line
        c[trim] = (170, 170, 180)
        put(p, n, c)
    # cabin (frustum) with glass
    bx0, bx1, tx0, tx1, cy0, cy1, bz, tz = -0.4, 0.22, -0.28, 0.06, y1, 0.5, 0.235, 0.2
    faces = [(((bx1, cy0, -bz), (bx1, cy0, bz), (tx1, cy1, tz), (tx1, cy1, -tz)), "front"),
             (((bx0, cy0, -bz), (bx0, cy0, bz), (tx0, cy1, tz), (tx0, cy1, -tz)), "back"),
             (((bx0, cy0, bz), (bx1, cy0, bz), (tx1, cy1, tz), (tx0, cy1, tz)), "side"),
             (((bx0, cy0, -bz), (bx1, cy0, -bz), (tx1, cy1, -tz), (tx0, cy1, -tz)), "side"),
             (((tx0, cy1, -tz), (tx1, cy1, -tz), (tx1, cy1, tz), (tx0, cy1, tz)), "roof")]
    for corners, kind in faces:
        p, n, u, v = quad(*corners, D, ctr)
        if kind == "roof":
            put(p, n, body * 0.95)
            continue
        frame = (u < 0.06) | (u > 0.94) | (v < 0.08) | (v > 0.92)
        if kind == "side":
            frame |= np.abs(u - 0.55) < 0.04                          # door pillar
        put(p[frame], n[frame], body * 0.9)
        put(p[~frame], n[~frame], (22, 30, 44), shine=3.0, glass=True)
    # headlights / taillights
    for zc in (-0.17, 0.17):
        p, n, _, _ = quad((x1 + 0.002, 0.18, zc - 0.075), (x1 + 0.002, 0.27, zc - 0.075),
                          (x1 + 0.002, 0.27, zc + 0.075), (x1 + 0.002, 0.18, zc + 0.075), D * 3, ctr)
        put(p, n, (255, 242, 200), emit=True)
        p, n, _, _ = quad((x0 - 0.002, 0.21, zc - 0.07), (x0 - 0.002, 0.26, zc - 0.07),
                          (x0 - 0.002, 0.26, zc + 0.07), (x0 - 0.002, 0.21, zc + 0.07), D * 2, ctr)
        put(p, n, (235, 30, 30), emit=True)
    # wheels
    for wx in (-0.36, 0.36):
        for wz in (-0.27, 0.27):
            k = 600
            a = rng.uniform(0, 2 * np.pi, k); w = rng.uniform(-0.04, 0.04, k)
            r = 0.1
            p = np.column_stack([wx + r * np.cos(a), 0.1 + r * np.sin(a), wz + w])
            n = np.column_stack([np.cos(a), np.sin(a), np.zeros(k)])
            put(p, n, (28, 28, 30), shine=0.3)
            k = 200
            rr = 0.065 * np.sqrt(rng.random(k)); a = rng.uniform(0, 2 * np.pi, k)
            side = np.sign(wz)
            p = np.column_stack([wx + rr * np.cos(a), 0.1 + rr * np.sin(a), np.full(k, wz + side * 0.041)])
            put(p, np.tile([0, 0, side], (k, 1)), (150, 150, 158), shine=1.0)
    cat = lambda L: np.concatenate(L)
    return cat(P) * CAR_SCALE, cat(Nn), cat(C), cat(SH), cat(GL), cat(EM)


ROAD_P, ROAD_N, ROAD_C, ROAD_SH = build_road()
CAR_P, CAR_N, CAR_C, CAR_SH, CAR_GLASS, CAR_EMIT = build_car()

# ------------------------------------------------------------------ weather
class Rain:
    STREAK = 4                      # points per streak

    def __init__(self, n):
        self.n = n
        self.pos = np.column_stack([rng.uniform(-6, 6, n), rng.uniform(GROUND_Y, 2.8, n), rng.uniform(-2.2, LANE_Z + 2.0, n)])
        self.speed = rng.uniform(4.0, 5.5, n)
        self.ripples = []           # (x, z, t_start)
        self.splash = np.zeros((0, 6))   # x, y, z, vx, vy, vz
        self.splash_life = np.zeros(0)
        self.drips = np.zeros((0, 3)); self.drip_v = np.zeros(0)

    def update(self, dt, t, amount, wind):
        k = int(self.n * amount)
        pos = self.pos[:k]
        pos[:, 1] -= self.speed[:k] * dt
        pos[:, 0] += wind * RAIN_DRIFT * dt
        hit = pos[:, 1] < GROUND_Y
        for i in np.nonzero(hit)[0]:
            x, z = pos[i, 0], pos[i, 2]
            if FIELD_NEAR < z < FIELD_FAR and abs(x) < 4.5:
                if in_puddle(x, z):
                    if len(self.ripples) < 45 and rng.random() < 0.6:
                        self.ripples.append((x, z, t))
                elif rng.random() < 0.35:
                    m = 3
                    v = np.column_stack([rng.normal(0, 0.5, m), rng.uniform(0.8, 1.4, m), rng.normal(0, 0.5, m)])
                    self.splash = np.concatenate([self.splash, np.column_stack([np.tile([x, GROUND_Y, z], (m, 1)), v])])
                    self.splash_life = np.concatenate([self.splash_life, np.full(m, 0.25)])
            pos[i] = (rng.uniform(-6, 6) - wind * RAIN_DRIFT * 0.6, rng.uniform(2.4, 3.0), rng.uniform(-2.2, LANE_Z + 2.0))
        self.ripples = [rp for rp in self.ripples if t - rp[2] < 1.0]
        # splashes (tiny ballistic droplets)
        if len(self.splash):
            self.splash[:, 4] -= 9.0 * dt
            self.splash[:, :3] += self.splash[:, 3:] * dt
            self.splash_life -= dt
            keep = self.splash_life > 0
            self.splash, self.splash_life = self.splash[keep], self.splash_life[keep]
        # drips falling from the canopy
        if rng.random() < 0.6 * amount and len(self.drips) < 60:
            src = UNDER[rng.integers(len(UNDER))]
            self.drips = np.concatenate([self.drips, src[None]])
            self.drip_v = np.concatenate([self.drip_v, [0.0]])
        if len(self.drips):
            self.drip_v += 6.0 * dt
            self.drips[:, 1] -= self.drip_v * dt
            landed = self.drips[:, 1] < GROUND_Y
            for x, _, z in self.drips[landed]:
                if in_puddle(x, z):
                    self.ripples.append((x, z, t))
            self.drips, self.drip_v = self.drips[~landed], self.drip_v[~landed]

    def points(self, amount, wind):
        k = int(self.n * amount)
        pos = self.pos[:k]
        # each drop is a short slanted streak
        tail = np.linspace(0, 0.12, self.STREAK)
        dirv = unit(np.array([wind * RAIN_DRIFT, -4.75, 0]))
        p = (pos[:, None, :] - tail[None, :, None] * dirv).reshape(-1, 3)
        c = np.tile(np.linspace(0.8, 0.35, self.STREAK)[:, None] * [120, 135, 160], (k, 1))
        parts_p, parts_c = [p], [c]
        if len(self.splash):
            parts_p.append(self.splash[:, :3]); parts_c.append(np.tile([190, 205, 230], (len(self.splash), 1)))
        if len(self.drips):
            parts_p.append(self.drips); parts_c.append(np.tile([170, 210, 255], (len(self.drips), 1)))
        p = np.concatenate(parts_p); c = np.concatenate(parts_c)
        return p, c


rain = Rain(RAIN_DROPS)

# ------------------------------------------------------------------ pygame
pygame.init()
screen = pygame.display.set_mode((W, H), pygame.SCALED | pygame.RESIZABLE)
pygame.display.set_caption("Rainy Tree")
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


_gcache = {}
CHARSX = CHARS + "|\\"


def _make_glyph(k):
    g = _gcache[k] = glyph(CHARSX[k >> 16], k & 0xFFFF)
    return g


def make_sky(flash):
    sky = pygame.Surface((W, H))
    for y in range(H):
        k = y / H
        base = (18 + 22 * k, 22 + 24 * k, 32 + 22 * k)
        sky.fill(tuple(min(255, int(v + flash * (120 - 60 * k))) for v in base), (0, y, W, 1))
    return sky

SKY_DARK = make_sky(0.0)
SKY_FLASH = make_sky(1.0)

# storm clouds: soft overlapping blobs that drift slowly
CLOUDS = pygame.Surface((W * 2, 330), pygame.SRCALPHA)
for _ in range(260):
    cx, cy = rng.uniform(0, W * 2), rng.uniform(0, 220) ** 1.0
    rr = rng.uniform(40, 110)
    shade = int(rng.uniform(28, 55))
    pygame.draw.circle(CLOUDS, (shade, shade + 4, shade + 12, 60), (int(cx), int(cy)), int(rr))

# background rain (screen space, far away, behind the tree)
far = np.column_stack([rng.uniform(0, W, 260), rng.uniform(0, H, 260), rng.uniform(0.5, 1.0, 260)])


def ease_out(t):
    t = np.clip(t, 0, 1)
    return 1 - (1 - t) ** 3


def ease_back(t):
    t = np.clip(t, 0, 1)
    return 1 + 2.7 * (t - 1) ** 3 + 1.7 * (t - 1) ** 2


def scene_points(t):
    if t > T_END:
        return S["p"], S["n"], S["c"], S["shine"], IS_PUDDLE, slice(None)
    prog = (t - S["t0"]) / S["dur"]
    vis = prog > 0
    if not vis.any():
        return None
    sel = np.nonzero(vis)[0]
    p = S["p"][sel].copy()
    pr, kind, anc = prog[sel], KIND[sel], S["anchor"][sel]
    m = kind == 1
    if m.any():
        p[m] = anc[m] + (p[m] - anc[m]) * ease_back(pr[m])[:, None]
    m = kind == 3
    if m.any():
        k = ease_out(pr[m])[:, None]
        p[m] = anc[m] * np.array([1, 0, 1]) * k + anc[m] * [0, 1, 0]
    m = kind == 7
    if m.any():
        p[m, 1] = GROUND_Y + (p[m, 1] - GROUND_Y) * ease_out(pr[m])
    return p, S["n"][sel], S["c"][sel], S["shine"][sel], IS_PUDDLE[sel], sel


ALL_IDX = np.arange(N)
IS_LEAF = KIND == 1
PHASE = (S['anchor'][:, 0] * 3.1 + S['anchor'][:, 2] * 1.7 + S['anchor'][:, 1] * 2.3).astype(np.float32)
_cache = {}


def draw(t, angle, flash, amount, wind):
    sp = scene_points(t)
    if sp is None:
        return
    p, n, c, shine, puddle, sel = sp

    ca, sa = math.cos(angle), math.sin(angle)
    ct, st = math.cos(TILT), math.sin(TILT)

    def xform(v):
        x = v[:, 0] * ca - v[:, 2] * sa
        z = v[:, 0] * sa + v[:, 2] * ca
        y = v[:, 1]
        return np.column_stack([x, y * ct + z * st, -y * st + z * ct])

    built = t > T_END
    if built and "pv" in _cache:
        pv, lam, specb = _cache["pv"], _cache["lam"], _cache["specb"]
    else:
        pv, nv = xform(p), xform(n)
        lam = np.clip(nv @ LIGHT, 0, 1)
        specb = np.clip(nv @ HALF, 0, 1) ** 20 * shine
        if built:
            _cache.update(pv=pv, lam=lam, specb=specb)
    sway = 0.1 * wind + 0.03 * math.sin(t * 1.7)
    kind_all = KIND[sel]
    phase_all = PHASE[sel]

    def static_col(ids):
        """Colour only the scene points that actually ended up visible."""
        cc = c[ids]
        col = cc * (0.30 + 0.9 * flash + 0.7 * lam[ids])[:, None] + (120 * (0.5 + 1.5 * flash)) * specb[ids][:, None]
        k = kind_all[ids]
        glow = (k == 8) | (k == 9)
        if glow.any():
            col[glow] = cc[glow] * (1.0 + 0.25 * flash)
            if (t % 1.4) > 0.7:
                col[k == 9] *= 0.15                      # blinking rooftop lights
        leaf = k == 1
        if leaf.any():
            col[leaf] *= (1 + (0.08 + 0.2 * wind) * np.sin(t * 7 + phase_all[ids][leaf] * 3.3))[:, None]
        # puddle ripples: expanding rings brighten the water
        pm = puddle[ids]
        if pm.any() and rain.ripples:
            pi = ids[pm]
            px, pz = p[pi, 0], p[pi, 2]
            ring = np.zeros(len(pi))
            for (rx, rz, rt) in rain.ripples:
                age = t - rt
                d = np.sqrt((px - rx) ** 2 + (pz - rz) ** 2)
                near = np.abs(d - age * 0.35) < 0.016
                ring[near] += (1.0 - age) * 0.9
            col[pm] += np.clip(ring, 0, 1.0)[:, None] * [70, 85, 110]
        return col

    def tilt(v):
        y, z = v[:, 1], v[:, 2]
        return np.column_stack([v[:, 0], y * ct + z * st, -y * st + z * ct])

    def rot(v):
        return np.column_stack([v[:, 0] * ca - v[:, 2] * sa, v[:, 1], v[:, 0] * sa + v[:, 2] * ca])

    # ---- road + car (fixed behind the tree)
    car_on = t > T_CAR
    car_x = -7.0 + ((t - T_CAR) * CAR_SPEED) % 14.0 if car_on else 0.0
    beam_o = np.array([car_x + 0.6 * CAR_SCALE, GROUND_Y - 0.04 + 0.23 * CAR_SCALE, LANE_Z])     # between the headlights

    def beam(pts):
        """0..1 strength of the headlight cone at the given (unspun) points."""
        d = pts - beam_o
        along = d[:, 0]
        lat = np.sqrt(d[:, 2] ** 2 + (d[:, 1] + along * 0.08) ** 2)
        width = 0.25 + 0.3 * np.clip(along, 0, None)
        s = np.clip(1 - lat / width, 0, 1) * np.clip(1 - along / 3.2, 0, 1) * (along > 0)
        return s

    road_l = 0.25 + 0.6 * flash + 0.5 * np.clip(ROAD_N @ LIGHT, 0, 1)
    road_c = ROAD_C * road_l[:, None]
    if "road" not in _cache:
        _cache["road"] = tilt(ROAD_P); _cache["road_spec"] = np.clip(tilt(ROAD_N) @ HALF, 0, 1) ** 20 * ROAD_SH
    road_c += (160 * (0.4 + 1.6 * flash)) * _cache["road_spec"][:, None]
    if car_on:
        road_c += beam(ROAD_P)[:, None] * [300, 260, 180]
        # red taillight reflection on the wet road behind the car
        d = ROAD_P - [car_x - 0.6 * CAR_SCALE, 0, LANE_Z]
        tail = np.clip(1 - np.sqrt((d[:, 0] / 0.8) ** 2 + (d[:, 2] / 0.4) ** 2), 0, 1) * (d[:, 0] < 0)
        road_c += tail[:, None] * [120, 10, 10]
        # white headlight reflection streak toward the camera
        d = ROAD_P - [car_x + 0.6 * CAR_SCALE, 0, LANE_Z]
        streak = np.clip(1 - np.abs(d[:, 0]) / 0.14, 0, 1) * np.clip(1 - np.abs(d[:, 2] + 0.45) / 0.45, 0, 1)
        road_c += streak[:, None] * [150, 140, 110]
    if "road" not in _cache:
        _cache["road"] = tilt(ROAD_P); _cache["road_spec"] = np.clip(tilt(ROAD_N) @ HALF, 0, 1) ** 20 * ROAD_SH
    parts_p, parts_c = [_cache["road"]], [road_c]

    if car_on:
        cp = CAR_P + [car_x, GROUND_Y - 0.04, LANE_Z]
        cn = tilt(CAR_N)
        lam_c = np.clip(CAR_N @ LIGHT, 0, 1)
        cc = CAR_C * (0.28 + 0.9 * flash + 0.6 * lam_c)[:, None]
        cc += 140 * (np.clip(cn @ HALF, 0, 1) ** 24 * CAR_SH * (0.5 + 2.0 * flash))[:, None]
        g = CAR_GLASS
        # glass reflects the sky: faint streaks normally, bright white during lightning
        streaks = 0.5 + 0.5 * np.sin((cp[g, 0] * 1.0 + cp[g, 1] * 1.6) * 22)
        sky_ref = 30 + 25 * np.clip(cn[g, 1], 0, 1)                    # dim sky reflection
        cc[g] += (sky_ref + 35 * streaks + 230 * flash * (0.55 + 0.45 * streaks))[:, None] * [0.85, 0.95, 1.15]
        cc[CAR_EMIT] = CAR_C[CAR_EMIT] * (1.0 + 0.3 * flash)
        parts_p.append(tilt(cp)); parts_c.append(cc)

    # rain, splashes and drips (drawn as '|' streaks)
    rp, rc = rain.points(amount, wind) if t > T_RAIN else (np.zeros((0, 3)), np.zeros((0, 3)))
    rpr = rot(rp)
    rpv = tilt(rpr)
    rc = rc * (0.8 + 0.6 * flash)
    if car_on and len(rp):
        rc = rc + np.sqrt(beam(rpr))[:, None] * [255, 225, 160] * 1.3        # rain glows in the beams
    dyn_c = np.concatenate(parts_c + [rc])
    dyn_p = np.concatenate(parts_p + [rpv])
    n_static = len(pv)
    is_rain = np.concatenate([np.zeros(n_static + sum(len(q) for q in parts_p), bool),
                              np.ones(len(rpv), bool)])
    EMPTY = np.iinfo(np.int64).max

    def project(points, ids):
        depth = CAM_DIST + points[:, 2]
        f = 3.2 / depth * W / 2.4
        cx = ((W / 2 + points[:, 0] * f) // CELL_W).astype(np.int32)
        cy = ((H / 2 + 75 - points[:, 1] * f) // CELL_H).astype(np.int32)
        ok = (cx >= 0) & (cx < COLS - 1) & (cy >= 0) & (cy < ROWS - 1)
        dq = np.clip((depth[ok] - 3.0) * 4000, 0, 2**30).astype(np.int64)
        key = (dq << 32) | np.asarray(ids, np.int64)[ok]
        return cy[ok] * COLS + cx[ok], key

    # grass never moves once built: its depth buffer is computed once
    kind_sel = KIND[sel]
    if built and "zbuf" in _cache:
        zbuf = _cache["zbuf"].copy()
        tree_ids = _cache["tree_ids"]
    else:
        zbuf = np.full(COLS * ROWS, EMPTY, np.int64)
        still = np.isin(kind_sel, (3, 7, 8, 9))
        g_ids = np.nonzero(still)[0]
        tree_ids = np.nonzero(~still)[0]
        base, key = project(pv[g_ids], g_ids)
        np.minimum.at(zbuf, base, key)
        np.minimum.at(zbuf, base + 1, key + (1 << 32))
        if built:
            _cache["zbuf"] = zbuf.copy(); _cache["tree_ids"] = tree_ids
    # the tree bends with the wind: more at the top, each branch clump with its own wobble
    if built and "tree_pv" in _cache:
        tp, hgt, ph = _cache["tree_pv"].copy(), _cache["tree_h"], _cache["tree_ph"]
    else:
        tp = pv[tree_ids].copy()
        hgt = np.clip((p[tree_ids, 1] - GROUND_Y) / 2.5, 0, 1) ** 2
        ph = PHASE[sel][tree_ids]
        if built:
            _cache.update(tree_pv=tp.copy(), tree_h=hgt, tree_ph=ph)
    bend = sway * hgt * (1 + 0.25 * np.sin(t * 2.6 + ph))
    tp[:, 0] += bend
    tp[:, 1] -= np.abs(bend) * 0.12 * hgt
    base, key = project(tp, tree_ids)
    np.minimum.at(zbuf, base, key)
    np.minimum.at(zbuf, base + 1, key + (1 << 32))
    # moving things: road lighting, car, rain
    base, key = project(dyn_p, np.arange(len(dyn_p)) + n_static)
    solid = ~is_rain[(key & 0xFFFFFFFF)]                 # rain streaks stay 1 cell wide
    np.minimum.at(zbuf, base, key)
    np.minimum.at(zbuf, base[solid] + 1, key[solid] + (1 << 32))
    cells = np.nonzero(zbuf != EMPTY)[0]
    idx = (zbuf[cells] & 0xFFFFFFFF).astype(np.int64)

    colr = np.empty((len(idx), 3))
    sm = idx < n_static
    colr[sm] = static_col(idx[sm])
    colr[~sm] = dyn_c[idx[~sm] - n_static]
    np.clip(colr, 0, 255, out=colr)
    bright = colr.max(axis=1) / 255
    chars = (3 + np.clip(bright, 0, 0.999) * (len(CHARS) - 3)).astype(int)
    rain_cell = is_rain[idx]
    ci = colr.astype(int)
    q = ((ci[:, 0] >> 3) << 10) | ((ci[:, 1] >> 3) << 5) | (ci[:, 2] >> 3)

    bg = np.zeros((COLS, ROWS, 3), np.uint8)
    solid_cells = ~rain_cell
    sc = cells[solid_cells]
    bg[sc % COLS, sc // COLS] = np.maximum(colr[solid_cells] * 0.42, 1).astype(np.uint8)
    bg_surf = pygame.transform.scale(pygame.surfarray.make_surface(bg), (COLS * CELL_W, ROWS * CELL_H))
    bg_surf.set_colorkey((0, 0, 0))
    screen.blit(bg_surf, (0, 0))

    xs = ((cells % COLS) * CELL_W).tolist()
    ys = ((cells // COLS) * CELL_H).tolist()
    slanted = wind * RAIN_DRIFT / 4.75 > 0.22
    chars[rain_cell] = len(CHARS) + (1 if slanted else 0)     # '|' or '\\' for rain streaks
    keys = (chars.astype(np.int64) << 16 | q).tolist()
    get = _gcache.get
    surfs = [get(k) or _make_glyph(k) for k in keys]
    screen.blits(list(zip(surfs, zip(xs, [y - 2 for y in ys]))), doreturn=False)


def lightning_bolt(seed):
    """Jagged bolt path in screen space."""
    r = np.random.default_rng(seed)
    x, y = r.uniform(W * 0.1, W * 0.9), 0
    pts = [(x, y)]
    while y < r.uniform(H * 0.35, H * 0.55):
        x += r.uniform(-35, 35); y += r.uniform(15, 40)
        pts.append((x, y))
    return pts


def main():
    t0 = pygame.time.get_ticks() / 1000
    angle = VIEW_ANGLE
    fullscreen, heavy, strong = False, True, False
    next_flash = 7.0
    flash_start, bolt = -10.0, None
    while True:
        dt = min(clock.tick(FPS) / 1000, 0.1)
        for e in pygame.event.get():
            if e.type == pygame.QUIT:
                pygame.quit(); sys.exit()
            if e.type == pygame.KEYDOWN:
                if e.key == pygame.K_ESCAPE:
                    if fullscreen:
                        pygame.display.toggle_fullscreen(); fullscreen = False
                    else:
                        pygame.quit(); sys.exit()
                elif e.key in (pygame.K_F11, pygame.K_f):
                    pygame.display.toggle_fullscreen(); fullscreen = not fullscreen
                elif e.key == pygame.K_r:
                    t0 = pygame.time.get_ticks() / 1000
                    _cache.clear()
                elif e.key == pygame.K_t:
                    heavy = not heavy
                elif e.key == pygame.K_w:
                    strong = not strong
                elif e.key == pygame.K_l:
                    next_flash = 0
        t = pygame.time.get_ticks() / 1000 - t0
        # rain fades in after the tree is built
        amount = (1.0 if heavy else 0.35) * float(np.clip((t - T_RAIN) / 2.0, 0, 1))
        gust = max(0.0, math.sin(t * 0.55)) ** 4 + 0.6 * max(0.0, math.sin(t * 1.3 + 1)) ** 6
        wind = (0.35 + 0.15 * math.sin(t * 0.4) + 0.45 * gust) * (2.0 if strong else 1.0)
        if t > T_RAIN:
            rain.update(dt, t, max(amount, 0.01), wind)

        # lightning: double flicker
        if t > T_RAIN + 2 and t >= next_flash:
            flash_start = t
            bolt = lightning_bolt(int(t * 1000))
            next_flash = t + rng.uniform(6, 13)
        age = t - flash_start
        flash = 0.0
        if age < 0.6:
            flash = max(0.0, 1 - age / 0.12) + 0.7 * max(0.0, 1 - abs(age - 0.28) / 0.1)
            flash = min(flash, 1.0)

        screen.blit(SKY_FLASH if flash > 0.5 else SKY_DARK, (0, 0))
        off = (t * 12) % W
        screen.blit(CLOUDS, (-off, -40)); screen.blit(CLOUDS, (W * 2 - off, -40))
        if bolt and age < 0.45 and flash > 0.2:
            pygame.draw.lines(screen, (220, 225, 255), False, bolt, 3)
            pygame.draw.lines(screen, (255, 255, 255), False, bolt, 1)

        # far rain behind everything
        if amount > 0:
            k = int(len(far) * amount)
            far[:k, 1] += far[:k, 2] * 900 * dt
            far[:k, 0] += far[:k, 2] * 900 * dt * wind * RAIN_DRIFT / 4.75
            wrap = far[:, 1] > H
            far[wrap, 1] = rng.uniform(-60, 0, wrap.sum()); far[wrap, 0] = rng.uniform(-100, W, wrap.sum())
            c = (52, 60, 76) if flash < 0.5 else (140, 150, 180)
            for x, y, s in far[:k].tolist():
                pygame.draw.line(screen, c, (x, y), (x - 14 * s * wind * RAIN_DRIFT / 4.75, y - 14 * s), 1)

        draw(t, angle, flash, max(amount, 0.0), wind)
        pygame.display.flip()


if __name__ == "__main__":
    main()
