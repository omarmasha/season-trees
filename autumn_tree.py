"""
Autumn Maple Tree with Python 🍁
A shaded 3D maple tree rendered onto a character grid (terminal-style pixel
art). The trunk and branches grow, the canopy of red/orange/gold leaves
fills in, then leaves start tumbling down and pile up on the ground while
the tree slowly turns.

Requirements:  pip install numpy pygame
Run:           python autumn_tree.py
Keys:          F11 or F = full screen on/off | R = replay | SPACE = pause spin
               UP/DOWN = spin speed | W = toggle wind gust | ESC = leave full screen / quit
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
SPIN_SPEED = 0.4                  # radians per second
LIGHT = np.array([-0.6, 0.6, -0.55]); LIGHT /= np.linalg.norm(LIGHT)

FALLING_LEAVES = 160              # leaves in the air at once
GROUND_Y = -1.05

# build timeline (seconds)
T_GROUND, T_TRUNK, T_LEAVES, T_FALL = 0.0, 0.3, 2.6, 4.6

rng = np.random.default_rng(11)

LEAF_COLS = np.array([
    (200, 30, 25), (225, 55, 25), (240, 95, 25), (250, 140, 30), (250, 185, 45),
    (235, 205, 70), (175, 25, 35), (215, 75, 40), (190, 120, 30), (160, 170, 50)], float)
BARK = np.array([(125, 85, 55), (105, 70, 45), (145, 100, 65), (90, 62, 42)], float)


def unit(v):
    return v / np.linalg.norm(v, axis=-1, keepdims=True)


# kinds: 0 appear in place (growth via timing), 1 pop from anchor, 3 spread out radially
class Cloud:
    def __init__(self):
        self.d = {k: [] for k in ("p", "n", "c", "t0", "dur", "kind", "anchor")}

    def add(self, p, n, c, t0, dur, kind, anchor=None):
        k = len(p)
        self.d["p"].append(np.asarray(p, float))
        self.d["n"].append(np.asarray(n, float))
        self.d["c"].append(np.broadcast_to(np.asarray(c, float), (k, 3)))
        self.d["t0"].append(np.broadcast_to(np.asarray(t0, float), (k,)))
        self.d["dur"].append(np.full(k, dur))
        self.d["kind"].append(np.full(k, kind))
        self.d["anchor"].append(np.asarray(p, float) if anchor is None
                                else np.broadcast_to(np.asarray(anchor, float), (k, 3)))

    def done(self):
        out = {}
        for k, v in self.d.items():
            a = np.concatenate(v)
            out[k] = a if k == "kind" else a.astype(np.float32)
        return out


# ------------------------------------------------------------------ tree
def make_branches():
    """Recursive maple branching. Returns list of (start, end, r0, r1, depth, t_start)."""
    segs = []

    def grow(start, direction, length, radius, depth, t_start):
        end = start + direction * length
        r1 = radius * 0.68
        segs.append((start, end, radius, r1, depth, t_start))
        t_end = t_start + 0.45
        if depth >= 4:
            return
        kids = 3 if depth < 2 else rng.integers(2, 4)
        base_ang = rng.uniform(0, 2 * np.pi)
        for k in range(kids):
            az = base_ang + k * 2 * np.pi / kids + rng.uniform(-0.4, 0.4)
            spread = rng.uniform(0.45, 0.75) if depth > 0 else rng.uniform(0.5, 0.7)
            side = np.array([math.cos(az), 0, math.sin(az)])
            nd = unit(direction * math.cos(spread) + side * math.sin(spread) + [0, 0.15, 0])
            grow(end, nd, length * rng.uniform(0.62, 0.78), r1, depth + 1, t_end)

    grow(np.array([0, GROUND_Y, 0.0]), np.array([0, 1.0, 0]), 0.95, 0.13, 0, T_TRUNK)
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
        # bark ridges: darker vertical grooves
        groove = (np.sin(ang * 9 + s * 3) > 0.55)
        col = BARK[rng.integers(0, len(BARK), n)] * rng.uniform(0.85, 1.15, (n, 1))
        col[groove] *= 0.6
        nrm = unit(nrm + rng.normal(0, 0.15, (n, 3)))
        cloud.add(p, nrm, col, ts + s * 0.45, 0.08, 0)
        if depth >= 3:
            tips.append((b, depth))
        if depth == 0:
            # root flare at the base
            m = 2500
            ang = rng.uniform(0, 2 * np.pi, m)
            hgt = rng.random(m) ** 2 * 0.18
            flare = r0 * (1 + 0.9 * (1 - hgt / 0.18) ** 2 * (0.6 + 0.4 * np.abs(np.sin(ang * 2.5))))
            p = np.column_stack([flare * np.cos(ang), GROUND_Y + hgt, flare * np.sin(ang)])
            nrm = unit(np.column_stack([np.cos(ang), np.full(m, 0.4), np.sin(ang)]))
            col = BARK[rng.integers(0, len(BARK), m)] * rng.uniform(0.8, 1.1, (m, 1))
            cloud.add(p, nrm, col, ts, 0.3, 0)
    return tips


CANOPY_C = np.array([0, 0.75, 0])
CANOPY_R = np.array([1.35, 0.95, 1.35])


def build_canopy(cloud, tips):
    leaf_pts = []
    for (tip, depth) in tips:
        # several leaf clumps around each branch tip
        for _ in range(3 if depth == 4 else 2):
            c = tip + rng.normal(0, 0.12, 3)
            # keep clumps inside a rounded maple-crown envelope
            e = (c - CANOPY_C) / CANOPY_R
            if np.linalg.norm(e) > 1.0:
                c = CANOPY_C + e / np.linalg.norm(e) * 0.97 * CANOPY_R
            rad = rng.uniform(0.2, 0.32)
            k = 520
            v = unit(rng.normal(0, 1, (k, 3)))
            r = rad * rng.random(k) ** 0.25
            p = c + v * r[:, None] * [1, 0.8, 1]
            # height-based palette: deep reds on top, oranges and golds lower down
            hfac = np.clip((p[:, 1] - 0.0) / 1.6, 0, 1)
            pick = np.clip((1 - hfac) * 7 + rng.normal(0, 1.6, k), 0, len(LEAF_COLS) - 1).astype(int)
            col = LEAF_COLS[pick] * rng.uniform(0.8, 1.15, (k, 1))
            # leaf normals: outward from crown + strong per-leaf jitter (flutter look)
            out = unit(p - CANOPY_C + [0, 0.3, 0])
            nrm = unit(out * 0.8 + v * 0.5 + rng.normal(0, 0.45, (k, 3)))
            t0 = T_LEAVES + (1 - hfac) * 0.2 + rng.uniform(0, 1.2)
            cloud.add(p, nrm, col, t0, 0.35, 1, c)
            leaf_pts.append(np.column_stack([p, col]))
    return np.concatenate(leaf_pts)


def build_ground(cloud):
    n = 22000
    r = 2.1 * np.sqrt(rng.random(n))
    a = rng.uniform(0, 2 * np.pi, n)
    # leaf piles: bumps near the trunk and a few drifts
    bumps = 0.05 * np.exp(-((r - 0.55) / 0.35) ** 2) * (0.6 + 0.4 * np.sin(a * 3))
    y = GROUND_Y + bumps + rng.normal(0, 0.004, n)
    p = np.column_stack([r * np.cos(a), y, r * np.sin(a)])
    nrm = unit(np.column_stack([rng.normal(0, 0.25, n), np.ones(n), rng.normal(0, 0.25, n)]))
    grass = np.array([(70, 95, 35), (90, 110, 40), (60, 80, 30), (105, 105, 45)], float)
    col = grass[rng.integers(0, 4, n)] * rng.uniform(0.75, 1.1, (n, 1))
    # fallen leaves: denser close to the tree
    leafy = rng.random(n) < 0.8 * np.exp(-r / 1.2) + 0.3
    col[leafy] = LEAF_COLS[rng.integers(0, len(LEAF_COLS), leafy.sum())] * rng.uniform(0.7, 1.05, (leafy.sum(), 1))
    # soft dark edge
    edge = r > 1.95
    col[edge] *= 0.6
    cloud.add(p, nrm, col, T_GROUND + r / 2.1 * 0.6, 0.4, 3, p)


SEGS = make_branches()
cloud = Cloud()
build_ground(cloud)
TIPS = build_wood(cloud, SEGS)
LEAF_SOURCE = build_canopy(cloud, TIPS)          # where falling leaves start
S = cloud.done()
N = len(S["p"])
KIND = S["kind"]
T_END = float((S["t0"] + S["dur"]).max()) + 0.05

# ------------------------------------------------------------------ falling leaves
# each falling leaf is a small flat maple-ish shape made of points
_shape = []
for i in range(5):                                        # 5 lobes
    a = -np.pi / 2 + (i - 2) * 0.62
    for t in np.linspace(0.05, 1, 6):
        for w in (-0.3, 0, 0.3):
            ang = a + w * 0.35 * (1 - t)
            rr = 0.055 * t * (1.0 if i == 2 else 0.8)
            _shape.append((rr * math.cos(ang), -rr * math.sin(ang)))
LEAF_SHAPE = np.array(_shape, np.float32)                 # (k, 2) in leaf plane
LEAF_K = len(LEAF_SHAPE)


class Leaves:
    def __init__(self, n):
        self.n = n
        self.pos = np.zeros((n, 3)); self.col = np.zeros((n, 3))
        self.spin_axis = unit(rng.normal(0, 1, (n, 3)))
        self.spin = np.zeros(n); self.spin_rate = np.zeros(n)
        self.fall = np.zeros(n); self.phase = np.zeros(n); self.sway = np.zeros(n)
        self.landed = np.zeros(n)          # seconds left lying on the ground (0 = in air)
        self.active = np.zeros(n, bool)
        self.next_spawn = rng.uniform(0, 6, n)
        for i in range(n):
            self.respawn(i)

    def respawn(self, i):
        src = LEAF_SOURCE[rng.integers(len(LEAF_SOURCE))]
        self.pos[i] = src[:3] + rng.normal(0, 0.03, 3)
        self.col[i] = src[3:]
        self.spin[i] = rng.uniform(0, 2 * np.pi)
        self.spin_rate[i] = rng.uniform(1.5, 4.0) * rng.choice([-1, 1])
        self.fall[i] = rng.uniform(0.18, 0.34)
        self.phase[i] = rng.uniform(0, 2 * np.pi)
        self.sway[i] = rng.uniform(0.25, 0.55)
        self.landed[i] = 0

    def update(self, dt, t, wind):
        live = self.active & (self.landed == 0)
        if live.any():
            ph = t * 1.7 + self.phase[live]
            self.pos[live, 1] -= self.fall[live] * dt * (1 + 0.5 * np.sin(ph * 2) ** 2)
            self.pos[live, 0] += (np.sin(ph) * self.sway[live] + wind) * dt
            self.pos[live, 2] += np.cos(ph * 0.8) * self.sway[live] * 0.7 * dt
            self.spin[live] += self.spin_rate[live] * dt
        # touch down
        down = live & (self.pos[:, 1] <= GROUND_Y + 0.02)
        self.pos[down, 1] = GROUND_Y + 0.02
        self.landed[down] = rng.uniform(2.5, 6.0, down.sum())
        # lying leaves wait, then go back up into the canopy
        lying = self.landed > 0
        self.landed[lying] -= dt
        back = lying & (self.landed <= 0)
        for i in np.nonzero(back)[0]:
            self.respawn(i)
        # staggered start
        waiting = ~self.active & (t >= T_FALL + self.next_spawn)
        self.active[waiting] = True

    def points(self):
        """Return (p, n, c) for all visible leaves."""
        idx = np.nonzero(self.active)[0]
        if len(idx) == 0:
            return None
        k = len(idx)
        ax = self.spin_axis[idx]
        ang = self.spin[idx]
        lying = self.landed[idx] > 0
        # leaf frame: start in the XZ plane, rotate about its own axis (Rodrigues)
        base_u = unit(np.cross(ax, np.tile([0, 1, 0.01], (k, 1))))
        base_v = np.cross(ax, base_u)
        ca, sa = np.cos(ang)[:, None], np.sin(ang)[:, None]
        u = base_u * ca + base_v * sa
        v = np.cross(ax, u) * 0.5 + ax * 0.5
        v = unit(v)
        # lying leaves are flat on the ground
        u[lying] = [1, 0, 0]; v[lying] = [0, 0, 1]
        nrm = unit(np.cross(u, v))
        nrm[lying] = [0, 1, 0]
        p = (self.pos[idx][:, None, :]
             + LEAF_SHAPE[None, :, 0:1] * u[:, None, :]
             + LEAF_SHAPE[None, :, 1:2] * v[:, None, :])
        # two-sided: face the normal toward the light so both sides catch it
        nrm = np.where((nrm @ LIGHT)[:, None] < 0, -nrm, nrm) * 0.9 + nrm * 0.1
        n = np.repeat(nrm, LEAF_K, axis=0)
        c = np.repeat(self.col[idx], LEAF_K, axis=0)
        return p.reshape(-1, 3), n, c


leaves = Leaves(FALLING_LEAVES)

# ------------------------------------------------------------------ pygame
pygame.init()
screen = pygame.display.set_mode((W, H), pygame.SCALED | pygame.RESIZABLE)
pygame.display.set_caption("Autumn Tree")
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

# dusk sky gradient
SKY = pygame.Surface((W, H))
for y in range(H):
    k = y / H
    SKY.fill((int(12 + 28 * k), int(10 + 14 * k), int(28 - 10 * k)), (0, y, W, 1))

# distant drifting leaves (screen space, background)
far = np.column_stack([rng.uniform(0, W, 140), rng.uniform(0, H, 140), rng.uniform(0.4, 1.2, 140),
                       rng.uniform(0, 2 * np.pi, 140)])
far_col = (LEAF_COLS[rng.integers(0, len(LEAF_COLS), 140)] * 0.45).astype(int).tolist()


def ease_out(t):
    t = np.clip(t, 0, 1)
    return 1 - (1 - t) ** 3


def ease_back(t):
    t = np.clip(t, 0, 1)
    return 1 + 2.7 * (t - 1) ** 3 + 1.7 * (t - 1) ** 2


def scene_points(t):
    if t > T_END:
        return S["p"], S["n"], S["c"]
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
    return p, S["n"][sel], S["c"][sel]


def draw(t, angle, gust):
    sp = scene_points(t)
    if sp is None:
        return
    p, n, c = sp
    lf = leaves.points()
    if lf is not None:
        p = np.concatenate([p, lf[0]]); n = np.concatenate([n, lf[1]]); c = np.concatenate([c, lf[2]])

    ca, sa = math.cos(angle), math.sin(angle)
    ct, st = math.cos(TILT), math.sin(TILT)

    def xform(v):
        x = v[:, 0] * ca - v[:, 2] * sa
        z = v[:, 0] * sa + v[:, 2] * ca
        y = v[:, 1]
        return np.column_stack([x, y * ct + z * st, -y * st + z * ct])

    pv, nv = xform(p), xform(n)
    # canopy shimmer: leaves catch the light differently as wind moves them
    lam = np.clip(nv @ LIGHT, 0, 1)
    inten = 0.30 + 0.9 * lam
    col = c * inten[:, None]
    # warm rim light from the low sun behind
    rim = np.clip(-nv[:, 2], 0, 1) ** 3 * 0.0 + np.clip(nv[:, 0], 0, 1) ** 4 * 0.25
    col += np.array([255, 150, 60]) * rim[:, None] * (c.mean(axis=1, keepdims=True) / 255)

    depth = CAM_DIST + pv[:, 2]
    f = 3.2 / depth * W / 2.4
    sx = W / 2 + pv[:, 0] * f
    sy = H / 2 + 75 - pv[:, 1] * f
    cx = (sx // CELL_W).astype(np.int32)
    cy = (sy // CELL_H).astype(np.int32)
    ok = (cx >= 0) & (cx < COLS - 1) & (cy >= 0) & (cy < ROWS - 1)
    cx, cy, depth, col = cx[ok], cy[ok], depth[ok], col[ok]

    # z-buffer: (quantized depth << 32 | index), keep minimum per cell
    dq = np.clip((depth - 3.0) * 4000, 0, 2**30).astype(np.int64)
    key = (dq << 32) | np.arange(len(dq), dtype=np.int64)
    EMPTY = np.iinfo(np.int64).max
    zbuf = np.full(COLS * ROWS, EMPTY, np.int64)
    base = cy * COLS + cx
    np.minimum.at(zbuf, base, key)
    np.minimum.at(zbuf, base + 1, key + (1 << 32))
    cells = np.nonzero(zbuf != EMPTY)[0]
    idx = (zbuf[cells] & 0xFFFFFFFF).astype(np.int64)

    colr = np.clip(col[idx], 0, 255)
    bright = colr.max(axis=1) / 255
    chars = (3 + np.clip(bright, 0, 0.999) * (len(CHARS) - 3)).astype(int)
    ci = colr.astype(int)
    q = ((ci[:, 0] >> 3) << 10) | ((ci[:, 1] >> 3) << 5) | (ci[:, 2] >> 3)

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
    fullscreen, gust = False, False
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
                    leaves.active[:] = False; leaves.next_spawn = rng.uniform(0, 6, leaves.n)
                    for i in range(leaves.n):
                        leaves.respawn(i)
                elif e.key == pygame.K_SPACE:
                    spinning = not spinning
                elif e.key == pygame.K_UP:
                    speed = min(speed + 0.2, 4.0)
                elif e.key == pygame.K_DOWN:
                    speed = max(speed - 0.2, -4.0)
                elif e.key == pygame.K_w:
                    gust = not gust
        t = pygame.time.get_ticks() / 1000 - t0
        if spinning:
            angle += dt * speed
        wind = 0.12 + (0.6 if gust else 0.0) + 0.08 * math.sin(t * 0.5)
        leaves.update(dt, t, wind)

        screen.blit(SKY, (0, 0))
        # background drifting leaves
        far[:, 1] += far[:, 2] * 30 * dt
        far[:, 0] += (wind * 60 + np.sin(t + far[:, 3]) * 15) * dt
        wrap = (far[:, 1] > H) | (far[:, 0] > W)
        far[wrap, 1] = rng.uniform(-40, H * 0.6, wrap.sum()) * (rng.random(wrap.sum()) < 0.3) - 5
        far[wrap, 0] = rng.uniform(-50, W * 0.7, wrap.sum())
        for (x, y, s, ph), fc in zip(far.tolist(), far_col):
            w = 3 if s > 0.8 else 2
            screen.fill(fc, (x, y, w, max(1, w - abs(int(math.sin(t * 3 + ph) * w)))))

        draw(t, angle, gust)
        pygame.display.flip()


if __name__ == "__main__":
    main()
