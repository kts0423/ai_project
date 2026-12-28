"""물건을 쥔 손 모양을 계산한다: 손바닥을 앉히고, 손가락을 마디마다 닿을 때까지 감고, 엄지를 얹은 다음 손 전체를 함께 다듬는다.

물건은 겉에서 잰 거리(밖이 +)를 격자에 미리 구해 두고 읽는다. 살은 조금 눌리므로 PRESS만큼 파고드는 것은 닿은 것으로 친다.
"""
import igl
import numba as nb
import numpy as np
from scipy.optimize import least_squares, minimize

from hand_model import FIRST, HAND, INDEX, LITTLE, MIDDLE, THUMB, between, bone, rot, unit

DEG = np.pi / 180
MIRROR = np.array([-1.0, 1.0, 1.0])
PRESS = 0.0010  # 닿은 살이 눌리는 깊이(m)
FAR = 0.05
COARSE, CLOSE = 5, 0.012  # 거리장: 먼저 재는 칸의 배율, 촘촘히 재는 두께(m)
# 마디마다 굽히는 범위(도): 손가락 [첫, 가운데, 끝], 엄지 [벌림, 굽힘 셋, 돌림]
BENDS = ((-20, 92), (0, 108), (0, 72))
THUMBS = ((-35, 38), (-25, 45), (-10, 58), (-12, 78), (-40, 35))


@nb.njit(cache=True, fastmath=True)
def _read(d, lo, h, p, out):
    nx, ny, nz = d.shape
    for i in range(p.shape[0]):
        x, y, z = (p[i, 0] - lo[0]) / h, (p[i, 1] - lo[1]) / h, (p[i, 2] - lo[2]) / h
        if x < 0 or y < 0 or z < 0 or x > nx - 1.001 or y > ny - 1.001 or z > nz - 1.001:
            out[i] = FAR
            continue
        a, b, c = int(x), int(y), int(z)
        x, y, z = x - a, y - b, z - c
        u = d[a, b, c] * (1 - x) + d[a + 1, b, c] * x
        v = d[a, b + 1, c] * (1 - x) + d[a + 1, b + 1, c] * x
        w = d[a, b, c + 1] * (1 - x) + d[a + 1, b, c + 1] * x
        t = d[a, b + 1, c + 1] * (1 - x) + d[a + 1, b + 1, c + 1] * x
        out[i] = (u * (1 - y) + v * y) * (1 - z) + (w * (1 - y) + t * y) * z


class Shape:
    """부딪히는 것들(물건, 다른 손)의 거리장."""

    def __init__(s, pos, tri, at, reach=0.12, step=0.002):
        s.pos, s.tri, s.step = pos, tri, step
        s.lo = np.asarray(at, float) - reach
        n = int(round(reach * 2 / step)) + 1
        # 듬성듬성 먼저 재고, 겉에서 가까운 칸만 촘촘히 잰다
        wide = step * COARSE
        rough = s._measure(np.arange(-(-n // COARSE) + 1) * wide)
        fine = np.arange(n) * step
        g = np.stack(np.meshgrid(fine, fine, fine, indexing="ij"), -1).reshape(-1, 3) + s.lo
        d = np.empty(len(g))
        _read(rough, s.lo, wide, g, d)
        near = np.abs(d) < CLOSE + wide * 1.8
        d[near] = s._signed(g[near])
        s.field = d.reshape(n, n, n)

    def _signed(s, p):
        return np.clip(igl.signed_distance(np.asfortranarray(p), np.asfortranarray(s.pos), np.asfortranarray(s.tri), igl.SIGNED_DISTANCE_TYPE_FAST_WINDING_NUMBER)[0], -FAR, FAR)

    def _measure(s, ticks):
        g = np.stack(np.meshgrid(ticks, ticks, ticks, indexing="ij"), -1).reshape(-1, 3) + s.lo
        return s._signed(g).reshape((len(ticks),) * 3)

    def distance(s, p):
        out = np.empty(len(p))
        _read(s.field, s.lo, s.step, np.ascontiguousarray(p), out)
        return out


def along(ob=0.0, roll=0.0, pitch=0.0):
    """자루(물건의 -Z = 머리, -Y = 날)를 쥔 손의 방향. ob = 자루가 손바닥을 비스듬히 지나는 각, roll = 자루를 축으로 도는 각(도)."""
    base = np.array([[1, 0, 0], [0, 0, 1], [0, -1, 0]], float)  # 손등 = +X, 엄지 = -Z, 팔꿈치 = +Y
    return rot((0, 0, 1), roll * DEG) @ rot((1, 0, 0), pitch * DEG) @ base @ rot((1, 0, 0), ob * DEG)


class Grasp:
    """손 하나가 물건을 쥔 모양. turn·at = 손 좌표를 물건 좌표로 옮기는 회전과 자리."""

    def __init__(s, hand, shape, turn, point, palm):
        """물건의 점 point가 손의 점 palm에 오게 놓고 시작한다."""
        s.hand, s.shape = hand, shape
        s.turn = np.array(turn, float)
        s.at = np.asarray(point, float) - s.turn @ np.asarray(palm, float)
        s.q = np.zeros((5, 5))
        p = hand.pos
        s.palm = np.nonzero((hand.wei[:, HAND] > 0.5) & (hand.nor[:, 0] < -0.3) & (p[:, 2] < -0.01))[0]
        s.seat_skin = np.nonzero((hand.wei[:, [HAND, bone(THUMB, 0), bone(INDEX, 0)]].sum(1) > 0.6) & (hand.nor[:, 0] < 0.6) & (p[:, 2] < -0.005))[0]
        s.fingers = [hand.finger(f) for f in range(5)]
        s.inside = []  # 손가락 [마디] -> 안쪽(손바닥 쪽) 살
        for f in range(5):
            s.inside.append([])
            for k in range(3):
                v = hand.phalanx(f, k)
                i = bone(f, k)
                facing = hand.nor[v] @ np.cross(hand.axes[i][:, 0], hand.axes[i][:, 1])
                s.inside[f].append(v[facing > 0.25])

    # ------------------------------------------------------------ 재기

    def out(s, p):
        """손 좌표 → 물건 좌표."""
        return p @ s.turn.T + s.at

    def into(s, p):
        """물건 좌표 → 손 좌표."""
        return s.turn.T @ (np.asarray(p, float) - s.at)

    def gap(s, p):
        return s.shape.distance(s.out(p))

    def skin(s, sel=slice(None)):
        return s.hand.skin(s.hand.bend(s.q), sel)

    # ------------------------------------------------------------ 손바닥

    def press(s, depth=0.0015, way=(-1, 0, 0)):
        """손을 물렸다가 손바닥이 depth만큼 눌릴 때까지 way 쪽으로 민다."""
        way, start = s.turn @ np.asarray(way, float), s.at.copy()
        p = s.hand.pos[s.palm]
        for x in np.linspace(-0.06, 0.06, 241):
            s.at = start + way * x
            if np.partition(s.gap(p), 4)[4] < -depth:
                s.at = start + way * (x - 0.0005)
                break
        return s

    def seat(s, free=(8, 8, 8), shift=0.010, deep=0.0022, touch=0.6, hard=4.0, keep=0.4, points=(), rounds=420):
        """조금씩 돌리고 밀어 넓게 닿고 얕게 파고드는 자리를 찾는다. points = [(손의 점, 물건의 점, mm마다 무게)]"""
        q = s.q.copy()
        q[THUMB] = np.array([32, -8, 5, 8, 0]) * DEG  # 엄지를 벌려 물갈퀴를 연 모양
        area = s.hand.area[s.seat_skin] * 1e4
        p = s.hand.skin(s.hand.bend(q), s.seat_skin)
        turn, at, pivot = s.turn.copy(), s.at.copy(), np.array([-0.03, 0, -0.06])

        def place(v):
            r = turn @ rot((1, 0, 0), v[0] * free[0] * DEG) @ rot((0, 1, 0), v[1] * free[1] * DEG) @ rot((0, 0, 1), v[2] * free[2] * DEG)
            return r, at + turn @ pivot - r @ pivot + v[3:] * shift

        def cost(v):
            r, t = place(v)
            d = s.shape.distance(p @ r.T + t)
            e = -(area * np.exp(-(np.maximum(d, 0) / 0.003) ** 2)).sum() * touch
            e += (area * np.maximum(-d - deep, 0)).sum() * 1000 * hard + keep * (v ** 2).sum()
            return e + sum(w * 1000 * np.linalg.norm(r @ np.asarray(a) + t - np.asarray(b)) for a, b, w in points)

        best = None
        for step in (0.6, -0.6):
            r = minimize(cost, np.zeros(6), method="Nelder-Mead", options={"maxiter": rounds, "initial_simplex": np.concatenate([np.zeros((1, 6)), np.eye(6) * step])})
            if best is None or r.fun < best.fun:
                best = r
        s.turn, s.at = place(best.x)
        return s

    # ------------------------------------------------------------ 손가락

    def curl(s, f, spread=0.0, wrap=0.06, goal=(-0.035, None, -0.045), like=None, liking=0.05, want=(1, 1, 1), limits=BENDS, step=3):
        """손가락 하나를 굽힘 각도를 모두 훑어 마디마다 닿고 덜 파고드는 모양으로 감는다. goal = 손끝이 갈 곳(손 좌표), like = 닮을 손가락."""
        h = s.hand
        i = [bone(f, k) for k in range(3)]
        skin = [h.pos[h.phalanx(f, k)] - h.joint[i[k]] for k in range(3)]
        first = rot((0, 0, -1), spread * DEG)
        goal = np.array([goal[0], h.joint[i[0]][1] * 0.8 if goal[1] is None else goal[1], goal[2]])
        best = None
        for m in np.arange(limits[0][0], limits[0][1] + 0.1, step) * DEG:
            r0 = h.axes[i[0]] @ first @ rot((1, 0, 0), m) @ h.axes[i[0]].T
            o0 = h.joint[i[0]]
            d0 = s.gap(skin[0] @ r0.T + o0)
            deep0 = np.maximum(-d0 - PRESS * 2, 0).sum()
            if deep0 > 0.03:
                continue
            for p in np.arange(limits[1][0], limits[1][1] + 0.1, step) * DEG:
                r1 = r0 @ h.axes[i[1]] @ rot((1, 0, 0), p) @ h.axes[i[1]].T
                o1 = o0 + r0 @ (h.joint[i[1]] - h.joint[i[0]])
                d1 = s.gap(skin[1] @ r1.T + o1)
                deep1 = deep0 + np.maximum(-d1 - PRESS * 2, 0).sum()
                if deep1 > 0.04:
                    continue
                for share in (0.4, 0.55, 0.7):
                    q = min(p * share, limits[2][1] * DEG)
                    r2 = r1 @ h.axes[i[2]] @ rot((1, 0, 0), q) @ h.axes[i[2]].T
                    o2 = o1 + r1 @ (h.joint[i[2]] - h.joint[i[1]])
                    d2 = s.gap(skin[2] @ r2.T + o2)
                    deep = deep1 + np.maximum(-d2 - PRESS * 2, 0).sum()
                    near = [np.partition(x, 3)[3] for x in (d0, d1, d2)]
                    tip = o2 + r2 @ (h.tip[f] - h.joint[i[2]])
                    e = sum(w * min(max(x + PRESS, 0), 0.012) for w, x in zip(want, near)) * 1000 + deep * 400
                    e += 0.02 * (abs(p - 1.2) + abs(m - 0.9)) + 0.3 * abs(share - 0.6) + wrap * 1000 * np.linalg.norm(tip - goal)
                    if like is not None:
                        e += liking * (abs(m - s.q[like][1]) + 0.7 * abs(p - s.q[like][2])) / DEG
                    if best is None or e < best[0]:
                        best = (e, m, p, q)
        s.q[f] = [spread * DEG, *best[1:], 0]
        return s

    def refine(s, which=(1, 2, 3, 4), rounds=3, touch=(0.5, 0.8, 1.0), close=0.35, cascade=0.35, spread=6.0, goals=None):
        """손가락들을 함께 다듬는다: 마디마다 살이 닿고, 이웃한 손가락끼리 붙되 겹치지 않고, 굽힘이 고르게."""
        h = s.hand
        start = s.q.copy()
        for _ in range(rounds):
            for f in which:
                sel = s.fingers[f]
                sel = sel[:: max(1, len(sel) // 260)]
                weight = np.sqrt(h.area[sel] * 1e6)
                pads = [np.nonzero(np.isin(sel, s.inside[f][k]))[0] for k in range(3)]
                near = [g for g in (f - 1, f + 1) if 1 <= g <= 4]

                def cost(v, f=f, sel=sel, weight=weight, pads=pads, near=near):
                    q = s.q.copy()
                    q[f] = np.r_[v, 0] * DEG
                    posed = h.bend(q)
                    d = s.gap(h.skin(posed, sel)) * 1000
                    r = [np.maximum(-d - 1.6, 0) * weight * 0.8]
                    for k in range(3):
                        x = -0.7 * np.log(np.exp(-np.clip(d[pads[k]], -8, 25) / 0.7).mean() + 1e-30)
                        r.append([touch[k] * 3 * np.tanh((x - 1.0) / 3)])
                    c = h.capsules(posed)
                    for g in near:
                        for a in range(3):
                            x = min(between(c[f, a], c[g, b]) - c[f, a, 6] - c[g, b, 6] for b in range(3)) * 1000
                            r.append([close * min(max(x, 0) / 3, 4) + 1.5 * min(x + 1.0, 0)])
                    a = v
                    r.append([a[0] / spread, max(abs(a[0]) - 11, 0), (a[3] - 0.6 * a[2]) / 14, *(np.maximum([lo - x, x - hi], 0).sum() for x, (lo, hi) in zip(a[1:], BENDS))])
                    for g in near:
                        r.append((a[1:3] - q[g][1:3] / DEG) / 22 * cascade)
                    r.append((a[1:] - start[f][1:4] / DEG) / 40)
                    if goals and f in goals:
                        i = bone(f, 2)
                        tip = posed[1][i] + posed[0][i] @ (h.tip[f] - h.joint[i])
                        r.append((tip - goals[f][0]) * 1000 * goals[f][1])
                    return np.concatenate([np.ravel(x) for x in r])

                got = least_squares(cost, s.q[f][:4] / DEG, method="trf", diff_step=2e-3, max_nfev=14, x_scale=[4, 8, 8, 8])
                s.q[f] = np.r_[got.x, 0] * DEG
        return s

    def finger_to(s, f, target, sel_least=0.7, weight=0.6, seeds=((0, 10, 35, 15), (5, 30, 30, 10), (-5, -5, 50, 30), (-8, -15, 55, 40), (8, 0, 45, 20)), limits=((-14, 14), (-20, 80), (0, 100), (-5, 60))):
        """손가락 끝의 지문을 물건의 한 점(방아쇠)에 댄다."""
        h = s.hand
        sel, pad = s.fingers[f], h.pad(f, sel_least)

        def cost(v):
            q = s.q.copy()
            q[f] = np.r_[v, 0] * DEG
            posed = h.bend(q)
            d = s.gap(h.skin(posed, sel))
            e = np.maximum(-d - 0.001, 0).sum() * 1500 + np.linalg.norm(s.out(h.skin(posed, pad)).mean(0) - target) * 1000 * weight
            return e + sum(0.6 * (max(lo - x, 0) + max(x - hi, 0)) for x, (lo, hi) in zip(v, limits)) + 0.01 * abs(v[3] - 0.5 * v[2])

        best = min((minimize(cost, x, method="Nelder-Mead", options={"maxiter": 500, "initial_simplex": np.array([x] + [np.array(x) + np.eye(4)[k] * 12 for k in range(4)], float)}) for x in seeds), key=lambda r: r.fun)
        s.q[f] = np.r_[best.x, 0] * DEG
        return s

    def thumb(s, aim=None, near=0.6, touch=1.0, seeds=((0, 10, 20, 30, 0), (10, 25, 20, 30, -20), (-10, 30, 35, 40, -30), (20, 0, 20, 20, 0)), limits=THUMBS, easy=(5, 8, 20, 25, 0), rounds=420):
        """엄지의 지문 쪽을 물건이나 다른 손가락 위에 얹는다. aim = 지문이 갈 곳(손 좌표)."""
        h = s.hand
        sel, pad = s.fingers[THUMB], h.pad(THUMB, 0.55)
        others = [c for f in range(1, 5) for c in h.capsules(h.bend(s.q))[f]]
        a, b, r = np.array(others)[:, :3], np.array(others)[:, 3:6], np.array(others)[:, 6]
        ab = b - a
        size = (ab ** 2).sum(1)

        def fingers(p):
            t = np.clip(((p[:, None] - a) * ab).sum(2) / size, 0, 1)
            return (np.linalg.norm(p[:, None] - a - ab * t[..., None], axis=2) - r).min(1)

        def cost(v):
            q = s.q.copy()
            q[THUMB] = np.asarray(v) * DEG
            posed = h.bend(q)
            p = h.skin(posed, sel)
            d = np.minimum(s.gap(p), fingers(p))
            f = h.skin(posed, pad)
            x = np.sort(np.minimum(s.gap(f), fingers(f)))[:12].mean()
            e = touch * abs(x + 0.0005) * 1000 + np.maximum(-d - 0.0015, 0).sum() * 300
            if aim is not None:
                e += near * np.linalg.norm(f.mean(0) - aim) * 125
            e += sum(0.5 * (max(lo - y, 0) + max(y - hi, 0)) for y, (lo, hi) in zip(v, limits))
            return e + 0.006 * np.abs(np.asarray(v) - easy).sum()

        best = min((minimize(cost, x, method="Nelder-Mead", options={"maxiter": rounds, "xatol": 0.3, "fatol": 0.01, "initial_simplex": np.array([x] + [np.array(x) + np.eye(5)[k] * 14 for k in range(5)], float)}) for x in seeds), key=lambda r: r.fun)
        s.q[THUMB] = best.x * DEG
        return s

    def pads(s, goals, rest, free=(25, 0.03), stiff=22, weight=1.0, deep=1.2, rounds=60):
        """손끝의 지문을 정한 점에 댄다(집기). 손 전체도 함께 움직인다.

        goals = {손가락: 물건의 점}, rest = 편한 손가락 각도(도, 5×5), free = 처음 자리에서 벗어나기 쉬운 정도(도, m), stiff = 손가락이 rest에서 벗어나기 쉬운 정도(도).
        """
        h, turn, at = s.hand, s.turn.copy(), s.at.copy()
        rest = np.array(rest, float)
        pivot = np.array([-0.03, 0, -0.08])
        skin = np.concatenate([f[::2] for f in s.fingers] + [s.palm[::3]])
        area = np.sqrt(h.area[skin] * 1e6)
        pad = {f: h.pad(f, 0.6) for f in goals}
        lo = np.array([[-30, -25, -10, -10, -40]] + [[-14, -20, 0, 0, -1]] * 4, float)
        hi = np.array([[38, 45, 58, 70, 35]] + [[14, 90, 105, 68, 1]] * 4, float)

        def place(v):
            r = turn @ rot((1, 0, 0), v[0] * DEG) @ rot((0, 1, 0), v[1] * DEG) @ rot((0, 0, 1), v[2] * DEG)
            return r, at + turn @ pivot - r @ pivot + v[3:6] / 1000

        def cost(v):
            q = v[6:].reshape(5, 5)
            r, t = place(v)
            posed = h.bend(q * DEG)
            d = s.shape.distance(h.skin(posed, skin) @ r.T + t) * 1000
            out = [np.maximum(-d - deep, 0) * area * 0.8, v[:3] / free[0], v[3:6] / free[1] / 1000]
            for f, point in goals.items():
                out.append((h.skin(posed, pad[f]).mean(0) @ r.T + t - np.asarray(point)) * 1000 * weight)
            out.append(((q - rest) / stiff).ravel())
            out.append((np.maximum(lo - q, 0) + np.maximum(q - hi, 0)).ravel() * 0.5)
            out.append((q[1:, 3] - 0.55 * q[1:, 2]) / 15)
            c = h.capsules(posed)
            for f, g in ((1, 2), (2, 3), (3, 4), (0, 1), (0, 2)):
                x = np.array([[between(c[f, a], c[g, b]) - c[f, a, 6] - c[g, b, 6] for b in range(3)] for a in range(3)]) * 1000
                out.append(1.5 * np.minimum(x + 1.0, 0).ravel()[1 if f == 0 else 0:])
            return np.concatenate([np.ravel(x) for x in out])

        got = least_squares(cost, np.r_[np.zeros(6), rest.ravel()], method="trf", diff_step=1e-3, max_nfev=rounds, x_scale=np.r_[np.full(3, 8.0), np.full(3, 8.0), np.full(25, 12.0)])
        s.turn, s.at = place(got.x)
        s.q = got.x[6:].reshape(5, 5) * DEG
        return s

    # ------------------------------------------------------------ 결과

    def report(s):
        """[손가락마다 가장 가까운 살의 거리(mm)], 가장 깊이 파고든 깊이(mm), 닿은 넓이(cm²)."""
        d = s.gap(s.skin())
        near = [np.percentile(d[np.concatenate(s.inside[f])], 4) * 1000 for f in range(5)]
        return np.round(near, 1), round(-d.min() * 1000, 1), round((s.hand.area * ((d < 0.0025) & (d > -0.004))).sum() * 1e4, 1)
