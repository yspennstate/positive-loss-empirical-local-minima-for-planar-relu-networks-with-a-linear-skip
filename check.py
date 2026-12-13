"""Explicit positive-loss local minima of the width-three empirical loss (planar ReLU with a linear skip).

For a teacher F*(x) = sum_j t_j [v_j . x]_+ and a seeded standard Gaussian sample, the script looks for a width-two
fit by alternating least squares inside an activation cell. In the coordinates z = (u, q_1, q_2) of the paper, the
residual on the sample is u.X_k + sum_i sigma_ik q_i.X_k - T(X_k) with sigma_ik = sign(q_i.X_k), so on an open cell
the width-two loss is a convex quadratic. A least-squares solution that stays in the cell it was computed for, with no
sample point on a zero line, is therefore a local minimum. Splitting q_1 into two halves gives a width-three local
minimum with three positive masses; the script checks this by random perturbations in the original parameters (b, s, w)
and records the loss, the margins and the masses. Standard library only.
"""
import math
import random
import sys


def teacher(angles_deg, masses):
    v = [(math.cos(math.radians(a)), math.sin(math.radians(a))) for a in angles_deg]
    return v, list(masses)


def relu(a):
    return a if a > 0 else 0.0


def f_teacher(v, t, x):
    return sum(tj * relu(vj[0] * x[0] + vj[1] * x[1]) for vj, tj in zip(v, t))


def f_student(b, s, w, x):
    return b[0] * x[0] + b[1] * x[1] + sum(si * relu(wi[0] * x[0] + wi[1] * x[1]) for si, wi in zip(s, w))


def loss(b, s, w, xs, ys):
    return sum((f_student(b, s, w, x) - y) ** 2 for x, y in zip(xs, ys)) / (2 * len(xs))


def solve(a, rhs):
    """Gaussian elimination with partial pivoting for a small dense system."""
    n = len(rhs)
    m = [row[:] + [rhs[i]] for i, row in enumerate(a)]
    for c in range(n):
        p = max(range(c, n), key=lambda r: abs(m[r][c]))
        if abs(m[p][c]) < 1e-14:
            return None
        m[c], m[p] = m[p], m[c]
        for r in range(n):
            if r != c:
                f = m[r][c] / m[c][c]
                if f:
                    for k in range(c, n + 1):
                        m[r][k] -= f * m[c][k]
    return [m[i][n] / m[i][i] for i in range(n)]


def cell_fit(xs, tvals, q1, q2, iters=300):
    """Alternating least squares; returns (u, q1, q2) at a sign fixed point, or None."""
    for _ in range(iters):
        sig = [(1.0 if q1[0] * x[0] + q1[1] * x[1] > 0 else -1.0, 1.0 if q2[0] * x[0] + q2[1] * x[1] > 0 else -1.0)
               for x in xs]
        ata = [[0.0] * 6 for _ in range(6)]
        atb = [0.0] * 6
        for x, (s1, s2), y in zip(xs, sig, tvals):
            row = [x[0], x[1], s1 * x[0], s1 * x[1], s2 * x[0], s2 * x[1]]
            for i in range(6):
                atb[i] += row[i] * y
                for j in range(6):
                    ata[i][j] += row[i] * row[j]
        z = solve(ata, atb)
        if z is None:
            return None
        u, n1, n2 = z[0:2], z[2:4], z[4:6]
        new = [(1.0 if n1[0] * x[0] + n1[1] * x[1] > 0 else -1.0, 1.0 if n2[0] * x[0] + n2[1] * x[1] > 0 else -1.0)
               for x in xs]
        q1, q2 = n1, n2
        if new == sig:
            return u, q1, q2
    return None


def margin(q, xs):
    nq = math.hypot(q[0], q[1])
    return min(abs(q[0] * x[0] + q[1] * x[1]) / (nq * math.hypot(x[0], x[1])) for x in xs)


def run(name, angles, masses, n, seed, starts=30, pert=4000):
    rng = random.Random(seed)
    v, t = teacher(angles, masses)
    xs = [(rng.gauss(0, 1), rng.gauss(0, 1)) for _ in range(n)]
    ys = [f_teacher(v, t, x) for x in xs]
    bstar = (0.5 * sum(tj * vj[0] for vj, tj in zip(v, t)), 0.5 * sum(tj * vj[1] for vj, tj in zip(v, t)))
    tvals = [0.5 * sum(tj * abs(vj[0] * x[0] + vj[1] * x[1]) for vj, tj in zip(v, t)) for x in xs]
    best = None
    for _ in range(starts):
        a1, a2 = rng.uniform(0, math.pi), rng.uniform(0, math.pi)
        fit = cell_fit(xs, tvals, (math.cos(a1), math.sin(a1)), (math.cos(a2), math.sin(a2)))
        if fit is None:
            continue
        u, q1, q2 = fit
        if min(math.hypot(*q1), math.hypot(*q2)) < 1e-6:
            continue
        m1, m2 = margin(q1, xs), margin(q2, xs)
        if min(m1, m2) <= 0:
            continue
        gens = [(q1[0] / 2, q1[1] / 2), (q1[0] / 2, q1[1] / 2), q2] if m1 >= m2 else [(q2[0] / 2, q2[1] / 2), (q2[0] / 2, q2[1] / 2), q1]
        s = [2 * math.hypot(*g) for g in gens]
        w = [(g[0] / math.hypot(*g), g[1] / math.hypot(*g)) for g in gens]
        b = (u[0] + bstar[0] - sum(g[0] for g in gens), u[1] + bstar[1] - sum(g[1] for g in gens))
        l0 = loss(b, s, w, xs, ys)
        if best is None or l0 < best[0]:
            best = (l0, b, s, w, min(m1, m2))
    if best is None:
        print(f"{name} N={n} seed={seed}: no cell fixed point found in {starts} starts")
        return False
    l0, b, s, w, mg = best
    lt = loss((0.0, 0.0), t, v, xs, ys)
    worst = math.inf
    for k in range(pert):
        r = 10 ** rng.uniform(-6, -2) * mg
        b2 = (b[0] + rng.gauss(0, r), b[1] + rng.gauss(0, r))
        s2 = [si + rng.gauss(0, r) for si in s]
        w2 = []
        for wi in w:
            a = math.atan2(wi[1], wi[0]) + rng.gauss(0, r)
            w2.append((math.cos(a), math.sin(a)))
        worst = min(worst, loss(b2, s2, w2, xs, ys) - l0)
    ok = l0 > 1e-6 and min(s) > 0 and worst > -1e-12 * max(1.0, l0)
    print(f"{name} N={n} seed={seed}: loss={l0:.6g} teacher_loss={lt:.3g} masses=({s[0]:.4f},{s[1]:.4f},{s[2]:.4f}) "
          f"min_line_margin={mg:.3e} min_loss_change_over_{pert}_perturbations={worst:.3e} {'PASS' if ok else 'FAIL'}")
    return ok


def main():
    print("Seeded runs; each PASS line exhibits a positive-loss width-three local minimum with three positive masses.")
    cases = [("symmetric", (0, 60, 120), (1, 1, 1)), ("uneven", (10, 75, 140), (1.0, 2.5, 0.7))]
    good = True
    for name, ang, ms in cases:
        for n in (200, 1000):
            for seed in (1, 2):
                good &= run(name, ang, ms, n, seed)
    print("ALL PASS" if good else "SOME FAIL")
    return 0 if good else 1


if __name__ == "__main__":
    sys.exit(main())
