"""The dP2 metric near the pentagon's vertices: the Einstein defect along vertex rays,
and smoothness and convexity up to the boundary rather than on finite point sets.

FIRST VERSION WITHDRAWN (2026-12-02).  It evaluated |Ric_cone| and |Riem_Y|^2 by
automatic differentiation up to 0.9999 of the way to each vertex.  The same code on the
exact conifold metric (Ricci-flat, |Riem_Y|^2 = 136) returns |Ric| = 4.5e-4 at 0.999 and
1.1 at 0.9999 and |Riem|^2 = 138.6 at 0.9999: near a vertex the Guillemin Hessian grows
like 1/l and the third derivatives entering the curvature cancel to a few digits.  The
dP2 values beyond 0.99 were therefore below the floating-point floor.  The estimator,
not the threshold, was wrong; the gates below replace it.

WHAT IS MEASURED NOW, along the ray from the centroid to each vertex:
  * |delta| = |Ric_cone| at r = 1 (the Einstein defect of the link) at fractions
    0.5, 0.9, 0.99 only, each next to the same quantity on the exact conifold at the
    same fraction (the floor);
  * the Monge-Ampere residual (log det Hess, no third derivatives) at fractions up to
    0.9999, minus its mean, next to the conifold value (exactly constant);
  * Abreu's regularity quantity  f(s) = det(Hess G_P(s)) * prod_a l_a(s): the metric
    extends smoothly to the boundary when G_P - Guillemin is smooth on the closed
    polygon (here a polynomial) and f is smooth and positive there.  f involves only
    second derivatives of the 1/l type and no cancellation, so it can be evaluated up
    to the vertices; we sample it on the vertex rays to 1 - 1e-6 and on 20,000 points
    of which 4,000 lie within 1e-6 .. 1e-2 of an edge.

PRE-REGISTERED (fixed before running this version):
  (V1) at every reported point the conifold floor of |delta| is below 1e-3 of the dP2
       value, and the dP2 |delta| at 0.99 decreases with the degree 12 -> 14 -> 16.
  (V2) the MA residual along every vertex ray converges (values at 0.999 and 0.9999
       agree to 10% or both lie below 1e-6) and the conifold floor at the same points
       is below 1e-8.
  (V3) f is positive at every sampled point and converges along every vertex ray
       (values at 1 - 1e-5 and 1 - 1e-6 agree to 1e-3), for degrees 12, 14, 16.

Usage: PYTHONPATH=. python experiments/dp2/dp2_vertex_rays.py
"""
import sys
import time
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

jax.config.update("jax_enable_x64", True)
ROOT = Path(__file__).resolve().parents[2]
for p in (ROOT, ROOT / "experiments" / "dp2", ROOT / "experiments" / "dp3kt"):
    sys.path.insert(0, str(p))

from sugrasol.cone import dp2, conifold, B_CONIFOLD                  # noqa: E402
from sugrasol.curvature import ricci, toric_metric                    # noqa: E402
from sugrasol.laplacian import polygon_quadrature, slice_potential   # noqa: E402
from sugrasol.ypq import residual_on_slice, slice_chart, t_of_s       # noqa: E402
from eager_riem2_check import cone_potential_from_u                  # noqa: E402
from dp2_metric_sensitivity import fit                                    # noqa: E402

F_DELTA = (0.5, 0.9, 0.99)
F_RES = (0.5, 0.9, 0.99, 0.999, 0.9999)
F_ABREU = (0.9, 0.99, 1 - 1e-3, 1 - 1e-4, 1 - 1e-5, 1 - 1e-6)
DEGS = (12, 14, 16)


def ric_norm(chart, u, s):
    G6 = cone_potential_from_u(chart, u)
    g6 = toric_metric(G6, 3)
    y = t_of_s(chart, s) / 2.0
    x = jnp.concatenate([y, jnp.zeros(3)])
    gi = jnp.linalg.inv(g6(x))
    Ric = ricci(g6, x)
    return jnp.sqrt(jnp.einsum("ab,cd,ac,bd->", gi, gi, Ric, Ric))


def abreu_f(chart, u, s):
    return jnp.linalg.det(jax.hessian(u)(s)) * jnp.prod(chart.cone.ells(t_of_s(chart, s)))


def ray_points(V, fracs):
    cen = V.mean(0)
    return np.array([cen + f * (v - cen) for v in V for f in fracs]), cen


def residual_profile(ch, psi, pts):
    qp, qw = polygon_quadrature(np.asarray(ch.verts_s), ngl=24)
    rq = np.asarray(jax.vmap(lambda s: residual_on_slice(ch, psi, s))(jnp.asarray(qp)))
    mean = float(np.sum(np.asarray(qw) * rq) / np.sum(qw))
    r = np.asarray(jax.vmap(lambda s: residual_on_slice(ch, psi, s))(jnp.asarray(pts)))
    return r - mean


def main():
    t0 = time.time()
    fails = []
    # ------------------------------------------------ floors on the exact conifold
    chc = slice_chart(conifold(), B_CONIFOLD)
    uc = slice_potential(chc, lambda s: 0.0)
    Vc = np.asarray(chc.verts_s)
    pd, _ = ray_points(Vc, F_DELTA)
    floor_delta = np.asarray(jax.vmap(lambda s: ric_norm(chc, uc, s))(jnp.asarray(pd))).reshape(len(Vc), -1)
    pr, _ = ray_points(Vc, F_RES)
    floor_res = np.abs(residual_profile(chc, lambda s: 0.0, pr)).reshape(len(Vc), -1)
    print("=" * 100)
    print("[dP2 vertex rays] dP2 at b* near the vertices; floors from the exact conifold")
    print("=" * 100)
    print(f"  conifold floor, |Ric| at {F_DELTA}: max over vertices "
          + "  ".join(f"{v:.1e}" for v in floor_delta.max(0)))
    print(f"  conifold floor, MA residual at {F_RES}: max over vertices "
          + "  ".join(f"{v:.1e}" for v in floor_res.max(0)), flush=True)
    if floor_res.max() > 1e-8:
        fails.append(f"(V2) conifold residual floor {floor_res.max():.1e}")

    cone = dp2()
    b = jnp.array([3.0, 0.0, 3.0 * (19.0 - 3.0 * np.sqrt(33.0)) / 16.0])
    d99 = {}
    for deg in DEGS:
        ch, psi, nc, tr, held, rms, nit = fit(cone, b, deg)
        u = slice_potential(ch, psi)
        V = np.asarray(ch.verts_s)
        nv = len(V)
        pts, cen = ray_points(V, F_DELTA)
        dl = np.asarray(jax.vmap(lambda s: ric_norm(ch, u, s))(jnp.asarray(pts))).reshape(nv, -1)
        dc = float(ric_norm(ch, u, jnp.asarray(cen)))
        ptr, _ = ray_points(V, F_RES)
        rr = residual_profile(ch, psi, ptr).reshape(nv, -1)
        pta, _ = ray_points(V, F_ABREU)
        fa = np.asarray(jax.vmap(lambda s: abreu_f(ch, u, s))(jnp.asarray(pta))).reshape(nv, -1)
        d99[deg] = dl[:, -1]
        print(f"\n  degree {deg} (held-out {held:.1e}, det. rms {rms:.1e}); |delta| at the centroid {dc:.2e}")
        print(f"  {'vtx':>3} | |delta| at {F_DELTA} | MA residual at {F_RES} | f = det Hess * prod l at 1-1e-5, 1-1e-6")
        for k in range(nv):
            print(f"  {k:>3} | " + " ".join(f"{v:8.2e}" for v in dl[k]) + " | "
                  + " ".join(f"{v:+9.2e}" for v in rr[k]) + " | "
                  + f"{fa[k, -2]:.8f} {fa[k, -1]:.8f}", flush=True)
        ratio = floor_delta.max(0)[None, :] / np.maximum(np.abs(dl), 1e-300)   # floor per fraction
        if ratio.max() > 1e-3:
            fails.append(f"(V1) deg {deg}: conifold floor / |delta| up to {ratio.max():.1e}")
        conv = np.abs(rr[:, -1] - rr[:, -2]) / np.maximum(np.abs(rr[:, -2]), 1e-300)
        ok = (conv < 0.1) | (np.maximum(np.abs(rr[:, -1]), np.abs(rr[:, -2])) < 1e-6)
        if not np.all(ok):
            fails.append(f"(V2) deg {deg}: residual not converged at vertices {np.where(~ok)[0].tolist()}")
        fconv = np.abs(fa[:, -1] / fa[:, -2] - 1)
        if np.any(fa <= 0) or fconv.max() > 1e-3:
            fails.append(f"(V3) deg {deg}: f min {fa.min():.2e}, ray convergence {fconv.max():.1e}")
        # dense sampling for (V3)
        rng = np.random.default_rng(3)
        P = rng.dirichlet(np.ones(nv), size=20000) @ V
        nb = 4000
        e = rng.integers(0, nv, nb)
        q = V[e] + rng.uniform(0, 1, nb)[:, None] * (V[(e + 1) % nv] - V[e])
        h = 10 ** rng.uniform(-6, -2, nb)
        P[:nb] = q + h[:, None] * (cen - q)
        fd = np.asarray(jax.vmap(lambda s: abreu_f(ch, u, s))(jnp.asarray(P)))
        print(f"  f on 20,000 points (4,000 within 1e-6..1e-2 of an edge): min {fd.min():.6f}, "
              f"max {fd.max():.6f}")
        if fd.min() <= 0:
            fails.append(f"(V3) deg {deg}: f <= 0 on the dense set")
    dec = np.all(d99[14] < d99[12]) and np.all(d99[16] < d99[14])
    print(f"\n  |delta| at 0.99 of each vertex ray: deg 12 {np.array2string(d99[12], precision=2)}")
    print(f"                                      deg 14 {np.array2string(d99[14], precision=2)}")
    print(f"                                      deg 16 {np.array2string(d99[16], precision=2)}")
    print(f"  (V1) decreasing with degree at every vertex: {'PASS' if dec else 'FAIL'}")
    if not dec:
        fails.append("(V1) not decreasing with degree")
    print(f"\nFAILURES: {fails if fails else 'none'}   ({time.time() - t0:.0f} s)")


if __name__ == "__main__":
    main()
