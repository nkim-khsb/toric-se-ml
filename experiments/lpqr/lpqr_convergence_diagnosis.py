"""Why the L^{1,5,2} fits converge more slowly than dP2 or Y^{p,q}.

Three measurements, no PDE solve:
  (D1) Best approximation.  The exact slice Hessian of the correction,
         Hess_s psi_exact = (1/2) f (Hess_y G_exact) f^T - Hess_s G_Guillemin,
       with Hess_y G_exact the inverse of the closed-form angular Gram matrix, is linear in
       the coefficients of a polynomial psi.  A least-squares fit of the same orthonormalized
       basis to it, degree by degree, gives the error of the best approximation in that space.
       If its decay per degree matches that of the PDE fits, the rate is a property of
       psi_exact, not of the optimizer or of the equation.
  (D2) Geometric or algebraic.  The ratio of successive errors at fixed degree step; a
       constant ratio is geometric decay (psi_exact analytic on a neighbourhood of the
       closed polygon), a ratio drifting towards one is algebraic (a boundary singularity).
  (D3) The nearest singularity.  In orthotoric coordinates rho^2 = eta - xi (CLPP's
       Delta_theta - x), where the metric degenerates; the real curve xi = eta lies in the
       slice plane outside the polygon.  Its distance to the polygon, in units of the
       polygon's size, sets the radius of the region of analyticity.  For comparison the same
       distance for Y^{p,q} is infinite (alpha = beta: the xi range collapses).

Usage: PYTHONPATH=. python experiments/lpqr/lpqr_convergence_diagnosis.py
"""
import sys
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from lpqr_closed_form_check import clpp_solve, lattice_and_gauge, y_of, gram_ours   # noqa: E402
from sugrasol.cone import MomentCone                                               # noqa: E402
from sugrasol.ypq import slice_chart, t_of_s, whiten_poly, _monomials               # noqa: E402

jax.config.update("jax_enable_x64", True)


def main():
    geo = clpp_solve()
    lat = lattice_and_gauge(geo)
    cone = MomentCone(jnp.asarray(lat["normals"], dtype=float))
    b = jnp.asarray(lat["b"])
    ch = slice_chart(cone, b)
    f = np.asarray(ch.f)
    t0 = np.asarray(ch.t0)

    def s_of(x, th):
        return (2 * y_of(geo, lat, x, th) - t0) @ f.T

    def guill(s):
        t = t_of_s(ch, s)
        ell = cone.ells(t)
        return 0.5 * jnp.sum(ell * jnp.log(ell))
    Hg = jax.jit(jax.hessian(guill))

    # points: Gauss grid in (x, theta); split into fit and test halves
    def grid(n, shift):
        g, _ = np.polynomial.legendre.leggauss(n)
        g = np.clip(g + shift, -0.999, 0.999)
        xs = geo["x1"] + 0.5 * (g + 1) * (geo["x2"] - geo["x1"])
        ths = 0.5 * (g + 1) * (np.pi / 2)
        return [(x, th) for x in xs for th in ths]

    def target(pts):
        S, T = [], []
        for x, th in pts:
            y = y_of(geo, lat, x, th)
            Hy = np.linalg.inv(gram_ours(geo, lat, x, th))
            s = s_of(x, th)
            S.append(s)
            T.append(0.5 * f @ Hy @ f.T - np.asarray(Hg(jnp.asarray(s))))
        return np.array(S), np.array(T)

    S_fit, T_fit = target(grid(40, 0.0))
    S_te, T_te = target(grid(33, 0.0))
    scale = np.sqrt(np.mean(T_te ** 2))
    print("=" * 90)
    print("L^{1,5,2}: best polynomial approximation of the exact correction psi (slice Hessian)")
    print("=" * 90)
    print(f"  rms of Hess psi_exact on the test grid: {scale:.3e}")

    print(f"\n(D1) {'deg':>4} {'basis':>6} | {'rel. rms error, test':>22}")
    errs = {}
    for deg in range(4, 23, 2):
        powers, W = whiten_poly(deg, jnp.asarray(S_fit))
        Hm = jax.jit(jax.vmap(jax.hessian(lambda s: _monomials(s, powers) @ W)))
        A = np.asarray(Hm(jnp.asarray(S_fit))).transpose(0, 2, 3, 1).reshape(-1, W.shape[1])
        c, *_ = np.linalg.lstsq(A, T_fit.reshape(-1), rcond=None)
        At = np.asarray(Hm(jnp.asarray(S_te))).transpose(0, 2, 3, 1).reshape(-1, W.shape[1])
        e = np.sqrt(np.mean((At @ c - T_te.reshape(-1)) ** 2)) / scale
        errs[deg] = e
        print(f"     {deg:>4} {W.shape[1]:>6} | {e:>22.3e}", flush=True)

    degs = sorted(errs)
    ratios = [errs[a] / errs[b] for a, b in zip(degs, degs[1:])]
    print(f"\n(D2) error ratio per two degrees: " + "  ".join(f"{r:.2f}" for r in ratios))

    # (D3) the degeneration curve xi = eta in the slice plane
    al, be = geo["al"], geo["be"]
    zs = np.linspace(1e-6, al - be - 1e-6, 4001)            # xi = eta = z  =>  sin^2 th = z/(al-be), x = al - z
    curve = np.array([s_of(al - z, np.arcsin(np.sqrt(z / (al - be)))) for z in zs])
    V = np.asarray(ch.verts_s)
    diam = max(np.linalg.norm(V[i] - V[j]) for i in range(len(V)) for j in range(len(V)))

    def dist_to_polygon(p):
        d = []
        for i in range(len(V)):
            a, c = V[i], V[(i + 1) % len(V)]
            u = np.clip(np.dot(p - a, c - a) / np.dot(c - a, c - a), 0, 1)
            d.append(np.linalg.norm(p - (a + u * (c - a))))
        return min(d)
    dmin = min(dist_to_polygon(p) for p in curve)
    print(f"\n(D3) real degeneration curve xi = eta (rho^2 = 0): distance to the polygon "
          f"{dmin:.4e}, polygon diameter {diam:.4e}, ratio {dmin / diam:.3f}")
    print(f"     xi range [0, alpha - beta] = [0, {al - be:.4f}],  eta range [alpha - x2, alpha - x1] = "
          f"[{al - geo['x2']:.4f}, {al - geo['x1']:.4f}]")


if __name__ == "__main__":
    main()
