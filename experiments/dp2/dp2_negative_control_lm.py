"""The negative control: optimizer, basis, and a displaced-Reeb control.

Three questions about the obstructed Kahler-Einstein attempt at the regular Reeb vector
of dP2: (i) which basis the regular-b runs use; (ii) whether the plateau could be an
optimizer failure, since L-BFGS exhausts its evaluation budget there; (iii) whether the
same plateau appears when the Reeb vector is displaced on a cone where the solution
exists at b*, here dP3.

(i) negative_control.py uses whiten_poly (orthonormal on the training samples) at both
Reeb vectors.  Here we add a second orthonormalization of the SAME polynomial space,
on the deterministic quadrature nodes of the polygon instead of the samples.

(ii) Levenberg-Marquardt (scipy least_squares, exact Jacobian by forward-mode
differentiation) minimizes the same sum of squared Monge-Amp`ere residuals.  It stops
on its own tolerances (status 1-4) rather than on a budget, and reports the
first-order optimality ||J^T r||_inf at the stopping point.

(iii) dP3 cone, b = (3, delta, 0), delta = 0, 0.05, 0.15, 0.30, no symmetry imposed,
same Levenberg-Marquardt pipeline.  At delta = 0 the Kahler-Einstein metric exists.

PRE-REGISTERED (fixed before running):
  (N1) dP2 at the regular b, degrees 8..14: Levenberg-Marquardt ends on a tolerance
       (status 1-4, not 0) with optimality below 1e-8 x its starting value, and the
       held-out mean-squared residual is above 1e-2 at every degree.
  (N2) dP2 at the regular b: the two orthonormalizations give held-out residuals within
       a factor 2 at every degree (same space, so the minimizer should not depend on it).
  (N3) dP3: at delta = 0 the held-out residual falls below 1e-12 by degree 14; at every
       delta > 0 it stays above 1e-6 at degrees 10, 12, 14, its degree-14 value is at
       least 0.3 of its degree-10 value (a plateau, not a slow decrease), and the
       degree-14 value increases with delta.

Usage: PYTHONPATH=. python experiments/dp2/dp2_negative_control_lm.py
"""
import time

import jax
import jax.numpy as jnp
import numpy as np
from scipy.optimize import least_squares

from sugrasol.cone import B_DP2_REG, dp2, dp3
from sugrasol.laplacian import polygon_quadrature
from sugrasol.ypq import (_monomials, _poly_powers, gauge_fixed, ortho_psi,
                          residual_on_slice, sample_slice, slice_chart, whiten_poly)

jax.config.update("jax_enable_x64", True)


def whiten_on(points, degree):
    """Orthonormalize the same monomial space on an arbitrary point set."""
    powers = _poly_powers(degree)
    A = np.asarray(jax.vmap(lambda s: _monomials(s, powers))(jnp.asarray(points)))
    U, S, Vt = np.linalg.svd(A / np.sqrt(len(points)), full_matrices=False)
    keep = S > 1e-14 * S[0]
    return powers, jnp.asarray(Vt[keep].T / S[keep])


def lm_fit(chart, degree, whitening="samples", seed=1):
    ss = sample_slice(jax.random.PRNGKey(seed), chart, 3000, eps=2e-3)
    ss_te = sample_slice(jax.random.PRNGKey(seed + 6), chart, 3000, eps=2e-3)
    if whitening == "samples":
        powers, W = whiten_poly(degree, ss)
    else:
        qp, _ = polygon_quadrature(np.asarray(chart.verts_s), ngl=24)
        powers, W = whiten_on(np.asarray(qp), degree)
    nc = W.shape[1]

    def res_vec(v, batch):
        psi = gauge_fixed(ortho_psi(v[:nc], powers, W), chart.anchors)
        return jax.vmap(lambda s: residual_on_slice(chart, psi, s))(batch) + v[nc]

    f = jax.jit(lambda v: res_vec(v, ss))
    J = jax.jit(jax.jacfwd(lambda v: res_vec(v, ss)))
    f_te = jax.jit(lambda v: res_vec(v, ss_te))
    r0 = jax.vmap(lambda s: residual_on_slice(chart, lambda s: 0.0, s))(ss)
    v0 = np.zeros(nc + 1)
    v0[nc] = -float(jnp.mean(r0))
    g0 = float(np.max(np.abs(np.asarray(J(jnp.asarray(v0))).T @ np.asarray(f(jnp.asarray(v0))))))
    out = least_squares(lambda v: np.asarray(f(jnp.asarray(v))),
                        v0, jac=lambda v: np.asarray(J(jnp.asarray(v))),
                        method="lm", xtol=1e-15, ftol=1e-15, gtol=1e-15, max_nfev=20000)
    train = float(np.mean(out.fun ** 2))
    held = float(np.mean(np.asarray(f_te(jnp.asarray(out.x))) ** 2))
    return dict(nc=nc, train=train, held=held, status=out.status, nfev=out.nfev,
                opt=float(out.optimality), opt0=g0)


def main():
    t0 = time.time()
    fails = []
    print("=" * 100)
    print("negative control: Levenberg-Marquardt, two orthonormalizations,"
          " displaced Reeb on dP3")
    print("=" * 100, flush=True)

    # ---------------- (N1), (N2) dP2 at the regular Reeb vector
    ch = slice_chart(dp2(), B_DP2_REG)
    print(f"\n  dP2 at the regular b = {tuple(np.array(B_DP2_REG))}")
    print(f"  {'deg':>4} {'basis':>8} {'params':>6} | {'train':>10} {'held-out':>10} | "
          f"{'status':>6} {'nfev':>6} {'optimality':>11} {'/ start':>9}")
    held = {}
    for deg in (8, 10, 12, 14):
        for wh in ("samples", "quadrature"):
            r = lm_fit(ch, deg, wh)
            held[(deg, wh)] = r["held"]
            print(f"  {deg:>4} {wh[:8]:>8} {r['nc']:>6} | {r['train']:>10.3e} {r['held']:>10.3e} | "
                  f"{r['status']:>6} {r['nfev']:>6} {r['opt']:>11.2e} {r['opt'] / r['opt0']:>9.1e}",
                  flush=True)
            if wh == "samples":
                if r["status"] == 0 or r["opt"] > 1e-8 * r["opt0"] or r["held"] < 1e-2:
                    fails.append(f"(N1) dP2 deg {deg}: status {r['status']}, "
                                 f"opt ratio {r['opt'] / r['opt0']:.1e}, held {r['held']:.1e}")
        ratio = held[(deg, "samples")] / held[(deg, "quadrature")]
        if not (0.5 <= ratio <= 2.0):
            fails.append(f"(N2) dP2 deg {deg}: held-out ratio {ratio:.2f}")

    # ---------------- (N3) dP3, displaced Reeb vector
    print(f"\n  dP3 at b = (3, delta, 0), no symmetry imposed")
    print(f"  {'delta':>6} {'deg':>4} {'params':>6} | {'train':>10} {'held-out':>10} | "
          f"{'status':>6} {'nfev':>6} {'optimality':>11}")
    top = {}
    for delta in (0.0, 0.05, 0.15, 0.30):
        chd = slice_chart(dp3(), jnp.array([3.0, delta, 0.0]))
        row = {}
        for deg in (10, 12, 14):
            r = lm_fit(chd, deg, "samples")
            row[deg] = r["held"]
            print(f"  {delta:>6.2f} {deg:>4} {r['nc']:>6} | {r['train']:>10.3e} {r['held']:>10.3e} | "
                  f"{r['status']:>6} {r['nfev']:>6} {r['opt']:>11.2e}", flush=True)
        top[delta] = row[14]
        if delta == 0.0:
            if row[14] > 1e-12:
                fails.append(f"(N3) dP3 delta=0: held-out {row[14]:.1e} at degree 14")
        else:
            if min(row.values()) < 1e-6 or row[14] < 0.3 * row[10]:
                fails.append(f"(N3) dP3 delta={delta}: {row}")
    deltas = (0.05, 0.15, 0.30)
    if not all(top[a] < top[b] for a, b in zip(deltas, deltas[1:])):
        fails.append(f"(N3) degree-14 floor not increasing with delta: {[top[d] for d in deltas]}")
    print(f"\nFAILURES: {fails if fails else 'none'}   ({time.time() - t0:.0f} s)")


if __name__ == "__main__":
    main()
