"""dP2 at b*: how three checks scale with the error of the fitted metric.

The three questions:
  (1) is int_Y |Riem|^2 blind to the metric at first order? O'Neill reduces it to
      |Riem_T|^2 + (terms in R_T) + const; on a Kahler surface |Riem|^2 - 4|Ric|^2 + R^2
      is the basic c_2 Chern-Weil density, and with Ric_T = Lambda g + delta,
      4|Ric|^2 - R^2 = 4|delta|^2 - (tr delta)^2.  So the error should be QUADRATIC in
      the Einstein defect.  Measure the integral for degrees 6-16 and its scaling.
  (2) the charged ground states E = lambda(lambda+4), lambda = <b,m>, computed by
      Rayleigh-Ritz on the numerical metric: are they exact references that are
      FIRST-order sensitive to the metric?
  (6) how much do the harmonic forms move between metrics of degree 12, 14, 16?

Everything here is the paper's own pipeline: se_potential (harmonic_forms_dp2.py,
same b*, same samples, same seed) at several degrees; the Riem^2 integral of
eager_riem2_check.py; link_charged_spectrum on polygon_quadrature nodes
(charged_delta0_deterministic.py); the Wachspress space of r2b_stream_wachspress.py.

PRE-REGISTERED (fixed before running):
  (P1) the Riem^2 relative error falls with the held-out mean-square residual MSE with a
       log-log slope near 1 (0.7..1.3), i.e. quadratic in the residual itself -- the
       quadratic-defect argument.  A slope near 0.5 would refute it.
  (P2) the worst charged-anchor relative error over the eight sectors falls with a slope
       near 0.5 in MSE (0.35..0.7), i.e. linear in the residual -- first-order sensitive,
       until a floor set by the charged trial basis (degree 8).
  (P3) at fixed class, the forms on the degree-12 and degree-14 metrics differ from the
       degree-16 ones by an L^2-relative amount far below the Abreu-level metric error
       quoted in the paper (3.7e-4) -- i.e. the form error is metric-limited and the
       metric is accurate enough; and the two kernel energies stay at 1e-10 level.
       The class-fixed L^2 norms are protected (ASD harmonic: ||theta||^2 = -theta.theta),
       so they should agree to the energy level, not the metric level.

Usage: PYTHONPATH=. python experiments/dp2/dp2_metric_sensitivity.py
"""
import sys
import time
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
from scipy.optimize import minimize

jax.config.update("jax_enable_x64", True)
ROOT = Path(__file__).resolve().parents[2]
for p in (ROOT, ROOT / "experiments" / "dp2", ROOT / "experiments" / "dp3kt"):
    sys.path.insert(0, str(p))

from sugrasol.cone import dp2, minimize_reeb, vol_Y                       # noqa: E402
from sugrasol.laplacian import (charged_basis, chiral_lattice_points,      # noqa: E402
                                link_charged_spectrum, polygon_quadrature,
                                slice_potential)
from sugrasol.ypq import (cone_potential, gauge_fixed, loss_fn, ortho_psi,  # noqa: E402
                          residual_on_slice, sample_slice, slice_chart,
                          whiten_poly)
from eager_riem2_check import l5_average_riem2, no_riem2_dp2               # noqa: E402
from r2b_stream_wachspress import wachspress_space, design, hess_basis     # noqa: E402
from r2b_stream_admissible import solve, forms_from_hess, NGL_REF          # noqa: E402
from r2b_stream_potential import poly_quad                                 # noqa: E402

DEGS = (6, 8, 10, 12, 14, 16)
FORM_DEGS = (12, 14, 16)
D_FORM = 16            # the Wachspress degree the paper quotes for dP2
DEG_BASIS = 8          # charged trial basis (charged_delta0.py)


def fit(cone, b, deg):
    """se_potential of harmonic_forms_dp2.py, returning psi as well."""
    ch = slice_chart(cone, b)
    ss = sample_slice(jax.random.PRNGKey(1), ch, 3000, eps=2e-3)
    ss_te = sample_slice(jax.random.PRNGKey(7), ch, 3000, eps=2e-3)
    r0 = jax.vmap(lambda s: residual_on_slice(ch, lambda s: 0.0, s))(ss)
    powers, W = whiten_poly(deg, ss)
    nc = len(powers)

    def L(v, batch):
        psi = gauge_fixed(ortho_psi(v[:nc], powers, W), ch.anchors)
        return loss_fn(ch, psi, v[nc], batch)

    vg = jax.jit(jax.value_and_grad(lambda v: L(v, ss)))
    L_te = jax.jit(lambda v: L(v, ss_te))
    v0 = np.zeros(nc + 1)
    v0[nc] = -float(jnp.mean(r0))
    res = minimize(lambda v: (lambda l, g: (float(l), np.asarray(g)))(*vg(jnp.asarray(v))),
                   v0, jac=True, method="L-BFGS-B",
                   options=dict(maxiter=20000, ftol=1e-18, gtol=1e-16))
    held = float(L_te(jnp.asarray(res.x)))
    psi = gauge_fixed(ortho_psi(jnp.asarray(res.x[:nc]), powers, W), ch.anchors)
    c = float(res.x[nc])
    # deterministic rms of the MA residual on the polygon (same estimator family as the paper)
    qp, qw = polygon_quadrature(np.asarray(ch.verts_s), ngl=24)
    r = jax.vmap(lambda s: residual_on_slice(ch, psi, s))(jnp.asarray(qp)) + c
    rms_det = float(np.sqrt(np.sum(np.asarray(qw) * np.asarray(r) ** 2) / np.sum(qw)))
    return ch, psi, nc, float(res.fun), held, rms_det, int(res.nit)


def charged(ch, psi, cone, b, qp, qw, deg_basis=DEG_BASIS):
    G3d = cone_potential(ch, psi)
    out = []
    for lam, m in chiral_lattice_points(cone, b, 4.0):
        lam = float(lam)
        exact = lam * (lam + 4.0)
        bq = charged_basis(ch, m, deg_basis, qp)
        E = float(link_charged_spectrum(G3d, ch, m, bq, qp, level=0.5, weights=qw)[0])
        out.append((tuple(int(x) for x in m), lam, exact, E, abs(E / exact - 1)))
    return out


def fixed_class_forms(ch, u, B, nk):
    """Kernel of the SD energy in the Wachspress space, re-expressed so that the
    class coordinates (the first nk coefficients = vertex data mod affine) are the
    identity.  Returns energies, fixed-class coefficient matrix, nodes, weights."""
    X, Xs, smp, _ = design(ch, u, B, NGL_REF)
    lam, coef, r = solve(X, Xs)
    K = coef[:, :nk]                       # kernel vectors in the trial basis
    T = np.linalg.inv(K[:nk, :])           # class block -> identity
    cfix = K @ T
    # L^2 norms of the fixed-class forms on this metric (denominator design)
    Xf, Xsf, _, _ = design(ch, u, B, NGL_REF, coef=cfix)
    norms = np.sum(Xf ** 2, 0)
    sd = np.sum(Xsf ** 2, 0) / norms
    return lam[:nk + 1], cfix, norms, sd, smp


def main():
    t0 = time.time()
    cone = dp2()
    b = minimize_reeb(cone, jnp.array([0.0, 0.33]), steps=8000, lr=2e-3)
    vol = float(vol_Y(cone, b))
    target = no_riem2_dp2()
    print("=" * 96)
    print("[dP2 metric sensitivity] dP2 at b*: metric-error scaling of the checks")
    print(f"  b* = {tuple(np.round(np.array(b), 10))}   Riem^2 target (closed form) {target:.10f}")
    print("=" * 96, flush=True)

    rows = {}
    for deg in DEGS:
        ch, psi, nc, tr, held, rms, nit = fit(cone, b, deg)
        u = slice_potential(ch, psi)
        avg, _ = l5_average_riem2(ch, u, ngl=24)
        riem = avg * vol
        rel_riem = abs(riem / target - 1)
        qp, qw = polygon_quadrature(np.asarray(ch.verts_s), ngl=32)
        qp = jnp.asarray(np.asarray(qp)); qw = np.asarray(qw)
        ch_out = charged(ch, psi, cone, b, qp, qw)
        worst = max(r[-1] for r in ch_out); med = float(np.median([r[-1] for r in ch_out]))
        rows[deg] = dict(ch=ch, psi=psi, u=u, nc=nc, held=held, rms=rms, riem=riem,
                         rel_riem=rel_riem, charged=ch_out, worst=worst, med=med, nit=nit)
        print(f"\n  deg {deg:>2} ({nc:>3} params, {nit:>5} it): train {tr:.2e}  held-out MSE "
              f"{held:.2e}  det. rms {rms:.2e}", flush=True)
        print(f"     int Riem^2 = {riem:.10f}   rel. error {rel_riem:.2e}")
        print(f"     charged anchors (8 sectors): worst {worst:.2e}  median {med:.2e}", flush=True)

    # ---------- point 1 and 2 summary: log-log slopes against held-out MSE
    d = np.array(DEGS, float)
    mse = np.array([rows[k]["held"] for k in DEGS])
    er = np.array([rows[k]["rel_riem"] for k in DEGS])
    ec = np.array([rows[k]["worst"] for k in DEGS])
    print("\n" + "-" * 96)
    print(f"  {'deg':>4} {'held MSE':>10} {'det rms':>10} | {'Riem^2 rel':>11} | "
          f"{'charged worst':>13} {'charged med':>12}")
    for k in DEGS:
        R = rows[k]
        print(f"  {k:>4} {R['held']:>10.2e} {R['rms']:>10.2e} | {R['rel_riem']:>11.2e} | "
              f"{R['worst']:>13.2e} {R['med']:>12.2e}")
    sl_r = np.polyfit(np.log(mse), np.log(er), 1)[0]
    # charged slope on the part above the basis floor: use the four lowest degrees
    sl_c = np.polyfit(np.log(mse[:4]), np.log(ec[:4]), 1)[0]
    print(f"\n  log-log slope vs held-out MSE:  Riem^2 {sl_r:.2f}   charged (deg 6-12) {sl_c:.2f}")
    p1 = 0.7 <= sl_r <= 1.3
    p2 = 0.35 <= sl_c <= 0.7
    print(f"  (P1) Riem^2 quadratic in the residual (slope 0.7..1.3): {'PASS' if p1 else 'FAIL'}")
    print(f"  (P2) charged anchors linear in the residual (slope 0.35..0.7): {'PASS' if p2 else 'FAIL'}")

    print("\n  per-sector charged errors at degree 14 (the paper's metric):")
    for m, lam, ex, E, rel in rows[14]["charged"]:
        print(f"     m = {str(m):>14}  lambda = {lam:.8f}  exact {ex:.8f}  RR {E:.8f}  rel {rel:.2e}")
    # basis floor at degree 14
    ch14 = rows[14]["ch"]
    qp, qw = polygon_quadrature(np.asarray(ch14.verts_s), ngl=32)
    qp = jnp.asarray(np.asarray(qp)); qw = np.asarray(qw)
    for db in (6, 10):
        o = charged(ch14, rows[14]["psi"], cone, b, qp, qw, deg_basis=db)
        print(f"     charged basis degree {db}: worst {max(r[-1] for r in o):.2e}")

    # ---------- point 6: forms at fixed class on metrics of degree 12, 14, 16
    print("\n" + "-" * 96)
    print(f"  harmonic forms, Wachspress D = {D_FORM}, ngl = {NGL_REF}, class fixed by vertex data")
    nk = 2
    B, Kdim, _ = wachspress_space(np.asarray(rows[16]["ch"].verts_s), D_FORM)
    res6 = {}
    for k in FORM_DEGS:
        R = rows[k]
        lam, cfix, norms, sd, smp = fixed_class_forms(R["ch"], R["u"], B, nk)
        res6[k] = (cfix, smp)
        print(f"  metric deg {k}: kernel energies {lam[0]:.2e} {lam[1]:.2e} | next {lam[2]:.3f}"
              f"   fixed-class L2 norms {norms[0]:.10e} {norms[1]:.10e}"
              f"   SD energy {sd[0]:.2e} {sd[1]:.2e}", flush=True)
        res6[k] = (cfix, smp, norms)
    # pointwise comparison on the same nodes (same chart: b and samples are identical)
    smp, wt = poly_quad(rows[16]["ch"], NGL_REF)
    wt = np.asarray(wt) / np.sum(wt)
    H = hess_basis(B, smp)                                     # (n,K,2,2)
    A = {k: forms_from_hess(np.einsum("nkij,km->nmij", H, res6[k][0]))[0] for k in FORM_DEGS}
    ref = A[16]
    nref = np.sqrt(np.einsum("n,nmij,nmij->m", wt, ref, ref))
    for k in (12, 14):
        dA = A[k] - ref
        rel = np.sqrt(np.einsum("n,nmij,nmij->m", wt, dA, dA)) / nref
        rn = np.abs(res6[k][2] / res6[16][2] - 1)
        print(f"  deg {k} vs deg 16:  coefficient-level L2 rel. difference of the fixed-class "
              f"forms {rel[0]:.2e} {rel[1]:.2e}   L2 norms {rn[0]:.2e} {rn[1]:.2e}")
    print(f"\n  ({time.time() - t0:.0f} s)")


if __name__ == "__main__":
    main()
