"""Is the Riem^2 error EXACTLY the quadratic form in the Einstein defect?

The argument: on the transverse Kahler surface
|Riem|^2 - 4|Ric|^2 + R^2 is the basic c_2 Chern-Weil density, O'Neill adds only
R_T-terms (fixed by the Kahler class, i.e. by b) and constants, and with
Ric_T = Lambda g + delta,  4|Ric|^2 - R^2 = 4|delta|^2 - (tr delta)^2.

On the cone C(Y) = dr^2 + r^2 g_Y with Ric_Y = 4 g_Y + delta_Y, the cone Ricci tensor is
Ric_cone = Ric_Y - 4 g_Y = delta_Y on the link directions and zero radially, so at r = 1
|Ric_cone|^2 = |delta|^2 and R_cone = tr delta.  If the argument is right, then with
NO fitted constant

    Delta I  :=  int_Y Riem^2 (numerical metric)  -  closed form
             =   J  :=  int_Y ( 4 |Ric_cone|^2 - R_cone^2 ) dvol_Y        (r = 1)

for every degree, provided the closed form is correct (Nakayama-Okazaki,
arXiv:2603.17452, appendix B outline an argument for toric links that are smooth
manifolds, at any Reeb vector; the dP2 link is smooth and b* is irregular).  Two outcomes are
read off the same table:
  * Delta I / J = 1  confirms the argument: the deviation of the integral measures delta^2;
  * Delta I - J  is the deviation from the closed form with the leading metric error
    removed, which can be far below Delta I itself.

PRE-REGISTERED (fixed before running):
  (Q1) Delta I / J = 1 within 5% at every degree 6..12, where |Delta I| is well above
       the evaluation floor (quadrature/autodiff ~1e-10 relative, eager_riem2_check.py).
  (Q2) |Delta I - J| / closed form  is smaller than |Delta I| / closed form at degrees
       12-16 by at least a factor 10.
  (Q0, added after the first ladder run, before this one): with the closed-form b* the
       ~1.9e-9 floor seen at degrees 14-16 with the gradient-descent b* disappears.
       First run (gradient-descent b*): Delta I / I = 3.4e-5, 1.8e-6, 9.0e-8, 6.2e-9,
       2.1e-9, 1.9e-9 at degrees 6..16.
  If (Q1) fails by a constant factor, the normalization of the identity (O'Neill
  constants) is what is wrong -- report the factor, do not tune it away.

Usage: PYTHONPATH=. python experiments/dp2/dp2_riem2_identity.py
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

from sugrasol.cone import dp2, minimize_reeb, vol_Y                  # noqa: E402
from sugrasol.curvature import invariants, ricci, toric_metric        # noqa: E402
from sugrasol.laplacian import polygon_quadrature, slice_potential   # noqa: E402
from sugrasol.ypq import t_of_s                                       # noqa: E402
from eager_riem2_check import cone_potential_from_u, no_riem2_dp2    # noqa: E402
from dp2_metric_sensitivity import fit                                    # noqa: E402

DEGS = (6, 8, 10, 12, 14, 16)


def pointwise(chart, u, s):
    G6 = cone_potential_from_u(chart, u)
    g6 = toric_metric(G6, 3)
    y = t_of_s(chart, s) / 2.0                     # l_b = 1/2 <=> r = 1
    x = jnp.concatenate([y, jnp.zeros(3)])
    riem2, _ = invariants(g6, x)
    g = g6(x)
    gi = jnp.linalg.inv(g)
    Ric = ricci(g6, x)
    ric2 = jnp.einsum("ab,cd,ac,bd->", gi, gi, Ric, Ric)
    R = jnp.einsum("ab,ab->", gi, Ric)
    return riem2 + 40.0, 4.0 * ric2 - R ** 2, ric2


def main():
    t0 = time.time()
    cone = dp2()
    # the CLOSED-FORM Reeb vector (paper eq. for b*_3 = R(X_52) of BBC): the gradient-descent
    # b* of se_potential is off by ~1e-8, which the Riem^2 integral sees at first order
    # (the volume does not: it is stationary at b*).
    b = jnp.array([3.0, 0.0, 3.0 * (19.0 - 3.0 * np.sqrt(33.0)) / 16.0])
    b_gd = minimize_reeb(cone, jnp.array([0.0, 0.33]), steps=8000, lr=2e-3)
    print(f"  b* closed form {np.array(b)}   gradient descent {np.array(b_gd)}   "
          f"diff {np.array(b_gd - b)}")
    vol = float(vol_Y(cone, b))
    target = no_riem2_dp2()
    print("=" * 100)
    print("[dP2 Riem^2 identity] Delta I = int Riem^2 - closed form  vs  J = int (4|Ric_cone|^2 - R_cone^2)")
    print("=" * 100)
    print(f"  {'deg':>4} {'held MSE':>10} | {'Delta I / I':>12} {'J / I':>12} {'DI/J':>8} | "
          f"{'(DI-J)/I':>11} | {'rms |Ric|':>10}", flush=True)
    out = []
    for deg in DEGS:
        ch, psi, nc, tr, held, rms, nit = fit(cone, b, deg)
        u = slice_potential(ch, psi)
        nodes, w = polygon_quadrature(ch.verts_s, ngl=24)
        r2, q, ric2 = jax.vmap(lambda s: pointwise(ch, u, s))(nodes)
        w = np.asarray(w); A = w.sum()
        I = float(np.dot(w, np.asarray(r2)) / A) * vol
        J = float(np.dot(w, np.asarray(q)) / A) * vol
        rr = float(np.sqrt(np.dot(w, np.asarray(ric2)) / A))
        dI = I - target
        out.append((deg, held, dI / target, J / target, dI / J if J != 0 else np.nan,
                    (dI - J) / target))
        print(f"  {deg:>4} {held:>10.2e} | {dI/target:>12.3e} {J/target:>12.3e} "
              f"{dI/J:>8.4f} | {(dI - J)/target:>11.2e} | {rr:>10.2e}", flush=True)
    q1 = all(abs(o[4] - 1) < 0.05 for o in out if o[0] <= 12)
    q2 = all(abs(o[5]) * 10 < abs(o[2]) for o in out if o[0] >= 12)
    print(f"\n  (Q1) Delta I / J = 1 within 5% at degrees 6..12: {'PASS' if q1 else 'FAIL'}")
    print(f"  (Q2) Delta I - J at least 10x below Delta I at degrees 12..16: {'PASS' if q2 else 'FAIL'}")
    print(f"  ({time.time() - t0:.0f} s)")


if __name__ == "__main__":
    main()
