"""dP2 link at b*: torus Killing potentials as an exact, metric-sensitive anchor.

On a Sasaki-Einstein link (Ric = 4g), the contact potential <X, y> of a Killing
vector X of the torus is an eigenfunction of the scalar Laplacian with
eigenvalue 12 (on S^5 these are the traceless |z_i|^2 combinations, homogeneous
degree-2 harmonics, E = 2(2+4)).  On the link at <b,y> = 1/2 the Reeb
direction gives a constant, so the two remaining directions give a doubly
degenerate level E = 12, and the trial functions affine in s contain them
exactly.  Unlike the charged chiral anchors (E = lambda(lambda+4) for every psi,
the holomorphic monomials being harmonic on every Kaehler cone with Reeb b),
this level is 12 only on the Einstein metric: Guillemin (psi = 0) at the same b
is the control.

Pre-registered before running (2026-12-09):
  (K1) on the degree-14 fit the two lowest nonzero m = 0 eigenvalues are 12 to
       <= 1e-5 relative;
  (K2) on Guillemin at the same b* they depart from 12 by >= 1e-2 relative;
  (K3) over degrees 6..14 the departure decreases as the fit residual decreases.

Usage: PYTHONPATH=.:experiments/dp2:experiments/dp3kt python experiments/dp2/dp2_killing_potentials.py
"""
import sys
import time
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

jax.config.update("jax_enable_x64", True)
ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "experiments/dp2"), str(ROOT / "experiments/dp3kt")]

from sugrasol.cone import dp2, minimize_reeb                              # noqa: E402
from sugrasol.laplacian import (charged_basis, link_charged_spectrum,     # noqa: E402
                                polygon_quadrature)
from sugrasol.ypq import cone_potential, slice_chart                      # noqa: E402
from dp2_metric_sensitivity import fit                                        # noqa: E402

DEGS = (6, 8, 10, 12, 14)
DEG_BASIS = 10


def killing_level(ch, psi, qp, qw):
    G3d = cone_potential(ch, psi)
    bq = charged_basis(ch, (0, 0, 0), DEG_BASIS, qp)
    E = np.asarray(link_charged_spectrum(G3d, ch, (0, 0, 0), bq, qp, level=0.5, weights=qw))
    nz = E[E > 1e-6]
    return E[0], nz[:4]


def main():
    t0 = time.time()
    cone = dp2()
    b = minimize_reeb(cone, jnp.array([0.0, 0.33]), steps=8000, lr=2e-3)
    ch0 = slice_chart(cone, b)
    qp, qw = polygon_quadrature(np.asarray(ch0.verts_s), ngl=32)
    qp = jnp.asarray(np.asarray(qp)); qw = np.asarray(qw)
    print(f"b* = {tuple(np.round(np.array(b), 10))}   m = 0 basis degree {DEG_BASIS}, ngl 32")

    zero, low = killing_level(ch0, lambda s: 0.0, qp, qw)
    dev_g = np.abs(low[:2] / 12 - 1)
    print(f"\nGuillemin psi=0 : zero mode {zero:.1e}  lowest {np.array2string(low, precision=6)}"
          f"  |E/12-1| {dev_g[0]:.2e}, {dev_g[1]:.2e}")

    devs = {}
    for deg in DEGS:
        ch, psi, nc, tr, held, rms, nit = fit(cone, b, deg)
        zero, low = killing_level(ch, psi, qp, qw)
        d = np.abs(low[:2] / 12 - 1)
        devs[deg] = (held, rms, d)
        print(f"deg {deg:>2}: held-out MSE {held:.2e}  rms(det) {rms:.2e}  zero {zero:.1e}  "
              f"lowest {np.array2string(low, precision=8)}  |E/12-1| {d[0]:.2e}, {d[1]:.2e}",
              flush=True)

    fails = []
    if max(devs[14][2]) > 1e-5:
        fails.append(f"(K1) deg 14 departure {max(devs[14][2]):.2e} > 1e-5")
    if min(dev_g) < 1e-2:
        fails.append(f"(K2) Guillemin departure {min(dev_g):.2e} < 1e-2")
    seq = [max(devs[d][2]) for d in DEGS]
    if any(seq[i + 1] > seq[i] for i in range(len(seq) - 1)):
        fails.append(f"(K3) departure not decreasing: {['%.1e' % x for x in seq]}")
    print(f"\nFAILURES: {fails if fails else 'none'}   ({time.time() - t0:.0f} s)")


if __name__ == "__main__":
    main()
