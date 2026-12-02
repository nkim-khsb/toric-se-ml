"""Machine-readable dP2 data: the Sasaki-Einstein potential at b* and the integral basis
of primitive harmonic basic (1,1)-forms.

Writes, next to this file,
  dp2_se_deg14_bstar.npz          the degree-14 slice potential at the closed-form b*
                                  (the metric of table 9 of the revised manuscript):
                                  b, powers, W, coeffs, c, train and held-out residual;
  dp2_forms_integral_basis.npz    the two forms theta_hat_1, theta_hat_2 whose periods over
                                  the lens-space 3-cycles are integers (units (2 pi)^2):
                                  Wachspress degree D, coefficient vectors in that basis,
                                  vertex values of the stream functions, period table over
                                  the primitive cycles, self-dual energies, L2 norms;
  dp2_forms_integral_basis.json   the same vertex values and periods, human-readable.

Basis convention.  The integral lattice is the dual of the lattice spanned by the
primitive lens-space cycles (L_ab divided by the index k of the sublattice spanned by
v_a, v_b).  Its basis is fixed by the lattice involution of the pentagon (vertex
permutation [3,2,1,0,4]): theta_hat_1 is the primitive even class and theta_hat_1 +
2 theta_hat_2 the primitive odd class; the involution acts as theta_hat_1 -> theta_hat_1,
theta_hat_2 -> -theta_hat_1 - theta_hat_2.  The parity basis therefore spans an index-2
sublattice of the flux lattice.

Reconstruction (no retraining):
  psi, chart, meta = load_dp2_metric()            # slice potential psi(s), SliceChart
  chi1, chi2, meta = load_dp2_forms()             # stream functions chi(s)
  theta = A_ij ds_i ^ nu_j,  A = Hess(chi) [[0,-1],[1,0]]   (manuscript eq. thetaA/streampot)

Usage: PYTHONPATH=. python experiments/dp2/dp2_release_data.py
"""
import itertools
import json
import sys
from math import gcd
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
from scipy.optimize import minimize

jax.config.update("jax_enable_x64", True)
HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
for p in (ROOT, HERE, ROOT / "experiments" / "dp3kt"):
    sys.path.insert(0, str(p))

from sugrasol.cone import dp2                                          # noqa: E402
from sugrasol.ypq import (gauge_fixed, loss_fn, ortho_psi,             # noqa: E402
                          residual_on_slice, sample_slice, slice_chart,
                          whiten_poly)

B_STAR = np.array([3.0, 0.0, 3.0 * (19.0 - 3.0 * np.sqrt(33.0)) / 16.0])
DEG = 14
D_FORM = 16
NPZ_METRIC = HERE / "dp2_se_deg14_bstar.npz"
NPZ_FORMS = HERE / "dp2_forms_integral_basis.npz"
JSON_FORMS = HERE / "dp2_forms_integral_basis.json"


# ------------------------------------------------------------------ loaders
def load_dp2_metric(path=NPZ_METRIC):
    """(psi, chart, meta): the persisted degree-14 dP2 slice potential at b*."""
    dat = np.load(path)
    chart = slice_chart(dp2(), jnp.asarray(dat["b"]))
    powers = [tuple(int(a) for a in row) for row in dat["powers"]]
    psi = gauge_fixed(ortho_psi(jnp.asarray(dat["coeffs"]), powers, jnp.asarray(dat["W"])),
                      chart.anchors)
    return psi, chart, dat


def load_dp2_forms(path=NPZ_FORMS):
    """(chi_1, chi_2, meta): stream functions of theta_hat_1, theta_hat_2."""
    from r2b_stream_wachspress import wachspress_space
    dat = np.load(path)
    _, chart, _ = load_dp2_metric()
    B, _, _ = wachspress_space(np.asarray(chart.verts_s), int(dat["D"]))
    C = jnp.asarray(dat["coef"])
    chis = [(lambda s, c=C[:, k]: jnp.dot(B(s), c)) for k in range(C.shape[1])]
    return chis[0], chis[1], dat


# ------------------------------------------------------------------ build
def fit_metric():
    cone = dp2()
    ch = slice_chart(cone, jnp.asarray(B_STAR))
    ss = sample_slice(jax.random.PRNGKey(1), ch, 3000, eps=2e-3)
    ss_te = sample_slice(jax.random.PRNGKey(7), ch, 3000, eps=2e-3)
    r0 = jax.vmap(lambda s: residual_on_slice(ch, lambda s: 0.0, s))(ss)
    powers, W = whiten_poly(DEG, ss)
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
    np.savez(NPZ_METRIC, b=B_STAR, powers=np.array(powers), W=np.asarray(W),
             coeffs=np.asarray(res.x[:nc]), c=float(res.x[nc]), degree=DEG,
             train=float(res.fun), held=held)
    print(f"  metric: degree {DEG}, {nc} parameters, train {res.fun:.3e}, held-out {held:.3e}")
    return held


def build_forms():
    from r2b_stream_wachspress import wachspress_space, design
    from r2b_stream_admissible import solve, NGL_REF
    from r2b_three_cycle_periods import (geometry, nonadjacent, functional, class_coords,
                                         lattice_basis)
    from sugrasol.laplacian import slice_potential

    psi, ch, _ = load_dp2_metric()
    u = slice_potential(ch, psi)
    V = np.asarray(ch.verts_s)
    d, nk = len(V), 2
    B, K, rho = wachspress_space(V, D_FORM)
    X, Xs, smp, _ = design(ch, u, B, NGL_REF)
    lam, coef, r = solve(X, Xs)
    kern = coef[:, :nk]

    # three-cycle lattice and the dual (integral) classes, as vertex values
    geo = geometry(ch)
    vn = np.asarray(ch.cone.normals).astype(int)
    pairs = nonadjacent(geo[4])
    Wf = np.array([functional(geo, a, b) for a, b in pairs])
    index = []
    for a, b in pairs:
        M = np.array([vn[a], vn[b]])
        g = 0
        for c in itertools.combinations(range(3), 2):
            g = gcd(g, abs(int(round(np.linalg.det(M[:, list(c)])))))
        index.append(g)
    Wprim = Wf / np.array(index)[:, None]          # primitive cycles L_ab / k
    Nc = class_coords(V)
    G, comb = lattice_basis(Wprim @ Nc, pairs, nk)
    Cdual = np.linalg.inv(G)                       # class coords with periods delta_ik
    vv_target = Nc @ Cdual                         # (d, 2) vertex values mod affine

    # kernel combinations with those vertex values (bubble part vanishes at vertices)
    vv_kern = np.array([[float(jnp.dot(B(jnp.asarray(v)), jnp.asarray(kern[:, k]))) for k in range(nk)]
                        for v in V])               # (d, 2)
    Aff = np.column_stack([np.ones(d), V])
    P = np.eye(d) - Aff @ np.linalg.pinv(Aff)      # projector onto vertex data mod affine
    mix, *_ = np.linalg.lstsq(P @ vv_kern, P @ vv_target, rcond=None)
    cfix = kern @ mix                              # (K, 2)
    vv = np.array([[float(jnp.dot(B(jnp.asarray(v)), jnp.asarray(cfix[:, k]))) for k in range(nk)]
                   for v in V])
    fitres = np.max(np.abs(P @ vv - P @ vv_target)) / np.max(np.abs(P @ vv_target))
    periods = Wprim @ vv                           # (pairs, 2), units (2 pi)^2
    Xf, Xsf, _, _ = design(ch, u, B, NGL_REF, coef=cfix)
    norms = np.sum(Xf ** 2, 0)
    sd = np.sum(Xsf ** 2, 0) / norms
    print(f"  forms: kernel energies {lam[0]:.2e} {lam[1]:.2e}; class fit {fitres:.1e}")
    print(f"  periods over the primitive cycles (units (2 pi)^2):")
    for (a, b), k, row in zip(pairs, index, periods):
        print(f"     L{a}{b}{'/' + str(k) if k > 1 else '  '}: {np.round(row, 10)}")
    print(f"  max distance from integers {np.max(np.abs(periods - np.rint(periods))):.1e}")
    print(f"  SD energies {sd[0]:.3e} {sd[1]:.3e}; L2 norms {norms[0]:.10e} {norms[1]:.10e}")
    np.savez(NPZ_FORMS, D=D_FORM, coef=cfix, vertex_values=vv, verts_s=V,
             pairs=np.array(pairs), index=np.array(index), periods=periods,
             basis_cycles=comb, sd_energy=sd, l2_norm=norms, kernel_energies=lam[:3])
    JSON_FORMS.write_text(json.dumps({
        "manifold": "link of the cone over dP2 at b* = (3, 0, 3(19-3 sqrt 33)/16)",
        "convention": "theta = A_ij ds_i ^ nu_j, A = Hess(chi) [[0,-1],[1,0]]; periods of "
                      "eta ^ theta over lens spaces L_ab, in units of (2 pi)^2; L_ab/k is the "
                      "primitive cycle when v_a, v_b span an index-k sublattice",
        "vertex_s": V.tolist(),
        "chi_vertex_values": {"theta_hat_1": vv[:, 0].tolist(), "theta_hat_2": vv[:, 1].tolist()},
        "periods": {f"L{a}{b}" + (f"/{k}" if k > 1 else ""): [float(x) for x in row]
                    for (a, b), k, row in zip(pairs, index, periods)},
        "basis": "theta_hat_1 = primitive even class under the lattice involution; "
                 "theta_hat_1 + 2 theta_hat_2 = primitive odd class",
        "self_dual_energy": sd.tolist(), "l2_norm": norms.tolist(),
    }, indent=2))
    return periods


if __name__ == "__main__":
    print("== dP2 release data ==", flush=True)
    fit_metric()
    build_forms()
    print(f"  wrote {NPZ_METRIC.name}, {NPZ_FORMS.name}, {JSON_FORMS.name}")
