"""L^{1,5,2}: the learned toric potential against the closed-form cohomogeneity-two metric.

Target.  The Sasaki-Einstein metric L^{p,q,r} of Cvetic-Lu-Page-Pope (hep-th/0504225,
eqs. (2)-(13) of the PRL; long version hep-th/0505223), at (p,q,r) = (1,5,2), s = p+q-r = 4.
Labels.  CLPP define L^{p,q,r} by the relation  p l_1 + q l_2 + r d_phi + s d_psi = 0  among
the four normalized Killing vectors that vanish on the boundary.  Martelli-Sparks
(hep-th/0505027) and Franco-Hanany-Martelli-Sparks-Vegh-Wecht (hep-th/0505211, eq. (3.1):
GLSM charges (a,-c,b,-d)) write the same space as L^{a,b,c} with (a,b,c,d) = (p,q,r,s);
Butti-Forcella-Zaffaroni (hep-th/0505220) as L^{p,q,r} or (p,q,r,s); Benvenuti-Kruczenski
(hep-th/0505206) as L^{p,q|r}, charges (p,q;-r,-p-q+r).  The quotient C^4 // (a,b,-c,-d)
is unchanged under a<->b and c<->d, so L^{1,5,2} = L^{1,5|4} = (1,5,2,4) in all five.
Step (L0) below re-derives the GLSM charges from the CLPP Killing vectors rather than
assuming this.

Chain (each step uses only the previous ones):
  (L0) solve CLPP's regularity conditions for alpha, beta, x1, x2 (mu = 1); the lattice of
       2pi-periodic Killing vectors, its facet normals and their linear relation; a GL(3,Z)
       change of basis to the Calabi-Yau gauge v_a = (1, w_a); the Reeb vector d_tau in it.
  (L1) the Reeb vector against MSY volume minimization on that toric data; the volume
       against CLPP's formula and Butti-Forcella-Zaffaroni's table (Vol 5.7248, a 1.35403);
       the four facet R-charges pi vol(Sigma_a) / (3 vol Y) against their a-maximization.
  (L2) the exact angular Gram matrix of the closed-form metric, mapped to our lattice and
       moment coordinates, against the inverse Hessian of a Guillemin potential with
       psi = 0 (sensitivity control: must differ at O(1e-2) or more).
  (L3) polynomial fits of degree 8-16 at the exact Reeb vector, no symmetry; pointwise
       relative metric error on a Gauss grid in (x, theta) covering the whole polygon.

PRE-REGISTERED (fixed before running):
  (G0) the relation among the lattice normals has coefficients +-(1,5,2,4) up to order and
       sign, CY gauge exists, and the Reeb vector has first component 3 to 1e-12.
  (G1) |b_volmin - b_exact| < 1e-8; vol agrees with CLPP's formula to 1e-12 and with BFZ's
       printed Vol and a to their printed digits; the facet R-charges agree with BFZ's four
       printed R-charges (as a multiset) to their printed digits.
  (G2) the psi = 0 control has rms relative metric error > 1e-2.
  (G3) the rms relative metric error decreases with degree from 8 to 14, and at degree 14
       it is below 1e-5.

Usage: PYTHONPATH=. python experiments/lpqr/lpqr_closed_form_check.py
"""
import itertools
import time

import jax
import jax.numpy as jnp
import mpmath as mp
import numpy as np
from scipy.optimize import minimize, fsolve

from sugrasol.cone import MomentCone, vol_Y, vol_sigma
from sugrasol.ypq import (cone_potential, gauge_fixed, loss_fn, ortho_psi,
                          residual_on_slice, sample_slice, slice_chart, whiten_poly)

jax.config.update("jax_enable_x64", True)
mp.mp.dps = 40

P, Q, R = 1, 5, 2
S = P + Q - R
BFZ = dict(vol=5.7248, a=1.35403, R=(0.632216, 0.593238, 0.286325, 0.48822))  # 0505220 table, row (1,5,2,4)


# ----------------------------------------------------------------- (L0) CLPP geometry
def clpp_coeffs(x, al, be):
    c = (al - x) * (be - x) / (2 * (al + be) * x - al * be - 3 * x**2)
    return al * c / (x - al), be * c / (x - be), c            # a_i, b_i, c_i  (CLPP (abci))


def clpp_solve():
    """alpha = 1 (scale fixed), mu = x1 (1-x1)(beta-x1); unknowns beta, x1, x2."""
    def eqs(v, mod=np):
        be, x1, x2 = v
        al = 1
        mu = x1 * (al - x1) * (be - x1)
        a1, b1, c1 = clpp_coeffs(x1, al, be)
        a2, b2, c2 = clpp_coeffs(x2, al, be)
        return [x2 * (al - x2) * (be - x2) - mu, P * c1 + Q * c2, P * a1 + Q * a2 + R]

    sols = []
    for be0, x10, x20 in itertools.product(np.linspace(0.3, 4, 12), np.linspace(0.02, 0.9, 10),
                                           np.linspace(0.05, 0.98, 10)):
        if x20 <= x10:
            continue
        v, info, ier, _ = fsolve(eqs, [be0, x10, x20], full_output=True, xtol=1e-14)
        if ier != 1 or np.max(np.abs(eqs(v))) > 1e-10:
            continue
        be, x1, x2 = v
        roots = np.sort(np.roots([1, -(1 + be), be, -x1 * (1 - x1) * (be - x1)]).real)
        ok = (0 <= x1 < x2 <= min(1, be)) and abs(roots[0] - x1) < 1e-8 and abs(roots[1] - x2) < 1e-8
        if ok and not any(np.allclose(v, u, atol=1e-8) for u in sols):
            sols.append(v)
    assert len(sols) == 1, f"expected one admissible CLPP solution, got {sols}"
    be, x1, x2 = sols[0]
    f = lambda B, X1, X2: eqs([B, X1, X2], mp)                 # noqa: E731
    sol = mp.findroot(lambda B, X1, X2: f(B, X1, X2), (mp.mpf(be), mp.mpf(x1), mp.mpf(x2)))
    be, x1, x2 = (float(z) for z in sol)
    return dict(al=1.0, be=be, x1=x1, x2=x2, mu=x1 * (1 - x1) * (be - x1))


def killing(geo):
    """Components (d_tau, d_phi, d_psi) of the four normalized degenerating Killing vectors."""
    al, be = geo["al"], geo["be"]
    out = {}
    for i, x in ((1, geo["x1"]), (2, geo["x2"])):
        a, b, c = clpp_coeffs(x, al, be)
        out[f"l{i}"] = np.array([c, a, b])
    out["dphi"] = np.array([0.0, 1.0, 0.0])
    out["dpsi"] = np.array([0.0, 0.0, 1.0])
    return out


def sigma_eta(geo, x, th):
    """eta = d tau + sigma: components (1, sigma_phi, sigma_psi)."""
    al, be = geo["al"], geo["be"]
    return np.array([1.0, (al - x) * np.sin(th)**2 / al, (be - x) * np.cos(th)**2 / be])


def exact_gram(geo, x, th):
    """Angular Gram matrix g(d_i, d_j), i in (tau, phi, psi), of CLPP's 5d metric (lambda = 1)."""
    al, be, mu = geo["al"], geo["be"], geo["mu"]
    s2, c2 = np.sin(th)**2, np.cos(th)**2
    Dx = x * (al - x) * (be - x) - mu
    Dt = al * c2 + be * s2
    rho2 = Dt - x
    e = sigma_eta(geo, x, th)
    w1 = np.array([0.0, s2 / al, c2 / be])
    w2 = np.array([0.0, (al - x) / al, -(be - x) / be])
    return np.outer(e, e) + Dx / rho2 * np.outer(w1, w1) + Dt * s2 * c2 / rho2 * np.outer(w2, w2)


def lattice_and_gauge(geo):
    """Lattice basis E = (l2, dphi, dpsi) [p = 1 makes l1 an integer combination];
    signed inward normals; GL(3,Z) to the CY gauge; Reeb vector there."""
    K = killing(geo)
    E = np.column_stack([K["l2"], K["dphi"], K["dpsi"]])       # tau-phi-psi components
    Ei = np.linalg.inv(E)
    names = ["l1", "dphi", "l2", "dpsi"]                       # cyclic order around the rectangle
    w = {n: Ei @ K[n] for n in names}
    for n in names:
        assert np.allclose(w[n], np.rint(w[n]), atol=1e-9), (n, w[n])
        w[n] = np.rint(w[n]).astype(int)
    # orientation: moment <y, V> = eta(V)/2 at r = 1 must be >= 0 inside
    xm, thm = 0.5 * (geo["x1"] + geo["x2"]), np.pi / 4
    e = sigma_eta(geo, xm, thm)
    sign = {n: int(np.sign(e @ K[n])) for n in names}
    v = np.array([sign[n] * w[n] for n in names])               # inward normals, lattice coords
    # linear relation among normals
    _, _, Vt = np.linalg.svd(v.T.astype(float))
    rel = Vt[-1] / np.min(np.abs(Vt[-1]))
    rel = np.rint(rel).astype(int)
    assert np.all(rel @ v == 0)
    # CY gauge: integer m with <m, v_a> = 1 for all a, completed to a unimodular U
    m, *_ = np.linalg.lstsq(v.astype(float), np.ones(4), rcond=None)
    assert np.allclose(m, np.rint(m), atol=1e-9) and np.allclose(v @ np.rint(m), 1)
    m = np.rint(m).astype(int)
    U = None
    for cand in itertools.product(range(-3, 4), repeat=6):
        M = np.array([m, cand[:3], cand[3:]])
        if round(abs(np.linalg.det(M))) == 1:
            U = M
            break
    vp = (U @ v.T).T
    # reduce the remaining GL(2,Z) x Z^2 freedom (fixing the CY coordinate) so that the slice
    # polygon is not sheared; the residual is invariant under it, the sampling margin is not
    best = None
    for A in itertools.product(range(-6, 7), repeat=4):
        A = np.array(A).reshape(2, 2)
        if round(abs(np.linalg.det(A))) != 1:
            continue
        w2 = vp[:, 1:] @ A.T
        c = -np.rint(w2.mean(0)).astype(int)
        spread = np.abs(w2 + c).max()
        if best is None or spread < best[0]:
            best = (spread, A, c)
    _, A, c = best
    U2 = np.eye(3, dtype=int)
    U2[1:, 1:] = A
    U2[1:, 0] = c
    U = U2 @ U
    vp = (U @ v.T).T
    b_lat = Ei @ np.array([1.0, 0.0, 0.0])                       # d_tau in lattice coords
    bp = U @ b_lat
    return dict(E=E, U=U, names=names, sign=sign, v_lat=v, rel=rel, normals=vp, b=bp)


def y_of(geo, lat, x, th):
    """Our moment coordinates at r = 1: <y, w> = eta(E w)/2 for lattice vectors w."""
    yE = 0.5 * lat["E"].T @ sigma_eta(geo, x, th)
    return np.linalg.solve(lat["U"].T, yE)


def gram_ours(geo, lat, x, th):
    G = exact_gram(geo, x, th)
    GE = lat["E"].T @ G @ lat["E"]
    Ui = np.linalg.inv(lat["U"])
    return Ui.T @ GE @ Ui


# ----------------------------------------------------------------- fits and comparison
def fit(chart, degree, seed=1, n=3000):
    ss = sample_slice(jax.random.PRNGKey(seed), chart, n, eps=2e-3)
    ss_te = sample_slice(jax.random.PRNGKey(seed + 6), chart, n, eps=2e-3)
    r0 = jax.vmap(lambda s: residual_on_slice(chart, lambda s: 0.0, s))(ss)
    powers, W = whiten_poly(degree, ss)
    nc = len(powers)

    def L(v, batch):
        psi = gauge_fixed(ortho_psi(v[:nc], powers, W), chart.anchors)
        return loss_fn(chart, psi, v[nc], batch)

    vg = jax.jit(jax.value_and_grad(lambda v: L(v, ss)))
    L_te = jax.jit(lambda v: L(v, ss_te))
    v0 = np.zeros(nc + 1)
    v0[nc] = -float(jnp.mean(r0))
    res = minimize(lambda v: (lambda l, g: (float(l), np.asarray(g)))(*vg(jnp.asarray(v))),
                   v0, jac=True, method="L-BFGS-B",
                   options=dict(maxiter=20000, maxfun=50000, ftol=1e-18, gtol=1e-16))
    psi = gauge_fixed(ortho_psi(jnp.asarray(res.x[:nc]), powers, W), chart.anchors)
    return psi, nc, float(res.fun), float(L_te(jnp.asarray(res.x))), res.nit, res.message


def metric_error(chart, psi, geo, lat, pts):
    G = cone_potential(chart, psi)
    H = jax.jit(jax.hessian(G))
    errs = []
    for x, th in pts:
        y = y_of(geo, lat, x, th)
        g_ours = np.linalg.inv(np.asarray(H(jnp.asarray(y))))
        g_ex = gram_ours(geo, lat, x, th)
        Lc = np.linalg.cholesky(g_ex)
        Li = np.linalg.inv(Lc)
        errs.append(np.linalg.norm(Li @ (g_ours - g_ex) @ Li.T, 2))
    return np.array(errs)


def main():
    t0 = time.time()
    fails = []
    print("=" * 100)
    print(f"L^{{{P},{Q},{R}}} (s = {S}): learned potential vs the closed-form CLPP metric")
    print("=" * 100)

    geo = clpp_solve()
    print(f"\n(L0) CLPP parameters (alpha = 1): beta = {geo['be']:.15f}, x1 = {geo['x1']:.15f}, "
          f"x2 = {geo['x2']:.15f}, mu = {geo['mu']:.15f}")
    K = killing(geo)
    for n, kv in K.items():
        print(f"     {n:>5} = {np.array2string(kv, precision=12)}   (d_tau, d_phi, d_psi)")
    relres = P * K["l1"] + Q * K["l2"] + R * K["dphi"] + S * K["dpsi"]
    print(f"     CLPP relation p l1 + q l2 + r dphi + s dpsi = {np.abs(relres).max():.1e}")
    lat = lattice_and_gauge(geo)
    print(f"     inward normals (lattice basis l2, dphi, dpsi), order {lat['names']}:\n"
          f"     {lat['v_lat'].tolist()}, orientation signs {lat['sign']}")
    print(f"     linear relation among them: {lat['rel'].tolist()}")
    print(f"     CY-gauge U = {lat['U'].tolist()}; normals v_a = {lat['normals'].tolist()}")
    print(f"     Reeb vector d_tau in CY gauge: b = {np.array2string(lat['b'], precision=15)}")
    if sorted(np.abs(lat["rel"]).tolist()) != sorted([P, Q, R, S]):
        fails.append(f"(G0) relation {lat['rel']}")
    if abs(lat["b"][0] - 3) > 1e-12:
        fails.append(f"(G0) b_1 = {lat['b'][0]}")
    if np.abs(relres).max() > 1e-12:
        fails.append(f"(G0) CLPP relation residual {np.abs(relres).max():.1e}")

    cone = MomentCone(jnp.asarray(lat["normals"], dtype=float))
    b = jnp.asarray(lat["b"])
    # (L1) volume minimization by Newton on the strictly convex vol
    f = lambda b23: vol_Y(cone, jnp.concatenate([jnp.array([3.0]), b23]))      # noqa: E731
    g, h = jax.grad(f), jax.hessian(f)
    z = jnp.asarray(b[1:]) + 0.05
    for _ in range(30):
        z = z - jnp.linalg.solve(h(z), g(z))
    bmin = np.concatenate([[3.0], np.asarray(z)])
    vol = float(vol_Y(cone, b))
    clpp_vol = (np.pi**2 * (geo["x2"] - geo["x1"]) * (geo["al"] + geo["be"] - geo["x1"] - geo["x2"])
                * 2 * np.pi * abs(K["l1"][0]) / Q / (2 * geo["al"] * geo["be"]))      # k = gcd(p,q) = 1
    Rfac = np.pi * np.asarray(vol_sigma(cone, b)) / (3 * vol)
    print(f"\n(L1) volume minimization: b_min = {np.array2string(bmin, precision=15)}, "
          f"|b_min - b| = {np.abs(bmin - lat['b']).max():.1e}")
    print(f"     vol(Y) = {vol:.12f}  (CLPP formula {clpp_vol:.12f}, rel {abs(vol / clpp_vol - 1):.1e}; "
          f"BFZ {BFZ['vol']})")
    print(f"     a = pi^3 / (4 vol) = {np.pi**3 / (4 * vol):.8f}  (BFZ {BFZ['a']})")
    print(f"     facet R-charges {np.array2string(np.sort(Rfac)[::-1], precision=8)}, sum {Rfac.sum():.12f};"
          f" BFZ {sorted(BFZ['R'], reverse=True)}")
    if np.abs(bmin - lat["b"]).max() > 1e-8:
        fails.append("(G1) Reeb vs volume minimization")
    if abs(vol / clpp_vol - 1) > 1e-12 or abs(vol - BFZ["vol"]) > 5e-5 or abs(np.pi**3 / (4 * vol) - BFZ["a"]) > 5e-6:
        fails.append("(G1) volume")
    ref = np.sort(BFZ["R"])
    tol = np.array([0.5 * 10.0 ** -(len(repr(float(r)).split(".")[1])) for r in ref])   # half a printed digit
    dR = np.abs(np.sort(Rfac) - ref)
    print(f"     |R - R_BFZ| = {np.array2string(dR, precision=2)}  (half a printed digit: {tol})")
    if np.any(dR > tol):
        fails.append(f"(G1) R-charges {dR}")

    # (L2)-(L3) metric comparison on a Gauss grid in (x, theta)
    chart = slice_chart(cone, b)
    gx, wx = np.polynomial.legendre.leggauss(24)
    xs = geo["x1"] + 0.5 * (gx + 1) * (geo["x2"] - geo["x1"])
    ths = 0.5 * (gx + 1) * (np.pi / 2)
    pts = [(x, th) for x in xs for th in ths]
    # consistency: every grid point lands on the slice inside the polygon
    ys = np.array([y_of(geo, lat, x, th) for x, th in pts])
    print(f"\n(L2) grid {len(pts)} points: max |<b,y> - 1/2| = {np.abs(ys @ lat['b'] - 0.5).max():.1e}, "
          f"min facet function {np.min(ys @ lat['normals'].T):.3e}")
    e0 = metric_error(chart, lambda s: 0.0, geo, lat, pts)
    print(f"     psi = 0 (Guillemin) control: relative metric error rms {np.sqrt(np.mean(e0**2)):.3e}, "
          f"max {e0.max():.3e}")
    if np.sqrt(np.mean(e0**2)) < 1e-2:
        fails.append("(G2) control not sensitive")

    print(f"\n(L3) {'deg':>4} {'params':>6} | {'train':>10} {'held-out':>10} {'iters':>6} | "
          f"{'rms rel err':>12} {'max rel err':>12}   exit")
    rms = {}
    for deg in (8, 10, 12, 14, 16):
        psi, nc, tr, held, nit, msg = fit(chart, deg)
        e = metric_error(chart, psi, geo, lat, pts)
        rms[deg] = np.sqrt(np.mean(e**2))
        print(f"     {deg:>4} {nc:>6} | {tr:>10.3e} {held:>10.3e} {nit:>6} | {rms[deg]:>12.3e} "
              f"{e.max():>12.3e}   {msg}", flush=True)
    if not all(rms[a] > rms[b] for a, b in ((8, 10), (10, 12), (12, 14))) or rms[14] > 1e-5:
        fails.append(f"(G3) {rms}")
    print(f"\nFAILURES: {fails if fails else 'none'}   ({time.time() - t0:.0f} s)")


if __name__ == "__main__":
    main()
