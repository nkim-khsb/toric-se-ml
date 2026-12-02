"""Periods of eta ^ theta over the lens-space 3-cycles of the link.

On the pentagon a basis of primitive harmonic forms fixed by parity has no fixed
normalization; a Klebanov-Tseytlin-type background needs integral periods of G_3
over 3-cycles of the link.  The 3-cycles exist without a
quotient surface: over a path in the polygon from edge a to edge b, the 2-torus
spanned by the collapsing circles v_a and v_b closes up into a lens space L_ab.

DERIVATION.  Link at r = 1, slice chart t = t0 + s_i e_i (<b, t> = 1), contact form
eta = <t, dphi> (eta(xi) = <t, b> = 1), basic one-forms nu_i = <e_i, dphi>, and
theta = A_ij ds_i ^ nu_j with A = Hess(chi) [[0,-1],[1,0]], i.e. A_ij = d_i a_j,
a = (chi_2, -chi_1).  On L_ab, phi = alpha v_a + beta v_b (alpha, beta in [0, 2 pi)),
s = s(t) along the path.  With lambda_c(s) = <v_c, t(s)> and c^c_j = <e_j, v_c>,

  eta ^ theta = [ lambda_b s'.A.c^a - lambda_a s'.A.c^b ] dt ^ dalpha ^ dbeta ,

and s'.A.c = d(a.c)/dt.  Integrating by parts, d lambda_c = c^c . ds, and the
two-dimensional Binet-Cauchy identity (a.p)(q.ds) - (a.q)(p.ds) = (p^q)(a^ds) with
a ^ ds = d chi give

  Q_ab / (2 pi)^2 = [ lambda_b (a.c^a) - lambda_a (a.c^b) ]_S^E - (c^a ^ c^b) [chi]_S^E

for a path from S on edge a (lambda_a(S) = 0) to E on edge b (lambda_b(E) = 0).
a.c = (J c).grad chi with J c = (-c_2, c_1), the tangential derivative along the
edge with normal c, which is constant on an edge because chi is affine there.  So
every term is fixed by the VERTEX VALUES of chi: the periods are exact, metric-free
functions of the class.  eta ^ theta is closed (d eta is proportional to omega_T and
theta is primitive), and moving S or E along its edge leaves Q_ab unchanged.

PRE-REGISTERED (fixed before running):
  (T0) an affine chi has Q_ab = 0 for every pair (the formula sees only the class).
  (T1) on the numerical harmonic forms (Wachspress, D = 16), direct quadrature of
       the integrand along a straight path equals the vertex formula to 1e-9
       relative to max|Q|, on the hexagon and on the pentagon.
  (T2) path independence: two other paths (other endpoints, and a path bent through
       the centroid) give the same Q to 1e-9.
  (T3) hexagon: the three root representatives fixed by DIVISOR periods
       (fig_period_basis_adm.hexagon_basis) have 3-cycle periods that are integer
       multiples of one common unit, to the fit accuracy of those representatives.
  (T4) the period functionals of the non-adjacent pairs have integer relations of
       rank (#pairs) - (d - 3): 9 - 3 = 6 on the hexagon, 5 - 2 = 3 on the pentagon.

RESULT (2026-12-02, r2b_three_cycle_periods.log): FAILURES none.
  hexagon : (T0) 0.0  (T1) 2.3e-14  (T2) 3.3e-14  (T4) rank 6  (T3) root-form periods are
            integer multiples of (2pi)^2/3 to 1.3e-15.
  pentagon: (T0) 2e-16 (T1) 1.3e-14  (T2) 1.7e-14  (T4) rank 3.
  The chain alpha, beta in [0, 2pi) covers L_ab k times when v_a, v_b span an index-k
  sublattice: k = 2 for the pairs (0,3), (1,4) on both polygons (and (2,5) on the
  hexagon); the integral basis is unchanged by halving them (periods (2,0) -> (1,0),
  (-2,-2) -> (-1,-1)).  On the pentagon theta_hat_1 is exactly even under the lattice
  involution (vertex permutation [3,2,1,0,4]) and theta_hat_2 has even part exactly
  theta_hat_1 / 2: the integrally scaled parity basis {theta_hat_1, 2 theta_hat_2 -
  theta_hat_1} spans an index-2 sublattice of the flux lattice.

Usage: PYTHONPATH=. python experiments/dp3kt/r2b_three_cycle_periods.py
"""
import itertools
import sys
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

jax.config.update("jax_enable_x64", True)
ROOT = Path(__file__).resolve().parents[2]
for p in (ROOT, ROOT / "experiments" / "dp3kt", ROOT / "experiments" / "dp2",
          ROOT / "experiments" / "dp3"):
    sys.path.insert(0, str(p))

from sugrasol.cone import dp2                                  # noqa: E402
from sugrasol.ypq import slice_chart, t_of_s                   # noqa: E402
from fig_period_basis_adm import kernel, hexagon_basis          # noqa: E402
from r2b_holomorphic import load_dp3                           # noqa: E402
from harmonic_forms_dp2 import se_potential                    # noqa: E402

TWO_PI_SQ = (2 * np.pi) ** 2
TOL = 1e-9


# ----------------------------------------------------------------- geometry
def geometry(ch):
    """Per facet c: normal v_c, its slice projection c^c, and the two vertices of edge c."""
    V = np.asarray(ch.verts_s)
    vn = np.asarray(ch.cone.normals, float)
    f = np.asarray(ch.f)
    T = np.array([np.asarray(t_of_s(ch, jnp.asarray(v))) for v in V])
    lam = T @ vn.T                                   # lam[k, c] = <v_c, t(V_k)>
    edges = []
    for c in range(len(vn)):
        on = np.where(np.abs(lam[:, c]) < 1e-9 * np.max(np.abs(lam)))[0]
        assert len(on) == 2, (c, on)
        edges.append(tuple(on))
    C = vn @ f.T                                     # C[c] = (<e_1,v_c>, <e_2,v_c>)
    return V, vn, C, lam, edges


def wedge(p, q):
    return p[0] * q[1] - p[1] * q[0]


def Jc(c):
    return np.array([-c[1], c[0]])


def nonadjacent(edges):
    d = len(edges)
    return [(a, b) for a in range(d) for b in range(a + 1, d)
            if not set(edges[a]) & set(edges[b])]


def functional(geo, a, b):
    """Row w with Q_ab / (2 pi)^2 = w . chi(vertices)."""
    V, vn, C, lam, edges = geo
    d = len(V)
    w = np.zeros(d)

    def tang(c):
        """Row giving (J c^c) . grad chi on edge c from the two vertex values."""
        i, j = edges[c]
        tau = Jc(C[c])
        kappa = (V[j] - V[i]) @ tau / (tau @ tau)
        r = np.zeros(d); r[j] += 1 / kappa; r[i] -= 1 / kappa
        return r

    # endpoints: S = first vertex of edge a, E = first vertex of edge b
    S, E = edges[a][0], edges[b][0]
    # [lambda_b (a.c^a) - lambda_a (a.c^b)]_S^E with lambda_a(S) = lambda_b(E) = 0
    w += -lam[E, a] * tang(b) - lam[S, b] * tang(a)
    w[E] -= wedge(C[a], C[b]); w[S] += wedge(C[a], C[b])
    return w


# ----------------------------------------------------------------- direct quadrature
def direct(geo, ch, chi, a, b, path, n=400):
    """(1/(2pi)^2) int over L_ab of eta ^ theta along a piecewise-straight path."""
    V, vn, C, lam, edges = geo
    f = np.asarray(ch.f)
    xg, wg = np.polynomial.legendre.leggauss(n)
    H = jax.jit(jax.vmap(jax.hessian(chi)))
    total = 0.0
    eps = np.array([[0.0, -1.0], [1.0, 0.0]])
    for P0, P1 in zip(path[:-1], path[1:]):
        tt = 0.5 * (xg + 1)
        pts = P0[None, :] + tt[:, None] * (P1 - P0)[None, :]
        sp = P1 - P0
        Hs = np.asarray(H(jnp.asarray(pts)))
        A = Hs @ eps
        T = np.asarray(ch.t0)[None, :] + pts @ f
        la, lb = T @ vn[a], T @ vn[b]
        integrand = lb * np.einsum("i,nij,j->n", sp, A, C[a]) - la * np.einsum("i,nij,j->n", sp, A, C[b])
        total += 0.5 * np.dot(wg, integrand)
    return total


def point_on_edge(geo, c, frac):
    V, _, _, _, edges = geo
    i, j = edges[c]
    return V[i] + frac * (V[j] - V[i])


# ----------------------------------------------------------------- lattice
def lll(B, delta=0.75):
    B = np.array(B, float)
    n = B.shape[0]

    def gs(B):
        Q = np.zeros_like(B); mu = np.zeros((n, n))
        for i in range(n):
            Q[i] = B[i]
            for j in range(i):
                mu[i, j] = B[i] @ Q[j] / (Q[j] @ Q[j])
                Q[i] -= mu[i, j] * Q[j]
        return Q, mu

    k = 1
    Q, mu = gs(B)
    while k < n:
        for j in range(k - 1, -1, -1):
            q = round(mu[k, j])
            if q:
                B[k] -= q * B[j]
                Q, mu = gs(B)
        if Q[k] @ Q[k] >= (delta - mu[k, k - 1] ** 2) * (Q[k - 1] @ Q[k - 1]):
            k += 1
        else:
            B[[k, k - 1]] = B[[k - 1, k]]
            Q, mu = gs(B)
            k = max(k - 1, 1)
    return B


def integer_relations(Wq, scale=1e10):
    """Integer vectors n with n . Wq = 0 (rows of Wq: period functionals in class coords)."""
    m = Wq.shape[0]
    M = np.hstack([np.eye(m), scale * Wq])
    R = lll(M)
    rel = [np.rint(r[:m]).astype(int) for r in R if np.max(np.abs(r[m:])) < 1e-3]
    return np.array(rel)


def class_coords(V):
    """Orthonormal basis Nc (d, d-3) of vertex data modulo affine functions."""
    d = len(V)
    Aff = np.column_stack([np.ones(d), V])
    _, _, Vt = np.linalg.svd(Aff.T, full_matrices=True)
    return Vt[3:].T


# ----------------------------------------------------------------- main
def check_case(tag, ch, chis, nk):
    geo = geometry(ch)
    V, vn, C, lam, edges = geo
    pairs = nonadjacent(edges)
    W = np.array([functional(geo, a, b) for a, b in pairs])
    fails = []
    # (T0)
    aff = np.column_stack([np.ones(len(V)), V])
    t0 = np.max(np.abs(W @ aff)) / np.max(np.abs(W))
    print(f"\n=== {tag}: d = {len(V)}, {len(pairs)} non-adjacent pairs ===")
    print(f"  (T0) affine chi: max|Q| / max|w| = {t0:.1e}")
    if t0 > 1e-12:
        fails.append(f"(T0) {tag}")
    # (T1), (T2) on the numerical kernel forms
    vvals = np.array([[float(chi(jnp.asarray(v))) for v in V] for chi in chis])
    Qf = vvals @ W.T                                     # (nk, pairs)
    scale = np.max(np.abs(Qf))
    cen = np.mean(V, 0)
    worst1 = worst2 = 0.0
    for k, chi in enumerate(chis):
        for p, (a, b) in enumerate(pairs):
            S1, E1 = point_on_edge(geo, a, 0.37), point_on_edge(geo, b, 0.61)
            q1 = direct(geo, ch, chi, a, b, [S1, E1])
            S2, E2 = point_on_edge(geo, a, 0.81), point_on_edge(geo, b, 0.13)
            q2 = direct(geo, ch, chi, a, b, [S2, E2])
            q3 = direct(geo, ch, chi, a, b, [S1, cen, E2])
            worst1 = max(worst1, abs(q1 - Qf[k, p]) / scale)
            worst2 = max(worst2, abs(q2 - q1) / scale, abs(q3 - q1) / scale)
    print(f"  (T1) direct quadrature vs vertex formula: max rel. diff {worst1:.1e}")
    print(f"  (T2) path independence (other endpoints, bent path): max rel. diff {worst2:.1e}")
    if worst1 > TOL:
        fails.append(f"(T1) {tag}: {worst1:.1e}")
    if worst2 > TOL:
        fails.append(f"(T2) {tag}: {worst2:.1e}")
    # (T4) integer relations among the cycles, in class coordinates
    Nc = class_coords(V)
    Wq = W @ Nc
    rel = integer_relations(Wq / np.max(np.abs(Wq)))
    rk = np.linalg.matrix_rank(rel) if len(rel) else 0
    print(f"  (T4) integer relations among the {len(pairs)} cycles: rank {rk} "
          f"(expected {len(pairs) - nk})")
    for r in rel:
        print(f"       {dict(zip([f'L{a}{b}' for a, b in pairs], r.tolist()))}  "
              f"residual {np.max(np.abs(r @ Wq)) / np.max(np.abs(Wq)):.1e}")
    if rk != len(pairs) - nk:
        fails.append(f"(T4) {tag}: rank {rk}")
    return geo, pairs, W, Wq, Nc, rel, fails


def lattice_basis(Wq, pairs, nk):
    """A Z-basis of the lattice spanned by the period functionals (rows of Wq): LLL on
    the functionals themselves, keeping the nk shortest independent rows, expressed
    as integer combinations of the cycles L_ab."""
    m = len(pairs)
    M = np.hstack([Wq, 1e-6 * np.eye(m)])            # track combinations
    R = lll(M)
    rows = [r for r in R if np.linalg.norm(r[:nk]) > 1e-6]
    G = np.array([r[:nk] for r in rows[:nk]])
    comb = np.array([np.rint(r[nk:] / 1e-6).astype(int) for r in rows[:nk]])
    return G, comb


def main():
    FAILS = []
    # ---------------- hexagon (regular b, root basis available as ground truth)
    ch6, chis6, lam6, _ = None, None, None, None
    ch6, roots6, Gp, resid, P = hexagon_basis()
    geo6, pairs6, W6, Wq6, Nc6, rel6, f6 = check_case("dP3 hexagon (root representatives)",
                                                      ch6, roots6, 3)
    FAILS += f6
    V6 = np.asarray(ch6.verts_s)
    vv = np.array([[float(m(jnp.asarray(v))) for v in V6] for m in roots6])
    Q6 = vv @ W6.T
    unit = np.min(np.abs(Q6[np.abs(Q6) > 1e-6 * np.max(np.abs(Q6))]))
    ratio = Q6 / unit
    dev = np.max(np.abs(ratio - np.rint(ratio)))
    print("  (T3) 3-cycle periods / (2 pi)^2 of the three root forms, in units of "
          f"{unit:.10f}:")
    print("       " + np.array2string(ratio, precision=6, suppress_small=True).replace("\n", "\n       "))
    print(f"       max distance from an integer {dev:.1e}  (root fit residual {resid:.1e})")
    if dev > 1e-6:
        FAILS.append(f"(T3) integrality {dev:.1e}")

    # ---------------- pentagon at b*
    print("\n--- refitting the dP2 SE potential at b* ---", flush=True)
    ch5, u5, held = se_potential()
    chis5, lam5, _ = kernel(ch5, u5, 2)
    geo5, pairs5, W5, Wq5, Nc5, rel5, f5 = check_case("dP2 pentagon at b* (kernel forms)",
                                                      ch5, chis5, 2)
    FAILS += f5
    # integral basis of H_3 and the dual flux basis of classes
    G, comb = lattice_basis(Wq5, pairs5, 2)
    print("\n  Z-basis of H_3 (as combinations of the cycles) and its period functionals:")
    for g, c in zip(G, comb):
        print(f"     {dict(zip([f'L{a}{b}' for a, b in pairs5], c.tolist()))}   w = {np.round(g, 10)}")
    Cdual = np.linalg.inv(G)                           # columns: classes with periods delta_ik
    V5 = np.asarray(ch5.verts_s)
    print("  integral flux basis: classes (vertex values mod affine) with periods (2pi)^2 delta_ik:")
    for k in range(2):
        vvk = Nc5 @ Cdual[:, k]
        print(f"     theta_hat_{k+1}: vertex values {np.round(vvk, 6)}")
    # every cycle has integer periods in this basis
    Pint = Wq5 @ Cdual
    print("  periods of all five cycles in this basis:")
    for (a, b), row in zip(pairs5, Pint):
        print(f"     L{a}{b}: {np.round(row, 9)}")
    di = np.max(np.abs(Pint - np.rint(Pint)))
    print(f"  max distance from integers {di:.1e}")
    if di > 1e-6:
        FAILS.append(f"integral basis {di:.1e}")
    print(f"\nFAILURES: {FAILS if FAILS else 'none'}")


if __name__ == "__main__":
    main()
