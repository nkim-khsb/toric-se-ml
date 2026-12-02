"""Pins the released dP2 data (experiments/dp2/dp2_release_data.py): the degree-14
Sasaki-Einstein potential at the closed-form b* and the integral basis of primitive
harmonic basic (1,1)-forms.  Reconstruction only, no retraining."""
import sys
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
for p in (ROOT / "experiments" / "dp2", ROOT / "experiments" / "dp3kt"):
    sys.path.insert(0, str(p))

from sugrasol.ypq import residual_on_slice, sample_slice              # noqa: E402
from dp2_release_data import load_dp2_metric, load_dp2_forms         # noqa: E402

jax.config.update("jax_enable_x64", True)


def test_metric_reconstructs_its_residual():
    psi, ch, meta = load_dp2_metric()
    ss = sample_slice(jax.random.PRNGKey(7), ch, 3000, eps=2e-3)
    r = jax.vmap(lambda s: residual_on_slice(ch, psi, s))(ss) + float(meta["c"])
    assert abs(float(jnp.mean(r ** 2)) / float(meta["held"]) - 1) < 1e-6


def test_forms_have_integer_periods_and_the_stated_parity():
    from r2b_three_cycle_periods import geometry, nonadjacent, functional
    chi1, chi2, meta = load_dp2_forms()
    _, ch, _ = load_dp2_metric()
    V = np.asarray(ch.verts_s)
    vv = np.array([[float(c(jnp.asarray(v))) for c in (chi1, chi2)] for v in V])
    assert np.max(np.abs(vv - meta["vertex_values"])) < 1e-12
    geo = geometry(ch)
    pairs = nonadjacent(geo[4])
    W = np.array([functional(geo, a, b) for a, b in pairs]) / np.asarray(meta["index"])[:, None]
    per = W @ vv
    assert np.max(np.abs(per - np.rint(per))) < 1e-10
    # theta_hat_1 even, theta_hat_1 + 2 theta_hat_2 odd under the vertex permutation [3,2,1,0,4]
    pm = [3, 2, 1, 0, 4]
    Aff = np.column_stack([np.ones(len(V)), V])
    P = np.eye(len(V)) - Aff @ np.linalg.pinv(Aff)
    even, odd = vv[:, 0], vv[:, 0] + 2 * vv[:, 1]
    assert np.max(np.abs(P @ (even[pm] - even))) < 1e-10
    assert np.max(np.abs(P @ (odd[pm] + odd))) < 1e-10
