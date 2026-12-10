# toric-se-ml

Code accompanying **"Numerical Sasaki--Einstein metrics and harmonic forms on
del Pezzo links"**, by Nakwoo Kim, Sejin Kim and Hoseob Shin (2026).

The paper numerically constructs the Sasaki--Einstein metric on the link of the
cone over the second del Pezzo surface, at its irregular volume-minimizing Reeb
vector, together with the two primitive harmonic basic $(1,1)$-forms on it from
which primitive imaginary self-dual $(2,1)$-forms on the cone are built. This
repository holds the code, the random seeds and the stored minimizers behind
every number in the paper.

The method learns the symplectic potential of a toric Ricci-flat Kähler cone
from the Monge--Ampère equation. It is validated against closed forms
($T^{1,1}$, $Y^{p,q}$, and the cohomogeneity-two $L^{1,5,2}$), against an independent numerical reference (the DHHKW
Kähler--Einstein metric on the cone over the third del Pezzo surface), and
against a non-existence theorem (the obstructed Kähler--Einstein equation at
the regular Reeb vector of the second del Pezzo cone).

## Layout

- `sugrasol/` -- the core library: toric cone data (`cone.py`), the symplectic
  ansatz and boundary conditions (`toric.py`), sampling (`sampling.py`), the
  Monge--Ampère loss (`losses.py`), the MLP ansatz (`nets.py`), $T^{1,1}$ and
  $Y^{p,q}$ closed forms (`t11.py`, `ypq.py`, `gmsw.py`), curvature invariants
  (`curvature.py`), the Laplacian / Abreu-scalar graders (`laplacian.py`),
  differential forms and the Hodge star (`forms.py`), and the readers for the
  persisted $\mathrm{dP}_3$ metrics (`artifacts.py`).
- `experiments/t11/`, `experiments/ypq/`, `experiments/dp3/`, `experiments/dp2/`
  -- the metric calculations, in the order the paper presents them.
- `experiments/dp3kt/` -- the harmonic $(1,1)$-forms of the paper's section 6:
  the stream-potential reduction, the admissible (Wachspress) trial space, the
  self-dual energy, the divisor-period basis and the figure.
- `experiments/dp3smooth/dp3_G_deg{14,18}.npz` -- the two precomputed
  $\mathrm{dP}_3$ symplectic potentials. **These are the metrics quoted in the
  paper**: every $\mathrm{dP}_3$ number is recomputed from them
  rather than by retraining, so that the reported values cannot drift with a
  default tolerance. `experiments/dp3/refit_full_rank.py` regenerates them from
  scratch (a few minutes on a CPU) and should reproduce the held-out residuals
  $9.1\times10^{-14}$ (degree 14, fourteen parameters) and $1.0\times10^{-16}$
  (degree 18, twenty-one parameters).
- `experiments/dp3/bhhpw_coeffs_float64.npy` -- the Chebyshev coefficients of
  the certified $\mathrm{dP}_3$ Kähler--Einstein potential of Buttsworth,
  Hadden, Heyes, Platt and Wiseman (arXiv:2609.32655), converted to float64
  from `data/happrox/candidates/coeffs-rational-nonsymmetric.csv` of their
  repository `github.com/william-hadden/toric-verified-numerics`; used only by
  the pointwise comparison below.
- `tests/` -- closed-form and consistency tests for the modules above,
  including regression tests that pin the paper's headline numbers
  (`test_invariant_basis.py`, `test_dp3_dhhkw_D.py`, `test_curvature_anchors.py`,
  `test_review_20260911.py`, `test_dp3_bhhpw.py`, `test_dp2_eager_riem2.py`,
  `test_dp2_release_data.py`).
- `experiments/dp2/dp2_se_deg14_bstar.npz` -- the degree-14 $\mathrm{dP}_2$
  Sasaki--Einstein potential at the closed-form Reeb vector
  $b^\ast=(3,0,3(19-3\sqrt{33})/16)$ (117 parameters, held-out mean-squared
  residual $5.4\times10^{-14}$), and
  `experiments/dp2/dp2_forms_integral_basis.{npz,json}` -- the two primitive
  harmonic basic $(1,1)$-forms $\hat\theta_1,\hat\theta_2$ on that link whose
  periods over the lens-space three-cycles are integers in units of $(2\pi)^2$:
  coefficients in the Wachspress space of degree 16, vertex values of the stream
  functions, the period table, self-dual energies and $L^2$ norms. The basis is
  fixed by the lattice involution of the pentagon: $\hat\theta_1$ is the primitive
  even class and $\hat\theta_1+2\hat\theta_2$ the primitive odd one.
  `experiments/dp2/dp2_release_data.py` regenerates all three files and provides
  the loaders `load_dp2_metric()` and `load_dp2_forms()`.

The metric of the first arXiv version, at the Reeb vector obtained by numerical
volume minimization, is refitted in about a minute by
`experiments/dp2/harmonic_forms_dp2.py`, which gates on reproducing the held-out
residual $6.0\times10^{-14}$ at degree 14 before reporting anything downstream.

## Setup

```
pip install -r requirements.txt
PYTHONPATH=. pytest tests/
```

`requirements.txt` gives loose constraints. The runs, timings and stored
minimizers in the paper come from one build, Python 3.11.9 with JAX 0.10.2
and SciPy 1.17.1 on the CPU of an Apple M1 Max; its exact versions are in
`requirements-lock.txt` (`pip install -r requirements-lock.txt`). Runs that
stop on the optimizer's convergence test reproduce across builds to
$0.99$--$1.00$ in the held-out residual; runs that exhaust an evaluation cap
do not, and a different JAX version also draws different sample points from
the same `PRNGKey`.

## Reproducing the main results

- $T^{1,1}$ calibration: `PYTHONPATH=. pytest tests/test_t11_smoke.py`; the
  $\psi=0$ control statistics quoted in the text come from
  `experiments/t11/psi0_control_reeval.py`, which also reports the slice-Hessian
  positivity checks of appendix B.
- $Y^{p,q}$ closed-form comparison and the conditioning fix:
  `experiments/ypq/train_y21.py`, `train_ypq_precise.py`,
  `sweep_extreme_lambda.py`, `basis_conditioning.py`; the held-out losses at the
  raw-monomial plateau are evaluated on the persisted stalled minimizers by
  `raw_floor_heldout.py`, and the Abreu columns of the sweep table by
  `abreu_grid_sweep_rescore.py`.
- $\mathrm{dP}_3$ positive control (DHHKW comparison):
  `experiments/dp3/smoke_dp3.py`, `lambda_compare.py` (the $D_6$-invariant
  eigenvalues and the three-way convergence ladder),
  `laplacian_full_sector.py` (the full torus-invariant spectrum with its $D_6$
  labels), `dhhkw_D_compare.py` (DHHKW's pointwise Einstein-condition measure
  evaluated on our metric), `dhhkw_theta_compare.py` and
  `dhhkw_theta_sdenergy.py`, `dhhkw_theta_sdenergy_ladder.py` and
  `dhhkw_theta_deterministic.py` (their published $(1,1)$-form and refits of
  their ansatz graded on our metric, with deterministic quadrature),
  `dhhkw_eigvec_class.py` (the classes and $D_6$ characters of the low-energy
  directions of their span),
  `invariant_rank_check.py`, `direct_compare.py`, `review_pins_20260911.py`
  (the volume-Hessian and potential-normalization identities), `figures.py`;
  neural-ansatz cross-check: `nn_dp3.py`, `nn_dp3_nosym.py`,
  `nn_budget_probe.py`; `bhhpw_pointwise_compare.py` compares the two stored
  potentials pointwise with the certified potential of arXiv:2609.32655
  (relative metric error, rms $1.2\times10^{-8}$ and maximum
  $1.2\times10^{-7}$ at degree 18; its log is included).
- $\mathrm{dP}_2$: `experiments/dp2/negative_control.py`,
  `negative_control_nn.py`, `width_ladder_released.py` (the released-budget
  width ladder), `floor_vs_volume_excess.py` (the floor against the volume
  excess), `abreu_grid_bstar.py`, `fig_negative.py`; `eager_riem2_check.py`
  evaluates the integrated Riemann-squared curvature of the link on the
  refitted metric (after reproducing the ladder gate) and compares it with the
  closed form in the toric data (proposed from the dual field theory; an argument for
  toric links that are smooth manifolds, at any Reeb vector, is outlined in appendix B
  of Nakayama--Okazaki, arXiv:2603.17452, who regard the formula as a proposal), after reproducing the known values for
  $T^{1,1}$ and $Y^{2,1}$.
- Further checks of the $\mathrm{dP}_2$ metric and forms (each script lists its
  gates, fixed before running, and its log records the outcome, failures included):
  `experiments/dp2/dp2_metric_sensitivity.py` (fits of degree 6--16: the curvature
  integral, the charged ground states $\lambda(\lambda+4)$, and the forms at fixed
  class on metrics of degree 12--16); `dp2_riem2_identity.py` (the
  deviation of $\int_Y|\mathrm{Riem}|^2$ from the closed form equals
  $\int_Y(4|\mathrm{Ric}_C|^2-R_C^2)$, and the remainder is below $10^{-11}$);
  `dp2_killing_potentials.py` (the level $E=12$ spanned by the torus Killing
  potentials, exact only on the Einstein metric, on fits of degree 6--14 and on the
  Guillemin metric as a control);
  `dp2_vertex_rays.py` (Einstein defect, Monge--Amp\`ere residual and
  Abreu's regularity quantity along the vertex rays; the withdrawn first version,
  whose curvature near the vertices was below the floating-point floor, is kept as
  `dp2_vertex_rays_v1_withdrawn.log`);
  `dp2_negative_control_lm.py` (the obstructed attempt at the regular Reeb vector
  refitted by Levenberg--Marquardt in two orthonormalizations of the same space, and
  the dP3 cone at displaced Reeb vectors $b=(3,\delta,0)$ as a control); and
  `experiments/dp3kt/r2b_three_cycle_periods.py` (periods over the lens-space
  three-cycles from the vertex values of the stream function, checked against
  direct quadrature and against the divisor-fixed hexagon basis).
- $L^{1,5,2}$, a cohomogeneity-two closed form: `experiments/lpqr/lpqr_closed_form_check.py`
  derives the toric data from the regularity conditions of Cvetič, Lü, Page and Pope,
  checks the Reeb vector, volume and facet R-charges against volume minimization and the
  $a$-maximization of Butti, Forcella and Zaffaroni, and compares the fitted metric pointwise
  with the closed form on the whole link; `lpqr_convergence_diagnosis.py` fits the same
  polynomial space directly to the exact correction and locates the degeneration curve of
  the closed form outside the polygon, which sets the convergence rate.
- Harmonic $(1,1)$-forms: `experiments/dp3kt/r2b_stream_wachspress.py` is the
  production calculation in the admissible space, on all four polygons;
  `r2b_stream_admissible.py` is the diagnosis of the earlier polynomial space
  and of why exactly-admissible polynomials carry no vertex data;
  `r2b_stream_wachspress_checks.py` verifies the structural identities
  $S=\tfrac12(M+T)$ and the harmonic-distance relation and prints the
  quadrature table; `r2b_half_check.py` measures the departure of the
  non-kernel energies from $\tfrac12$; `r2b_arith_check.py` re-evaluates the
  reported energies directly from the fixed stream functions, without the
  orthonormal basis change; `fig_period_basis_adm.py` fixes the
  hexagon basis by divisor periods and the pentagon basis by parity, and draws
  the figure.

## Scope

This repository is deliberately scoped to the toric ($T^3$-invariant) part of a
larger project, and within that to the results of this paper. Follow-on work
(the flux and warp-factor construction on these cones, the non-toric
deformed-conifold rung, and the physics companion paper on the
$\mathrm{dP}_2$ Kaluza--Klein spectrum) lives in separate repositories tied to
their own papers. A few modules here are shared with that work and carry
docstrings referring to it.

## Citation

If you use this code, please cite the paper, arXiv:2609.25857. Releases are archived on
Zenodo: all versions under doi:10.5281/zenodo.24743653, and the version for the revised
paper as release v2.1, doi:10.5281/zenodo.24744514. The code is released under the MIT
License (see `LICENSE`).
