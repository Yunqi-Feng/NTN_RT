# Diagnosing Unrealistically Small LSP Correlation Distances in Sionna RT

## Context and observed result

- **Objective:** Estimate empirical spatial correlation distances of multiple large-scale parameters (LSPs) from deterministic/ray-traced multipath data, and compare with 3GPP TR 38.901.
- **Ray tracer:** Sionna RT.
- **Sampling:** Receiver locations at **0.5 m** intervals.
- **Estimated correlation distances:** Approximately **1.1 m** for multiple LSPs.
- **Simulation setup:** Receiver positions are simulated **independently in separate path-solver calls**.

**Working conclusion:** A 0.5 m grid yields only 2.2 sampling intervals per estimated 1.1 m correlation distance. This does not invalidate an exponential fit, but leaves few short-range lags and makes the estimate more sensitive to model mismatch, an unresolved nugget, and finite-sample effects. The shared, unexpectedly short estimate across several LSPs suggests first checking the **estimator**, **path discovery convergence**, and **LSP extraction**, rather than immediately decreasing the grid spacing. A 1.1 m estimate is not automatically impossible; 3GPP table values are scenario-level statistical parameters, not universal constants.

## 1. What the estimated 1.1 m means

TR 38.901 models normalized spatial autocorrelation of LSP random variations approximately as

\[
\rho(d)=\exp(-d/d_{\mathrm{corr}}),
\]

where \(d\) is horizontal receiver separation and \(d_{\mathrm{corr}}\) is the exponential e-folding length. At \(d=d_{\mathrm{corr}}\), \(\rho=e^{-1}\approx0.368\).

| Separation | Correlation if $d_{\mathrm{corr}}=1.1$ m | Correlation if $d_{\mathrm{corr}}=7$ m | Correlation if $d_{\mathrm{corr}}=10$ m |
|---:|---:|---:|---:|
| 0.5 m | 0.635 | 0.931 | 0.951 |
| 1.0 m | 0.403 | 0.867 | 0.905 |
| 1.5 m | 0.256 | 0.807 | 0.861 |
| 2.0 m | 0.162 | 0.751 | 0.819 |
| 3.0 m | 0.065 | 0.651 | 0.741 |
| 5.0 m | 0.011 | 0.490 | 0.607 |

For comparison, Table 7.5-6 reports UMi LOS correlation distances of 7 m for DS and 10 m for SF (among other scenario-dependent values). These are reference values, not constraints imposed on a particular simulated street.

**First diagnostic question:** Does the *measured* autocorrelation already fall to approximately 0.635 at the first 0.5 m lag, or does it start higher and collapse later? Plot the empirical autocorrelation **before fitting**.

### Why the corrected step size matters

At 0.5 m spacing and a 1.1 m fitted distance, the theoretical autocorrelation has already fallen to about 0.635 at the **first available nonzero lag** and 0.403 at the second. There are only about two measurement intervals before the e-folding length. This makes it particularly important to distinguish (i) a true short exponential decay, (ii) an immediate drop from numerical/extraction noise (a *nugget*), and (iii) a poor fit to a correlation function with more than one spatial scale.

There is **no general requirement that the sampling interval must be smaller than one-tenth of the correlation distance** to estimate a correctly specified exponential process. Fine spatial sampling is nevertheless useful for diagnosing departures from that model. First plot the **empirical autocorrelation values** at 0.5, 1.0, 1.5, 2.0 m; do not infer these values solely from the 1.1 m fitted curve.

## 2. Highest-priority possible causes

### 2.1 Autocorrelation estimation or exponential-fitting bug

Since several LSPs have similar fitted distances, test the shared fitting pipeline before expensive ray tracing.

1. Create a synthetic spatially correlated Gaussian sequence on **exactly the same coordinates** with a known \(d_{\mathrm{corr}}=10\) m (or 7 m).
2. Run it through the exact same empirical autocorrelation and fitting functions.
3. Repeat for multiple independently generated sequences and assess bias/variation.
4. Check correct lag-to-metre conversion (\(k\) samples correspond to \(0.5k\) m), mean subtraction, variance normalization, positive/negative lag handling, and fit weights.

If a known 7–10 m input returns around 1.1 m, fix the estimator first. Repeat across many random realizations to quantify the estimator variance.

### 2.2 Inconsistent discovery of multipath components across Sionna RT calls

Independent receiver solves are **not inherently wrong**. However, a ray-sampling or path-search algorithm can find a significant reflection at one receiver but miss it at the next receiver 0.5 m away. LSPs may then jump even though the underlying environment changes slowly.

Look for correlations between abrupt LSP changes and:

- Number of detected paths;
- Total incoherent path power;
- Power/delay/angle of dominant paths;
- LOS/NLOS state;
- Number and types of interactions or path families.

Investigate convergence versus `samples_per_src`, `max_depth`, and enabled propagation mechanisms; keep everything else fixed during each comparison.

**Version-specific API caution:** Sionna RT's API and solver determinism controls differ by release. Verify the `PathSolver` constructor, seed/determinism options and arguments in the documentation for the version actually installed. A reproducible result does **not** prove that the path set is converged or complete.

### 2.3 Inaccurate LSP extraction / short-scale coherent fading contamination

For per-ray delay spread, use **noncoherently weighted resolved path powers**, \(P_i=|a_i|^2\), not an instantaneous coherently summed channel power:

\[
\bar\tau=\frac{\sum_i P_i\tau_i}{\sum_i P_i},\qquad
DS=\sqrt{\frac{\sum_iP_i(\tau_i-\bar\tau)^2}{\sum_iP_i}}.
\]

Similarly, define angular spreads using the relevant 3GPP circular-angle conventions and consistent path power weighting; wrapping azimuth angles near -180° and +180° requires special care.

For SF, distinguish **path-loss residual variation** from coherent small-scale received-power fluctuations. Use an appropriate large-scale power definition/local averaging where justified, and avoid fitting raw distance-dependent path loss as if it were SF.

If the data already use individual \(|a_i|^2\), classic coherent fading is a less likely direct explanation for DS; focus on path selection, thresholds and solver convergence.

### 2.4 Weak-path inclusion threshold instability

Removing a weak late-arriving path can substantially change DS, while barely changing total power. Analogously, deleting one path with an unusual angle may affect angular spread strongly.

**Test:** Re-extract LSPs using several consistent path inclusion thresholds (e.g., -20, -30, -40 dB relative to the strongest path, along with available unfiltered paths), while keeping the ray-traced path solutions unchanged. These are **sensitivity settings**, not mandatory 3GPP thresholds.

### 2.5 Mixture of propagation states or nonstationary regions

Do not compute a single spatial autocorrelation indiscriminately across LOS/NLOS/O2I transitions, across distinct local geometries, or over regions with strong deterministic trends. Estimate correlations within each state and, where possible, multiple comparable locally stationary subregions. Consider along-street versus cross-street directions (anisotropy).

### 2.6 Nugget effect / unresolved short-scale variability

A noisy observation of a spatially correlated LSP can have, at **nonzero** lags,

\[
\rho_Y(d)=a\exp(-d/d_c),\qquad
 a=\frac{\sigma_X^2}{\sigma_X^2+\sigma_\epsilon^2}\le1,
\]

when \(Y=X+\epsilon\) and \(\epsilon\) is independent measurement/extraction noise. At lag zero, normalized autocorrelation is **1**; the formula above must not be extrapolated unchanged to zero when \(a<1\).

Fit and compare:

- **M1:** \(\rho(d)=e^{-d/d_c}\).
- **M2:** \(\rho(d)=a e^{-d/d_c}\) for \(d>0\), with \(0<a\le1\).

A substantially better M2 fit with \(a<1\) suggests extraction noise, path-search artifacts, or genuine sub-resolution spatial fluctuations. A free-amplitude fit does not automatically reveal a unique “true” correlation length if more than one physical spatial scale exists.

## 3. Specific Sionna RT tests

### Test A — Same-position reproducibility (cheap)

Select one representative receiver position. Run the **identical** scene and parameters repeatedly:

- Repeat using the same seed / deterministic configuration to test **reproducibility**.
- Repeat with **different seeds**, where stochastic ray sampling is used, to test **sensitivity to random ray discovery**.

Record total power, DS, ASA, ASD, ZSA, ZSD and available K-factor. Record path count and strongest-path information.

**Interpretation:** Large between-seed changes at a fixed position imply extraction/solver variability, not physical spatial variation.

### Test B — Ray-search convergence

At one receiver (then a short trajectory), sweep a ray-search budget, e.g.:

| `samples_per_src` (illustrative) | Seeds |
|---:|---|
| 200,000 | 11, 22, 33 |
| 1,000,000 | 11, 22, 33 |
| 4,000,000 | 11, 22, 33 |

Keep the scene, path depth, propagation mechanisms, materials and extraction unchanged. Evaluate convergence of each LSP and the path/power statistics. Also check sensitivity to reflection/diffraction/scattering controls and `max_depth` in **separate** experiments. Higher ray counts do not necessarily solve systematic model or path-search limitations.

### Test C — Separate calls versus one joint call

Choose 50–100 adjacent receiver positions (0.5 m apart):

- **A:** Separate Sionna RT calls, original search settings;
- **B:** Add the same positions as separate receivers and solve them jointly, keeping physical settings consistent;
- **C:** Repeat A with a converged higher ray-search budget.

Compare per-position LSPs, path counts, empirical autocorrelation functions, and fitted distances.

**Caution:** Joint solving changes candidate-path search and workload; `samples_per_src` is not necessarily an equal per-receiver budget between A and B. A larger fitted distance from joint solving is not proof of correctness unless results converge and the physical path statistics become more stable.

### Test D — Path-threshold sensitivity

Recalculate DS and angular spreads from saved resolved paths at multiple relative path-power thresholds. Compare the first differences of the LSPs and their spatial autocorrelations. This can often be done **without rerunning** RT.

### Test E — Check the correlation estimator and nugget

1. Plot empirical autocorrelation by lag in metres, with the number of valid pairs per lag.
2. Test known-correlation synthetic data sampled at 0.5 m.
3. Fit M1 and M2 on positive lags; compare fitted curves and residuals.
4. Vary the fitting range, especially removing very noisy long-distance lags; use justified weights.
5. Estimate confidence intervals by bootstrapping **spatial blocks, trajectories, or regions**, not individual overlapping sample pairs.

### Test F — Resolution, trajectory and propagation-state sensitivity

From the existing 0.5 m trajectory, subsample to 1.0 and 1.5 m as a first stability check. **Additionally rerun a representative subset at 0.1 m and 0.25 m**, with all solver settings held fixed, to determine whether unresolved short-range behavior affects the fit. Fit over comparable physical lag ranges (in metres). Analyse LOS/NLOS regions separately, and ensure the full trajectory/region is sufficiently long to resolve the hypothesized exponential decay (several correlation lengths). A stable short distance across these tests is more credible than one from a single short trajectory.

## 4. Recommended diagnostic visualization

For the **same spatial axis**, plot:

1. Raw and (when applicable) detrended/log-transformed LSP values;
2. Number of valid multipath components and dominant/late-path contributions;
3. Total incoherent path power;
4. Propagation state (LOS/NLOS);
5. Empirical correlation against physical lag, fitted M1 and M2, and pair counts.

Sharp synchronized LSP jumps and path-count changes are evidence worth investigating, but not proof of numerical error: real visibility/blockage events can also cause physical path births and deaths.

## 5. Interpretation guide

| Observation | Likely inference / next step |
|---|---|
| Known 10 m synthetic field is estimated near 1.1 m | Estimation pipeline error or severe finite-sample bias |
| Same-position results vary across ray-search seeds | Ray sampling / solver convergence issue |
| Higher ray budgets stabilize LSPs and increase estimated distance | Path-search incompleteness contributed to decorrelation |
| Total power stable but DS highly unstable | Weak late paths and/or DS thresholds |
| Pure exponential fits poorly, free-amplitude fit well | Nugget / rapid component or mixed spatial scales |
| LOS/NLOS-separated fits differ substantially from pooled fit | State mixing / nonstationarity |
| Independent and joint converged solves agree near 1.1 m | Short decorrelation may be physical, or common extraction/estimator choices remain to be checked |

## 6. Resolution-specific tests for the corrected setup

**Baseline:** $\Delta d=0.5$ m, fitted $d_{\mathrm{corr}}\approx1.1$ m.

1. **No new RT runs:** Inspect empirical autocorrelation at physical lags 0.5, 1.0, 1.5, 2.0, 3.0 and 5.0 m, along with pair counts. Confirm that the fit is not driven by the first bin or by noisy near-zero tails.
2. **Synthetic estimator validation:** Generate many realizations of spatial Gaussian processes with $d_c$ = 1.1, 7 and 10 m on your *exact* existing positions. Compare recovered distances, sampling bias and uncertainty.
3. **Focused high-resolution RT rerun:** Recompute a representative segment at 0.1 and 0.25 m. Compare fitted correlation distances against the original 0.5 m samples using the same fit range in metres. If possible align the position grids and use comparable deterministic solver settings.
4. **Independently test path-search convergence:** Sweep ray budgets and random seeds at fixed positions and along the short segment. Changes in fitted $d_c$ between grid resolutions may otherwise merely reflect different path-discovery realizations.
5. **Nugget model:** Fit $\rho(d)=a\exp(-d/d_c)$ on positive lags, and compare against $a=1$. For $a<1$, do not automatically interpret $d_c$ as a unique true physical decorrelation length; examine solver noise and multiple spatial scales.

## 7. Prioritized action plan

1. **Keep the existing 0.5 m data for initial checks, but explicitly validate spatial resolution.** With only 2.2 steps per 1.1 m correlation distance, repeat a representative route at 0.25 m and 0.1 m before interpreting the fitted length as physical. Smaller steps alone will not fix path-search instability.
2. **Validate the estimator** with simulated Gaussian processes of known correlation distance, on identical sample coordinates.
3. **Test one RX across seeds and sampling budgets** for repeatability and convergence.
4. **Inspect path counts, total powers and LSP traces** at adjacent RX locations for discontinuities.
5. **Verify LSP extraction** (incoherent path powers, logarithmic transform, circular angle statistics, SF residual definition and path thresholds).
6. **Compare separate vs joint RX solving** on a small representative trajectory, making sample-budget differences explicit.
7. **Refit using state-specific spatial subsets**, inspect empirical correlation and compare exponential versus nugget variants.
8. **Quantify robustness/uncertainty** using resolution subsampling, multiple routes and spatial-block confidence intervals.

**Do not artificially smooth all LSPs to force the fitted distances toward 3GPP values.** Demonstrate that the numerical solution and statistical estimator are stable before concluding either that the simulation is flawed or that your particular environment has genuinely shorter correlation scales.

## 8. Relevant specification and references

- **3GPP TR 38.901 V16.1.0**, Section 7.4.4: spatial autocorrelation function for shadow fading; Section 7.5 and Table 7.5-6: generation and correlation distances of LSPs; Section 7.6.3: spatial consistency; Annex A: calculation of LSPs from channel characteristics. [ETSI PDF](https://www.etsi.org/deliver/etsi_tr/138900_138999/138901/16.01.00_60/tr_138901v160100p.pdf).
- **Sionna RT official documentation:** Check the *installed version's* `PathSolver`, propagation flags and `Paths`/CIR conventions. [Sionna documentation](https://nvlabs.github.io/sionna/).
- **Sionna RT technical report:** F. Aït Aoudia et al., *Sionna RT: Technical Report*, 2025. [arXiv:2504.21719](https://arxiv.org/abs/2504.21719).

### Remaining implementation details to verify

Record your Sionna RT version, `samples_per_src`, `max_depth`, diffuse scattering setting, seed handling, path power thresholding, LSP definitions, LOS/NLOS classification and correlation fit range. These settings are required to isolate the cause confidently.
