# Estimating Spatial Correlation Distances of Large-Scale Channel Parameters

## Context and objective

3GPP TR 38.901 uses **spatial correlation distances** to characterize how large-scale channel parameters (LSPs) vary across receiver positions. The values in Table 7.5-6 are **model inputs**, reported for specific scenarios (e.g., UMi LOS/NLOS and UMa LOS/NLOS). Our objective is different: **estimate an initially unknown correlation distance from spatially sampled LSPs**, potentially obtained from deterministic ray tracing or measurements.

The key design question is: **At what spatial step size should LSPs be sampled to fit the unknown correlation distance reliably?**

## 1. Definition and model

For a scalar LSP residual field $G(\mathbf p)$, the common 3GPP exponential autocorrelation model is

$$
\rho(d)=\exp\left(-\frac{d}{d_{\mathrm{corr}}}\right),\qquad
 d=\|\mathbf p_i-\mathbf p_j\|_2,
$$

where $d$ denotes horizontal separation and $d_{\mathrm{corr}}$ is the **e-folding distance**:

$$
\rho(d_{\mathrm{corr}})=e^{-1}\approx0.368.
$$

The correlation distance is **not** a cutoff beyond which channel statistics are independent.

Different LSPs have different $d_{\mathrm{corr}}$ values, including shadow fading (SF), delay spread (DS), azimuth spreads (ASA/ASD), zenith spreads (ZSA/ZSD), and the LOS Ricean $K$-factor. The correlations *between different LSPs* at one location are distinct from *spatial autocorrelation* of one LSP across locations.

### Example: $d_{\mathrm{corr}}=10$ m

| Separation $d$ (m) | $\rho(d)$ |
|---:|---:|
| 0 | 1.000 |
| 0.5 | 0.951 |
| 1 | 0.905 |
| 2 | 0.819 |
| 5 | 0.607 |
| 10 | 0.368 |
| 20 | 0.135 |
| 30 | 0.050 |

## 2. How to choose the distance step for **fitting an unknown** $d_{\mathrm{corr}}$

**3GPP does not prescribe a universal spatial sampling interval for estimating the correlation-distance parameters.** The step size is an experimental-design choice, not a fitted parameter or a requirement imposed by the exponential law.

For an anticipated correlation-distance scale, a practical starting guideline is

$$
\boxed{\Delta d\lesssim d_{\mathrm{corr,expected}}/5}
$$

and, when computationally affordable,

$$
\boxed{\Delta d\approx d_{\mathrm{corr,expected}}/10.}
$$

These **are heuristics, not normative 3GPP requirements or statistical guarantees**. Since the true distance is unknown, use an engineering range informed by scenario, literature, or pilot data, and validate empirically.

**Practical starting point:** For outdoor LSP correlation distances expected to be several to tens of metres, begin with **1 m spatial samples**. Compare the fitted result against **0.5 m samples** on a representative subset. If the fitted distance changes substantially, refine the grid or investigate model mismatch.

For example, when the true correlation distance is 10 m:

| Sampling step | Correlation at first nonzero lag | Number of strictly interior positive lags below 10 m |
|---:|---:|---:|
| 0.5 m | 0.951 | 19 |
| 1 m | 0.905 | 9 |
| 2 m | 0.819 | 4 |
| 5 m | 0.607 | 1 |
| 10 m | 0.368 | 0 |

A very coarse grid cannot resolve short-distance departures from an exponential law. However, fine spacing by itself is not sufficient: it increases the number of highly correlated samples, **not necessarily the number of independent observations**. Spatial extent, variation across realizations, and the number of usable point pairs are also critical.

### Why there is no strict upper bound for fitting

Under an *exact* exponential model and noiseless, perfectly known correlations, one could infer $d_{\mathrm{corr}}$ from a nonzero lag:

$$
 d_{\mathrm{corr}}=-\frac{d}{\ln\rho(d)}.
$$

In practice, empirical correlations are noisy, the propagation field may not be a single stationary exponential process, and reliable fitting requires **multiple lag values distributed around the expected e-folding distance**, not merely very fine steps close to zero.

## 3. Recommended estimation workflow

1. **Select representative simulation areas or trajectories.** Cover several multiples of the *largest plausible* correlation distance; as a planning heuristic aim for approximately **5–10 times** that distance in spatial extent where feasible. Use multiple independent regions or trajectories if possible.
2. **Simulate/measure LSPs on a fine spatial grid**, initially 1 m for typical outdoor metre-to-tens-of-metres scales; use 0.5 m in selected areas to check resolution dependence. If sub-metre decorrelation is plausible, begin finer.
3. **Separate propagation conditions and scenarios:** fit LOS and NLOS independently (and separate other materially different environments as needed). Avoid mixing distinct statistical populations.
4. **Remove systematic trends before estimating correlation.** For SF, subtract an appropriate mean path-loss model; for DS, ASA, ASD, ZSA and ZSD, work in the relevant logarithmic domain and remove appropriate mean trends. Consider local stationarity and spatial inhomogeneity.
5. **Compute empirical spatial autocorrelation** as a function of separation. For a 2D field, group receiver pairs into distance bins and record the number of pairs in each bin. A variogram-based approach is also possible.
6. **Fit the exponential model** over a justifiable lag range:

   $$
   \hat d_{\mathrm{corr}}=\arg\min_{d_c>0}
   \sum_{k}w_k\left[\hat\rho(d_k)-e^{-d_k/d_c}\right]^2.
   $$

   Choose weights $w_k$ using the reliability of the binned estimates (pair counts alone do not make overlapping pairs independent). Consider confidence intervals via block or region-level bootstrap.
7. **Validate sampling-resolution stability.** Refit using a 0.5 m subset (where available), a 1 m grid, and a coarser downsampled grid (e.g., 2 m). If estimates vary, examine sampling, spatial coverage, detrending, and fitting assumptions.
8. **Report uncertainty and model adequacy.** Include the fitted distance, uncertainty interval, spatial step, geographic extent, lag bins/range, number of regions, environment, and any deviation from the exponential shape.

## 4. What the simulation is actually estimating

- **If LSPs are generated by the standard's stochastic model using a supplied 3GPP correlation distance**, estimating $d_{\mathrm{corr}}$ back from those samples mainly checks the implementation; it is not an independent estimate of an environment-specific correlation length.
- **If LSPs are extracted from deterministic ray tracing or measurements**, fitting yields an empirical, scenario- and environment-dependent correlation distance (conditional on LSP extraction and detrending).
- A deterministic ray tracer does **not** automatically produce the same statistical field, distributions, or exponential covariance assumed by 3GPP. Test whether the exponential is an adequate fit and whether directional anisotropy or nonstationarity matters.

## 5. Distinguish correlation-estimation steps from mobility-update steps

A fine update increment used for tracking a moving receiver, cluster geometry, or phase coherence is a **different requirement** from the spatial sampling interval used to **fit unknown LSP correlation distances**. Specific spatial-consistency procedures in TR 38.901 may impose limits on mobility-update distance, but those should not be conflated with a universal sampling rule for empirically estimating $d_{\mathrm{corr}}$.

## Conclusion

**Use $\Delta d=1$ m as a defensible starting grid for outdoor RT-derived LSPs expected to decorrelate over several to tens of metres; compare against 0.5 m in a representative region and test coarser downsampling.** The fit's reliability depends at least as much on spatial extent, stationarity, preprocessing, and independent spatial coverage as on fine grid resolution. The **$d_{\mathrm{corr}}/5$ to $d_{\mathrm{corr}}/10$** rule is a practical pilot-design heuristic, not a mandate from 3GPP.

## Primary reference

3GPP TR 38.901, version 16.1.0 (2020-11), *Study on channel model for frequencies from 0.5 to 100 GHz*: see Section 7.4.4 (spatial autocorrelation), Section 7.5 and Table 7.5-6 (large-scale parameters and their correlation distances), and Section 7.6.3 (spatial consistency).

Official ETSI PDF: https://www.etsi.org/deliver/etsi_tr/138900_138999/138901/16.01.00_60/tr_138901v160100p.pdf
