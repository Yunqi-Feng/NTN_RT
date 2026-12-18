# Provenance: which script produced which figure and which number

Two tables. The first maps each figure to the scripts that generated its
data and drew it. The second maps each numerical claim in
`paper_draft_notes.md` to the script that produced it.

Shared modules used throughout:

| Module | Role |
|---|---|
| `fast_solver.py` | Ray-tracing wrapper used by the sweeps (position update, no micro-grid, periodic drjit kernel-cache flush, edge diffraction on) |
| `snapshot_pipeline.py` | Older wrapper, still used where the 225-point micro-grid is needed (K-factor, CP→LP) |
| `leo_orbit.py` | SGP4 orbit, pass sampling, scene↔geodetic conversion |
| `cluster_tracking.py` | Path clustering and inter-snapshot matching |
| `ref_38811.py` | TR 38.811 reference values, machine-read from the PDF with page citations |
| `analyze_elev_sweep.py` | Supplies `one()` — the correlation-distance estimator with the reliability gate; imported by every d_corr consumer |
| `atmosphere.py` | ITU-R P.676 / P.618 / P.681 / P.531 models |

---

## 1. Figures

All eleven are drawn by **`make_figures.py`** (cache in
`results/figures/_cache.npz`, rebuilt with `--recompute`). The table gives
the RT script that produced the underlying data.

| Fig | File | RT data produced by | Data files | Method borrowed from |
|---|---|---|---|---|
| 1 | `fig01_pass_geometry.png` | `run_axis_b_v2.py` | `results/axis_b2/b2_ue00_coarse.npz` | `leo_orbit.py` |
| 2 | `fig02_doppler.png` | `run_axis_b_v2.py` | `results/axis_b2/b2_ue*_coarse.npz` (15) | Doppler and proxy-range rescaling inside `run_axis_b_v2.doppler_from_paths` |
| 3 | `fig03_stationary_time.png` | `run_axis_b_v2.py` | same | `acf_1e()` imported from `analyze_stationary_time.py` |
| 4 | `fig04_los_probability.png` | `run_axis_c.py` + `run_elev_sweep.py` | `results/axis_c/c_az*_el*.npz` (32) + `results/elev_sweep/dcorr_el{10,30,50,70}.npz` | `ref_38811.LOS_PROB` |
| 5 | `fig05_kappa.png` | `run_axis_c.py` + `run_elev_sweep.py` | same as Fig 4 | `analyze_kappa_azimuth.py` (indicator ACF + minority-state gate) |
| 6 | `fig06_dcorr_elevation.png` | (a) `run_elev_sweep.py` (b) `run_axis_c.py` | `dcorr_el{10..80}.npz` / `c_az*_el*.npz` | `analyze_elev_sweep.one()` |
| 7 | `fig07_lsp_means.png` | `run_elev_sweep.py` | `dcorr_el{10..80}.npz` | `ref_38811.LOS` / `.NLOS` |
| 8 | `fig08_mechanism.png` | `run_elev_sweep.py` | same | `fast_solver.lsp()` emits the mechanism and material shares |
| 9 | `fig09_cluster.png` | `run_axis_b_v2.py` | `b2_ue*_coarse.npz` and `b2_ue*_fine{15,45,75}.npz` | `cluster_tracking.py`; lifetime by Little's law as in `analyze_axis_b_v2.py` |
| 10 | `fig10_polarization.png` | XPR: `run_elev_sweep.py` · CP→LP: **`run_axis_b.py` (v1)** | `dcorr_el*.npz` / `results/axis_b/axis_b_ue_*.npz` | `analyze_cp_lp_mismatch.py` |
| 11 | `fig11_azimuth_ratio.png` | `run_axis_c.py` | `c_az*_el*.npz` | `analyze_elev_sweep.one()` |

**Provenance caveat on Figure 10.** The CP→LP panel uses axis-B **v1** data,
because v2 was run without `--grid` and therefore has no 225-point micro-grid
from which the coherent 2×2 matrix can be formed. v1 was run with edge
diffraction **off**. The sensitivity test in `diag_xpr_kx.py` shows the
degree of linear polarisation is insensitive to the depolarisation parameter,
but it has not been re-measured with diffraction enabled. The XPR panel of
the same figure does use diffraction-enabled data.

---

## 2. Numerical results

### Simulation setting (§II)

| Result | Script | Output |
|---|---|---|
| Material table (εᵣ, σ, thickness, S, Kx per material) | `clean_scene_city.py` writes the XML; values read back from the loaded scene | `xml/Paris1/Paris1_sionna.xml` |
| Dominant street orientations 66° / 156° | `diag_street_orient.py` | console |
| Region outdoor fractions and wall distances; rejection of the scene centre | `diag_density.py` | console |
| Scatterers beyond 150 m carry 0.003 % of the power | ad-hoc query over `results/axis_a/axis_a_dd05_el25.npz` PDPs | — |
| Building heights 17.9 m / 30.0 m | `diag_street_orient.py` | console |
| Proxy range ΔDS 0.01 ns against 400 km | `sweep_proxy.py` | — |

### Validation (§II-D)

| Result | Script | Output |
|---|---|---|
| Ray-budget invariance 1.33 / 1.34 / 1.34 m | `diag_raybudget.py` → `diag_raybudget_analyze.py` | — |
| Three polarisation tests, max 0.022 dB | `snapshot_pipeline.validate_grid()` | — |
| 1D estimator recovery curve (0.91× … 0.26×) | `validate_estimator_short.py` | `results/compare_38811/validate_estimator_short.txt` |
| 2D geometry selection | `validate_geometry_2d.py` | console |
| Random thinning costs nothing | `validate_subsample.py` | console |
| **Recovery curve for 400 × 400 m** (1.05 … 0.59) | `validate_span.py` | console |
| Reliability-gate audit, 8 cells withdrawn | `audit_dcorr_bins.py` | `results/compare_38811/audit_bins.txt` |
| Detrend-order robustness | `diag_detrend_order.py` | — |
| ACF bin diagnostics | `diag_acf_bins.py` | — |

### Controls that overturned hypotheses

| Result | Script | Output |
|---|---|---|
| **Window scaling**: a single-scale 8.5 m field reproduces the observed L⁰·⁵ growth | `diag_window_synth.py` | console |
| **Nested variogram**: a single-scale field yields the same two "scales" (2.19 + 65.9 vs 2.14 + 65.6) | `diag_twoscale_control.py` | console |
| Measured window dependence 1.34 → 8.52 m | `diag_detrend_window.py` | `results/compare_38811/diag_detrend_window.txt` |
| Two-scale fit on the merged fine + coarse data | `analyze_twoscale.py` | `results/compare_38811/twoscale.txt` |
| 1D vs 2D estimator on identical data | `diag_1d_vs_2d.py` | — |

### LOS probability (§III-A)

| Result | Script | Output |
|---|---|---|
| Nine-azimuth table, azimuth mean, standard ratios | `analyze_axis_c.py` | `results/compare_38811/axis_c.txt` |
| κ refutation, nine azimuths | `analyze_kappa_azimuth.py` | `results/compare_38811/kappa_azimuth.txt` |
| κ single azimuth + the failed run-length cross-check | `analyze_los_runlength.py` | `results/compare_38811/analyze_los_runlength.txt` |
| LOS-state correlation distance, single azimuth, 8 elevations | `diag_los_state.py` | `results/compare_38811/diag_los_state.txt` |
| Geometric sky-blockage check of the 180° asymmetry | `diag_sky_asym.py` | console |

### Doppler and stationary time (§III-B)

| Result | Script | Output |
|---|---|---|
| Doppler shift / rate / spread / 99 % width, and the uncorrected control | `analyze_axis_b_v2.py` | `results/compare_38811/axis_b_v2.txt` |
| Stationary time (v2 data, diffraction on) | `analyze_axis_b_v2.py` | same |
| Stationary time (v1 data, first computation) | `analyze_stationary_time.py` | — |

### Correlation distance (§III-C)

| Result | Script | Output |
|---|---|---|
| Single azimuth, 8 elevations, LOS and NLOS, with gate | `analyze_elev_sweep.py` | `results/compare_38811/analyze_elev_sweep_full.txt` |
| **Final table: 9 azimuths × 4 elevations, bias-corrected** | `report_dcorr_final.py` | `results/compare_38811/dcorr_final.txt` |
| Azimuth dependence, along-street vs diagonal | `analyze_axis_c.py` | `results/compare_38811/axis_c.txt` |
| K-factor correlation distance | `analyze_k_factor.py` | `results/compare_38811/analyze_k_factor.txt` |
| K-factor aperture sweep | `diag_k_aperture.py` | `results/compare_38811/diag_k_aperture.txt` |

### Cluster birth and death (§III-D)

| Result | Script | Output |
|---|---|---|
| Cluster count, birth and death rate, lifetime | `analyze_axis_b_v2.py` | `results/compare_38811/axis_b_v2.txt` |
| Intra-cluster spreads, single-path fraction, circularity check | `analyze_cluster_params.py` | `results/compare_38811/cluster_params.txt` |
| Clustering self-test (3 synthetic clusters, threshold plateau) | `cluster_tracking.py` run as a script | console |

### Polarisation (§III-E)

| Result | Script | Output |
|---|---|---|
| CP→LP mismatch distribution and the pure-LOS limit | `analyze_cp_lp_mismatch.py` | `results/compare_38811/analyze_cp_lp_mismatch.txt` |
| Single-wall diffuse depolarisation: rotation, geometry-independent | `diag_diffuse_pol.py` | `results/compare_38811/diag_diffuse_pol.txt` |
| Kx sensitivity of XPR mean, XPR d_corr and r | `diag_xpr_kx.py` | `results/xpr_kx_run.log` |
| Edge-diffraction effect on CL, per mechanism | `recheck_edge_cl.py` | console |

### LSP statistics and cross-correlations (§III-F)

| Result | Script | Output |
|---|---|---|
| LSP table in the standard's parameterisation | `lsp_table_sweep.py` | `results/compare_38811/lsp_table_sweep.txt` |
| Full comparison with TR 38.811 (LOS probability, μ/σ, d_corr, cross-correlation) | `compare_vs_38811.py` | `results/compare_38811/compare_vs_38811.txt` |
| Cross-correlation matrix including the XPR row | `analyze_crosscorr.py` | `results/compare_38811/analyze_crosscorr.txt` |
| CL deficit: extraction-threshold explanation ruled out | `diag_cl_threshold.py` | `results/compare_38811/diag_cl_threshold.txt` |
| CL deficit: NLOS-population explanation quantified | `diag_cl_population.py` | `results/compare_38811/diag_cl_population.txt` |
| CL deficit: tree-shadowing explanation ruled out | ad-hoc call of `atmosphere.tree_shadow_db` | — |

### Performance work (not in the paper)

| Result | Script |
|---|---|
| Overhead and batching benchmark | `bench_fast.py`, `bench_clean.py` |
| Stage-by-stage timing, RSS growth located | `diag_ramp.py` |
| Mitigation comparison, `flush_kernel_cache` identified | `diag_leak.py` |
| 1500-iteration confirmation, flat | `confirm_fix.py` |
| Endurance comparison of the two solver wrappers | `test_fast_solver.py` |

---

## 3. RT data inventory

| Directory | Produced by | Files | Solves |
|---|---|---|---|
| `results/elev_sweep/dcorr_el*.npz` | `run_elev_sweep.py` | 8 | 24,000 |
| `results/elev_sweep/fine_el*.npz` | `run_fine_patch.py` | 2 | 8,192 |
| `results/axis_c/` | `run_axis_c.py` | 32 | 64,000 |
| `results/axis_b2/` | `run_axis_b_v2.py` | 60 | 8,760 |
| `results/axis_b/` | `run_axis_b.py` (v1, no edge diffraction) | 15 | ~5,100 |
| `results/axis_a2d/` | `run_axis_a_2d.py` | 1 | 8,032 |
| `results/axis_a/` | `run_axis_a.py` + `diag_raybudget.py` | 6 | ~3,900 |
| `results/xpr_kx/` | `diag_xpr_kx.py` | 2 | 4,000 |

---

## 4. Scripts written but not used for any reported result

`run_fine_k.py` (0.05 m tracks for the K-factor, written but never run),
`plot_dcorr_elev.py` (superseded by `make_figures.py`), and the earlier
single-purpose analysis scripts `analyze_axis_a.py`, `analyze_axis_a2d.py`,
`analyze_axis_b.py`, `analyze_axis_b2.py`, `analyze_dcorr.py`,
`fit_dcorr.py`, `analyze_noise_debias.py`, `diag_threshold.py`, which belong
to the superseded single-azimuth 1D campaign. They are retained for the
record but none of their numbers appear in the draft.

---

## 5. MATLAB figure scripts

Generated by `gen_matlab.py` into
`E:\OneDrive - UGent\my papers\NTN_EuCAP_2027\scripts`.
Each script is self-contained: the plotted arrays are written in
as literals, so no data file is required at plotting time. One
script produces one single-axes figure; curves are distinguished
by colour and line style, and MATLAB default font and default
text interpreter are used throughout. `ntn_colors.m` holds the
shared palette only, so a given parameter keeps its colour across
figures. Each script writes both a vector PDF and a 300 dpi PNG.

| MATLAB script | Content | RT data from | Numbers from |
|---|---|---|---|
| `fig01_pass_elevation.m` | Elevation against time along the pass | `run_axis_b_v2.py` | `leo_orbit.py` |
| `fig02_pass_rate.m` | Satellite angular rate against elevation | `run_axis_b_v2.py` | `leo_orbit.py` |
| `fig03_pass_slant.m` | Slant range against elevation | `run_axis_b_v2.py` | `leo_orbit.py` |
| `fig04_doppler_shift.m` | LOS Doppler shift against elevation | `run_axis_b_v2.py` | `analyze_axis_b_v2.py` |
| `fig05_doppler_rate.m` | Doppler rate against elevation | `run_axis_b_v2.py` | `analyze_axis_b_v2.py` |
| `fig06_doppler_spread.m` | RMS Doppler spread, 99 % width, and the un-rescaled control | `run_axis_b_v2.py` | `analyze_axis_b_v2.py` |
| `fig07_angular_decorrelation.m` | Angular decorrelation distance of four LSPs | `run_axis_b_v2.py` | `analyze_axis_b_v2.py` |
| `fig08_stationary_time.m` | Stationary time of four LSPs | `run_axis_b_v2.py` | `analyze_axis_b_v2.py` |
| `fig09_los_probability.m` | LOS probability, azimuth mean and range, 90 elevations | `scene meshes; validated against run_axis_c.py` | `horizon_los.py` |
| `fig10_los_surface.m` | LOS probability surface over elevation and azimuth | `scene meshes` | `horizon_los.py` |
| `fig11_kappa.m` | LOS-state persistence distance against the tangent law | `run_axis_c.py + run_elev_sweep.py` | `analyze_kappa_azimuth.py` |
| `fig12_dcorr_single_azimuth.m` | Correlation distance, eight elevations, one azimuth | `run_elev_sweep.py` | `analyze_elev_sweep.py` |
| `fig13_dcorr_azimuth_mean.m` | Correlation distance, mean over nine azimuths | `run_axis_c.py` | `analyze_elev_sweep.py` |
| `fig14_lsp_lgds.m` | Delay spread against TR 38.811 | `run_elev_sweep.py` | `lsp_table_sweep.py` |
| `fig15_lsp_lgasa.m` | Azimuth spread of arrival against TR 38.811 | `run_elev_sweep.py` | `lsp_table_sweep.py` |
| `fig16_lsp_lgzsa.m` | Zenith spread of arrival against TR 38.811 | `run_elev_sweep.py` | `lsp_table_sweep.py` |
| `fig17_lsp_cl.m` | Clutter loss against TR 38.811 | `run_elev_sweep.py` | `lsp_table_sweep.py` |
| `fig18_lsp_sfsd.m` | Shadow fading standard deviation against TR 38.811 | `run_elev_sweep.py` | `lsp_table_sweep.py` |
| `fig19_lsp_xpr.m` | Cross-polarisation ratio against TR 38.811 | `run_elev_sweep.py` | `lsp_table_sweep.py` |
| `fig20_mechanism.m` | Power share by interaction mechanism | `run_elev_sweep.py` | `fast_solver.lsp()` |
| `fig21_material.m` | Power share by scatterer material | `run_elev_sweep.py` | `fast_solver.lsp()` |
| `fig22_cluster_count.m` | Number of significant clusters | `run_axis_b_v2.py` | `cluster_tracking.py` |
| `fig23_cluster_birthdeath.m` | Cluster birth and death rate | `run_axis_b_v2.py` | `analyze_axis_b_v2.py` |
| `fig24_cluster_lifetime.m` | Cluster lifetime by Little's law | `run_axis_b_v2.py` | `analyze_axis_b_v2.py` |
| `fig25_cp_lp_mismatch.m` | Circular to linear polarisation mismatch | `run_axis_b.py (v1, no edge diffraction)` | `analyze_cp_lp_mismatch.py` |
| `fig26_azimuth_ratio.m` | Along-street to diagonal correlation-distance ratio | `run_axis_c.py` | `analyze_axis_c.py` |

The Python reference rendering of the same results is
`make_figures.py` (13 PNG files in `results/figures`); it
uses multi-panel layouts, so one Python figure may correspond to
several of the MATLAB scripts above.
