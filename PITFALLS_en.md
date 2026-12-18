# Simulation Pitfalls and Fixes

Compiled 2026-11-24 (English translation of `PITFALLS.md`). Grouped by the stage where the problem appeared. Each entry gives the symptom, the cause, the fix and the related scripts.

The most dangerous class is the **silent failure**: the program raises no error and the results look normal, but the numbers are wrong. These entries are marked ⚠️ after the number.

---

## 1. Runtime environment

| # | Symptom | Cause | Fix | Related |
|---|---|---|---|---|
| 1.1 | Sionna crashes mid-run | OptiX cache bug in the local driver 596.08 | Set `OPTIX_CACHE_MAXSIZE=0` before running; the main scripts set it with `os.environ.setdefault` at the top | All RT scripts |
| 1.2 | Typing `python` does nothing or opens the Microsoft Store | On Windows, `python` is a Store placeholder | Always use `D:\Anaconda\envs\sionna\python.exe` | — |
| 1.3 | numpy reports that `ndarray.ptp` does not exist | numpy 2 removed the method | Use `np.ptp(x)` | — |
| 1.4 | A whole batch of scripts lost | They were written to the session scratchpad, which was cleared | Recovered from the conversation log; all scripts now go in the project directory (`scene_audit/`, `vegetation/`, etc.) | `scene_audit/` |

## 2. Scene construction (Blender / Blosm -> Sionna)

| # | Symptom | Cause | Fix | Related |
|---|---|---|---|---|
| 2.1 | Mitsuba export reports "invalid normals!" | After curve-to-mesh conversion, the Blosm area layers (pedestrian squares, green areas, water) contain zero-area faces and zero-length per-corner normals | Run `blender_fix_meshes.py` first (merge vertices, delete degenerate faces, clear custom normals); delete objects that still fail with `blender_find_bad_meshes.py`. Mitsuba reads **per-corner normals**, so checking face normals alone misses them | `blender_*.py` |
| 2.2 | Sionna reports "Only triangle meshes are supported" | The XML contains shapegroups / instances (roads, sidewalks, trees) | `clean_scene_city.py` converts instances to plain ply files, keeping their transforms | `clean_scene_city.py`, `verify_scene.py` item 8 |
| 2.3 ⚠️ | Diffuse path count is always 0, with no error | The material `scattering_coefficient` defaults to 0 | Write S and Kx into the XML; `verify_scene.py` checks for S = 0 | `clean_scene_city.py`, `verify_scene.py` |
| 2.4 ⚠️ | The scattering coefficient is set in the XML but is 0 after loading | When a bsdf id starts with `itu_`, Sionna's `process_xml` clears that bsdf and keeps only type / thickness / color | Do not use the `itu_` prefix for bsdf ids (use facade, roof, etc.) | `clean_scene_city.py` |
| 2.5 ⚠️ | The scene loads, but the EM parameters are placeholders | Material names with spaces or a `.001` suffix are not resolved to ITU materials | Map materials automatically per layer at the XML level instead of renaming by hand; `verify_scene.py` checks each object's `itu_type` | `clean_scene_city.py`, `verify_scene.py` |
| 2.6 ⚠️ | At 20° elevation, 72.6% of the power comes from paths refracted through walls | Sionna's default material thickness is 0.1 m, giving only 7.1 dB concrete penetration loss (29.8 dB at 0.5 m) | Facade 0.5 m, roof 0.2 m, ground-type layers ≥ 2 m; after the fix the through-wall power drops to 0.1% | `clean_scene_city.py`, `sweep_thickness.py` |
| 2.7 ⚠️ | Ground-level paths randomly disappear | Water, green areas, roads and the ground plane all lie at z = 0; with four coplanar layers, which one the SBR ray hits is undefined | Raise the ground-level layers by 3 / 6 / 9 cm so that none are coplanar | `clean_scene_city.py` |
| 2.8 | Clutter detection reports 8 false positives (all real buildings) | Clutter was judged "relative to the whole-scene size", and Paris buildings are split into many small meshes | Use two hard criteria: not a Blosm layer (file name does not start with map) and all three dimensions < 20 m | `verify_scene.py`, `clean_scene_city.py` |
| 2.9 | The Blender default cube is in the scene | Leftover from a new Blender scene | Removed automatically by the same clutter criteria | `clean_scene_city.py` |
| 2.10 | Transmitter / receiver heights placed wrong | The Blender export settings change the vertical axis | `verify_scene.py` takes the axis with the smallest span as vertical and prints it | `verify_scene.py` |
| 2.11 | Waves leak down at the scene edges | OSM has no ground, and the ground plane did not cover all buildings | Add a large enough ground plane by hand; `verify_scene.py` checks coverage | `verify_scene.py` item 7 |
| 2.12 ⚠️ | Points in courtyards are classified as "indoor" | When matplotlib joins the outer ring and inner rings into one compound `Path`, `contains_points` does not treat inner rings as holes | Test the outer ring alone, then exclude each inner ring (`bdtopo_buildings.ring_path`) | `bdtopo_buildings.py` |
| 2.13 ⚠️ | 8.5% of the original scene's "outdoor" UEs fall inside BD TOPO footprints | OSM/Blosm is missing some whole buildings or parts of buildings (a church in region 2, several commercial blocks); about half of these points are > 2 m inside a footprint, the rest are footprint-boundary differences of 1-2 m | When using the BD TOPO scene, re-screen UEs against the new footprints (`ue_recheck.npz`); compare old and new scenes only on points outdoor in both | `bdtopo_buildings.py`, `scene_audit/bdtopo_ue_diag.py` |
| 2.14 ⚠️ | The LiDAR HD MNH has no nodata around the Élysée Palace, but the palace buildings are gone and the area is long, thin triangles | Data in the restricted zone (ZICAD) were deleted and filled by TIN interpolation, without a nodata flag | Restricted zones cannot be found via nodata; inspect a local gradient map (long straight streaks, no texture), outline them by hand and remove them. All 9 tiles checked: inside Paris1 only the Élysée Palace (Matignon is outside the area). The Seine water surface is also interpolated; MNH values of 1-4 m there must not be treated as objects | `scene_audit/lidar_mnh_check.py` |

## 3. UE positions and geometric conventions

| # | Symptom | Cause | Fix | Related |
|---|---|---|---|---|
| 3.1 ⚠️ | One UE gets 99.68% of its power at 60° from paths refracted through the roof | 3 of the first 10 UEs were inside buildings (the only rule was "6-12 m from a wall", which does not guarantee outdoor) | Add an indoor test: a point inside the horizontal projection of any roof triangle is indoor; the 3 points were removed and that whole set of results discarded | `pick_ue_positions.py` |
| 3.2 | Azimuth-dependent conclusions are misplaced | Three azimuth conventions exist: compass (from north, clockwise), scene ENU (from east, counter-clockwise) and Sionna (from east, counter-clockwise, ±180°) | Always convert with `leo_orbit.compass_to_scene()`, which has a five-direction self-test | `leo_orbit.py` |
| 3.3 | Polarization / angle meaning reversed | Reciprocal setup: the UE is the transmitter and the proxy satellite is the receiver | `theta_t` and `phi_t` are UE-side angles, i.e. downlink arrival angles; the micro-grid must be attached to `tx_array` | `snapshot_pipeline.py` |
| 3.4 | Co-rotating circular polarizations come out orthogonal | Circular polarization patterns are conjugate between the transmit and receive ends | Construct the receive end with `side="rx"` | `circular_polarization.py` |
| 3.5 | Elevation and azimuth effects are mixed in axis B | On an offset pass the azimuth keeps changing (with θ_max = 70°, the azimuth changes 46.6° from 10° to 65°) | Use a near-zenith pass (θ_max = 89.99°), with sampling cut off at 80°; the azimuth drifts only 0.81° | `leo_orbit.py` |
| 3.6 | The constructed orbit does not pass exactly through zenith | The formula needs geocentric latitude but the code passed geodetic latitude (about 0.19° apart); SGP4 also adds perturbations | `find_pass` scans the RAAN offset within ±2° to correct it | `leo_orbit.py` |

## 4. Solver settings

| # | Symptom | Cause | Fix | Related |
|---|---|---|---|---|
| 4.1 ⚠️ | Diffraction power is exactly 0 | Only `diffraction=True` was set; `edge_diffraction=True` must be set as well | Turn both on. With them on, diffraction carries 6-23% of the power in NLOS and CL is about 2.2 dB lower; axis B v1 was discarded and rerun as v2 | `recheck_edge_cl.py`, `run_axis_b_v2.py` |
| 4.2 ⚠️ | After pruning, DS collapses from 11.6 ns to 2.1 ns and ASA becomes 0° | Pruning to a 40 dB dynamic range left only 2 of 193,147 paths at 65°; weak far paths contribute heavily to the second moment of DS and to the K-factor | Compute LSPs from all paths, without pruning. Clustering applies its own 40 dB window; the two do not conflict | `snapshot_pipeline.py`, `cluster_tracking.py` |
| 4.3 | The micro-grid runs out of memory immediately | Expanding the micro-grid with a Sionna array inside the solve needs a single 4 GB allocation for 829k paths x 450 ports | Solve a single point first, then synthesize the field with a hand-written narrowband array, accumulating over path chunks; peak memory is independent of the path count | `snapshot_pipeline.py` |
| 4.4 | The hand-written micro-grid differs from Sionna by 5-11 dB | An incoherent sum Σ\|a\|² was compared with a coherent sum \|Σa\|² | Use coherent sums on both sides; read element coordinates directly from Sionna's `normalized_positions`; try both phase sign conventions | `snapshot_pipeline.validate_grid` |
| 4.5 | Long sweeps slow down progressively, up to 6.6x | drjit specializes and keeps new kernels for each path-count size; process memory grew from 598 MB to 1550 MB | Call `gc.collect()`, `dr.flush_malloc_cache()` and `dr.flush_kernel_cache()` every 100 solves, at no cost | `fast_solver.py`, `diag_ramp.py`, `diag_leak.py` |
| 4.6 | Each solve is 25-30% slower than necessary | Every remove / add of a transmitter or receiver triggers a scene rebuild | Create transmitter and receiver once, then only change their coordinates | `fast_solver.py` |
| 4.7 | Timing shows a spurious plateau of about 2 s | JIT compilation on first use of each configuration was counted in the time | Run each configuration 3 times and discard the first | `bench_solver2.py` |
| 4.8 | Reducing the sample count does not save time | About 0.25 s per solve is fixed overhead, nearly independent of the sample count | Use 2e6 samples | `bench_clean.py` |
| 4.9 | Solving many UEs at once exhausts GPU memory | With 4 GB VRAM, 40 UEs x 2e6 samples runs out of memory | Solve in batches | `ntn_elevation_scan.py` |
| 4.10 | A whole sweep is interrupted by one point | In deep shadow, max_depth = 4 finds no paths at all, and taking min of an empty array raises ValueError | Handle zero paths explicitly: record n_full = 0 and NaN for everything else; the analysis side reports the fraction | `fast_solver.lsp` |
| 4.11 | KeyError in batch `np.stack` | Material shares listed only the materials that were hit, so the key set varied between snapshots | List every material, filling 0 for those not hit | `snapshot_pipeline.py`, `fast_solver.py` |
| 4.12 | Mechanism / material shares lost after saving | `np.savez` drops dictionary-typed fields | Also output them as scalar `mech_*` and `mat_*` fields | `snapshot_pipeline.aggregate` |
| 4.13 ⚠️ | Asphalt material share about 99% (real value about 5%) | The material lookup clamped the "no interaction at this depth" sentinel 4294967295 to the largest object id, which happened to be asphalt | Fixed (`_mat_index`, regression test `test_mat_lut.py`); every `mat_asphalt` saved before the fix is invalid, and fig21 no longer plots asphalt | `fast_solver.py`, `test_mat_lut.py` |
| 4.14 | Ray tracing at the true slant range lacks delay precision | In float32, delays of order 2 ms have a resolution of only about 0.25 ns, roughly half a wavelength, which destroys coherent summation | Place the proxy satellite at 20 km; correct absolute loss, delay and Doppler afterwards with the slant range; relative quantities are unaffected | `sweep_proxy.py`, `slant_range.py` |

## 5. Estimators and statistics

| # | Symptom | Cause | Fix | Related |
|---|---|---|---|---|
| 5.1 ⚠️ | Correlation distance severely underestimated (a true 10 m is recovered as 2.51 m) | First-order detrending of each 1D track individually also removes the long-range correlation | Switch to a 2D distance-binned ACF with whole-region planar detrending; validate the estimator on synthetic fields at the real coordinates before running RT | `validate_estimator.py`, `validate_geometry_2d.py` |
| 5.2 | Long correlation distances under-recovered | With a 200 m span, a true 20 m is recovered at only 0.73x | Increase the span and keep the point count: 400 x 400 m regions with 1500 randomly sampled points (random thinning costs no accuracy) | `validate_span.py`, `validate_subsample.py` |
| 5.3 ⚠️ | 70° NLOS gives 7.9 m, which is actually unusable | Too few point pairs: most bins are discarded, and the 1/e crossing is interpolated between two valid bins 14 m apart | Credibility gate: at least 3 valid bins within 10 m and no gap larger than 6 m between adjacent valid bins, otherwise return NaN | `analyze_elev_sweep.py`, `audit_dcorr_bins.py` |
| 5.4 ⚠️ | The LOS state field gives a spurious 3.0 m correlation distance | P(LOS) = 0.01, so only about 20 of 2000 points are LOS, and the normalization p(1−p) amplifies noise | Besides the pair count, also check the sample count of the minority state | `analyze_kappa_azimuth.py` |
| 5.5 | Field judged to be "two-scale" | The sampling design itself makes a single-scale field show two "scales" | Control experiment on a single-scale synthetic field; the conclusion was withdrawn and the field is treated as single-scale | `analyze_twoscale.py`, `diag_twoscale_control.py` |
| 5.6 | Correlation distance may be depressed by Monte Carlo noise | Diffuse scattering is randomly sampled, so the LSPs at the same position jitter when the seed changes | Compare the seed-to-seed jitter with the difference between neighbouring positions and confirm the former is much smaller | `pretest_mc_noise.py` |
| 5.7 | The longer the detrending window, the larger d_corr | The window length itself sets the measured correlation length | Use synthetic-field controls to separate estimator bias from multi-scale structure; final results use whole-region planar detrending | `diag_detrend_window.py`, `diag_window_synth.py` |
| 5.8 | LOS persistence distance too short | Runs truncated at the start or end of a row are systematically short (censoring) | Count only runs closed at both ends within the row | `analyze_los_runlength.py` |
| 5.9 | K-factor raised by about 13 dB | The powers of all four 2x2 polarization components were summed, and the cross-polar components are almost entirely diffuse scattering | Compute K from a single polarization (VV) | `analyze_k_factor.py` |
| 5.10 | Cluster count saturates at 128 | Leader clustering has a 128-cluster cap; 36.7% of snapshots at 10-25° hit the cap | Treat capped values as censored; report only significant clusters with power share ≥ 1% | `cluster_tracking.py`, `analyze_axis_b_v2.py` |
| 5.11 | Cluster count varies strongly with the algorithm | 38.901 is a generative model and prescribes no cluster identification algorithm; three algorithms differ by about 146% | Use the cluster count only for methodological discussion, not as a number to compare with the standard | `compare_clustering.py` |
| 5.12 | Cluster counts at high elevation cannot be explained | Only about 18 paths remain inside the 40 dB window | Use only snapshots with ≥ 500 paths inside the window | `run_clustering_batch.py` |
| 5.13 | Cross-correlation signs disagree with 38.811 | 38.811's SF follows a "gain" convention (NOTE 2), while our CL is a "loss" | Negate cross-correlations involving SF / CL before comparing | `cross()` in `ref_38811.py` |
| 5.14 | Mean CL differs from 38.811 by 13-17 dB | Partly a difference in definitions: we apply no extraction threshold, and the NLOS population is defined differently | After checking each item, absolute CL values are not reported, only trends | `diag_cl_population.py`, `diag_cl_threshold.py` |

## 6. Interpretation and wording

| # | Symptom | Cause | Fix |
|---|---|---|---|
| 6.1 | "About 60% of the buildings have verified heights" | 60.7% is "has height or building:levels (at least one)"; only 13.7% have height | Report 13.7% / 47.3% / 39.3% separately |
| 6.2 | OSM tags and scene mesh heights called "measured" | Neither is a measurement | Use "measured" only for data with an external measurement source (BD TOPO is also only a reference database) |
| 6.3 | "Paris building heights are reliable, no error band needed" | 39% are Blosm defaults, about 3.6 m lower than BD TOPO; ±4 m changes the LOS probability at 30-50° by ±9 percentage points | After switching to BD TOPO heights, the conclusion at 50° even reverses; report LOS probability together with its height sensitivity |
| 6.4 | LOS Doppler 4% lower than 38.811 was suspected to be an error | 38.811 ignores Earth rotation | Showed it is a physical effect by comparing the inertial and rotating frames (`scene_audit/earth_rot.py`); the hypothesis "the pass did not reach zenith" was refuted |
| 6.5 | Four-city LOS probability comparison | `city_plos.py` has a bug (Paris1 gives 78.3%, should be 7.8%) | Results not cited; bug not fixed |
| 6.6 | fig13 mixes LOS and NLOS states at 70° | The state switch threshold is set at 70° | To be decided: truncate at 50°, or split into two lines |

## 7. Tools and code maintenance

| # | Symptom | Cause | Fix |
|---|---|---|---|
| 7.1 | Windows paths in docstrings cause syntax errors | `\u` and `\S` in plain strings are treated as escapes | Use `/` for paths in docs; treat SyntaxWarning as an error when checking |
| 7.2 | Batch replacements do not take effect in some files | Some scripts use CRLF line endings, others LF | Handle each file's own line-ending format before replacing, and check for mixed endings |
| 7.3 | No way to prove "only comments were changed" | — | Back up before editing; afterwards compare each file's syntax tree (with docstrings stripped) against the backup |
| 7.4 | Color variable conflicts between MATLAB scripts | `ntn_colors.m` used `global C` | Use a plain struct `C = struct();` |

---

## General lessons

1. **Run `verify_scene.py` on every new scene, and validate every new estimator on synthetic fields first.** Problems 2.3–2.5 and 5.1 all "run but give wrong results".
2. **Pair every statistic with a control.** This includes synthetic fields, a different seed, a different algorithm and a different data source. In 5.5, 5.11 and 6.3, control experiments overturned the original conclusion.
3. **Do a small pilot before any long sweep.** Check timing, GPU memory, zero-path points and whether key sets are consistent (4.5–4.11).
4. **Store only scalars and arrays in result files.** Do not rely on dictionaries. If per-path data might be needed later, save it (axis B v2 did not, so the clustering comparison had to be rerun).
5. **Keep code in the project directory, not in a temporary directory (1.4).**
