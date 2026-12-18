# Ray-Traced Characterisation of the LEO Satellite-to-Ground Channel in a Dense Urban Environment

> Working notes for the manuscript, organised to the agreed outline.
> All numbers are measured values from this campaign unless marked as a
> reference value from 3GPP TR 38.811 V15.1.0 (2019-06).
> Reference values are machine-read from the PDF with page citations
> (`ref_38811.py`); none are transcribed by hand.
>
> Status markers: **[final]** verified and stable · **[limitation]** reportable
> only as a stated limitation.
>
> Date: 2026-10-12

---

## I. Introduction (not drafted here)

Suggested framing: the contribution is *not* "TR 38.811 is wrong", but a
cell-by-cell audit of which entries of the NTN parameter tables are correct,
which are wrong in value, and which are wrong in **functional form** — i.e.
where the table is missing an independent variable altogether. The campaign
supplies all three categories.

---

## II. Simulation Setting

### II-A. Environment Modelling

A 1.9 km × 1.9 km section of central Paris was imported from OpenStreetMap,
converted to triangle meshes in Blender, and exported to the Mitsuba XML
format used by Sionna RT 2.1.0. Six material classes were assigned
(building facade, roof, ground, asphalt, water, ground vegetation). The
radio material parameters were a scattering coefficient of 0.3, a
cross-polarisation discrimination coefficient of 0.1, and a facade thickness
of 0.5 m. The thickness value is material: with the Sionna default of 0.1 m,
transmission through facades accounted for 72.6 % of the received power,
which is not physical for reinforced-concrete Haussmannian construction.

**Quantitative description of the morphology.** The distribution of
horizontal wall-segment orientations, weighted by segment length, exhibits
two dominant directions at **66°** and **156°** in scene coordinates,
separated by 90°, confirming a regular rectangular street grid. The median
roof height is **17.9 m** and the 90th percentile is **30.0 m**.

Two measurement regions of 400 m × 400 m were selected, centred at scene
coordinates (−380, −600) and (600, 260). Their outdoor point fractions are
52 % and 42 %, with median distances to the nearest wall of 7.6 m and 7.1 m
respectively — values characteristic of the Haussmannian street canyon. The
geometric centre of the scene was examined and **rejected**: it is 98 %
outdoor with a median wall distance of 51.6 m, i.e. open ground rather than
urban fabric.

**Boundary adequacy.** From the stored power-delay profiles, scatterers at
more than 150 m from the receiver contribute a median of **0.003 %** of the
received power (90th percentile 0.08 %). A 150 m margin between the
measurement regions and the scene boundary is therefore sufficient, and no
truncation correction is required.

**[limitation]** Buildings are extruded footprints with flat roofs. The model
contains no sub-metre facade relief, no mansard roofs or cornices, no
balconies, no vehicles and no street furniture. Tree canopy is represented by
a *ground* material rather than by volumetric scatterers, so vegetation
provides no blockage. Section IV returns to the consequences.

### II-B. Coordinate System

The scene uses a local ENU frame; the reference user position (−380, −600, 1.5)
corresponds to 48.85821° N, 2.31871° E. Satellite azimuth is converted from
compass convention by `az_scene = (90 − az_compass + 180) mod 360 − 180`.

**Proxy slant range.** The satellite is placed at a proxy range of 20 km
rather than the true slant range. The purpose is numerical: at a true range
of several hundred kilometres the path delays exceed the resolution of
single-precision floating point by an amount comparable to the delay spread.
The substitution was verified by comparing the extracted delay spread against
a 400 km placement; the difference is **0.01 ns**, against delay spreads of
tens of nanoseconds.

**Doppler angular rescaling.** The proxy range compresses the angular
offsets of individual paths relative to the line of sight by the factor
`R_slant / R_proxy`. The per-path Doppler contribution must therefore be
rescaled,

```
Δu_real = Δu_proxy · (R_proxy / R_slant)
```

Omitting this step inflates the Doppler spread. The measured ratio between
the unscaled and scaled spreads is **≈ 36**, consistent with the geometric
factor, which serves as an end-to-end verification of the correction.

### II-C. Satellite Trajectory

The orbit is constructed with SGP4 (`sgp4init`) and configured as a
near-zenith pass over the reference user position, swept from 10° to 80°
elevation. The azimuth drift over the entire pass is **0.81°**, so the
geometric singularity of the (θ, φ) parameterisation near zenith is avoided
by construction rather than by special handling. The angular rate increases
from **0.136 °/s** at 10–25° to **0.647 °/s** at 70–81°.

Two sampling densities are used:

| Mode | Δθ | Snapshots | Purpose |
|---|---|---|---|
| Coarse | 0.25° | 281 | Doppler, stationary time, LSP |
| Fine | 0.02° | 3 × 101 (15°, 45°, 75° ± 1°) | Cluster birth and death |

The fine windows are necessary, not optional: the cluster birth rate measured
at Δθ = 0.02° is **nine times** that measured at Δθ = 0.25°, because the
coarse step steps over short-lived clusters entirely.

### II-D. Validation

This subsection is recommended as a distinct part of the paper. Every novel
claim below rests on the estimator being unbiased at the relevant scale, and
three of the controls described here **overturned hypotheses the authors had
previously adopted**. Reporting them strengthens rather than weakens the
result, because it demonstrates that the criteria used are capable of
falsification.

**Ray-budget convergence.** The correlation distance is invariant across a
16-fold change in ray budget: 0.5 × 10⁶, 2 × 10⁶ and 8 × 10⁶ samples per
source give 1.33, 1.34 and 1.34 m respectively, while the median path count
rises from 11,828 to 186,480.

**Polarisation chain.** Three tests were performed: a free-space line-of-sight
case (the 2 × 2 matrix must be diagonal after basis rotation), a
circular-to-linear case (the mismatch must be exactly 3 dB), and a
single-wall incidence sweep (the reflection coefficients must follow the
analytic Fresnel curves, with a Brewster null appearing in one polarisation
only). Maximum deviation **0.022 dB**.

**Estimator recovery curves.** Synthetic Gaussian fields of known correlation
length were generated on the *actual* receiver coordinates and passed through
the identical extraction chain. For the 400 m × 400 m geometry with 1500
points per region:

| True d_corr [m] | 7 | 10 | 20 | 30 | 40 | 50 | 70 |
|---|---|---|---|---|---|---|---|
| Recovery ratio | 1.05 | 0.93 | 0.92 | 0.85 | 0.75 | 0.71 | 0.59 |

The curve saturates above ≈ 50 m: true values of 50 m and 70 m both read
35–45 m and cannot be distinguished at this span.

**Reliability gate.** An estimate is accepted only if the distance-binned
autocorrelation has at least three valid bins within 10 m and no gap between
consecutive valid bins exceeding 6 m. Applying the gate to the full elevation
sweep **withdrew eight cells** (all four LSPs at 70° and 80° in the NLOS
state), where the 1/e crossing had been interpolated across gaps of 14 m and
85 m respectively. A second gate requires at least 100 samples in the
minority state; it withdrew one further cell in which only 14 of 2000
positions were in the line-of-sight state.

**Controls that overturned working hypotheses.** Three are reported in the
relevant subsections: the persistence-distance law (III-A), the apparent
support dependence of the correlation distance, and the apparent two-scale
structure (both III-C).

---

## III. Satellite-to-Ground Channel Characteristics

### III-A. LOS Probability

Nine satellite azimuths were simulated at four elevations with 2000
receiver positions each. Azimuths 66°, 156°, 246° and 336° are aligned with
the street grid; 21°, 111°, 201°, 291° and 206° lie diagonally.

| | 10° | 30° | 50° | 70° |
|---|---|---|---|---|
| Azimuth mean (RT) | 11.0 % | 35.4 % | 55.8 % | 78.8 % |
| Azimuth spread (pp) | 22.1 | 23.9 | 13.8 | 6.1 |
| TR 38.811 Table 6.6.1-1 | 28.2 % | 39.8 % | 53.7 % | 73.8 % |
| Standard / measured | **2.57** | **1.12** | **0.96** | **0.94** |

**[final]** The standard is accurate at and above 30°, and overestimates the
line-of-sight probability at 10° by a factor of 2.57. The azimuth spread at
10° and 30° (22–24 percentage points) is **larger than the discrepancy with
the standard**, so for a single user trajectory the street orientation is a
stronger determinant of visibility than the elevation curve. Along-street
azimuths give 11.5–22.8 % at 10° against 0.7–14.0 % for diagonal ones.

**Refutation of the tangent persistence law.** A widely cited empirical model
expresses the line-of-sight persistence distance as κ(θ) = κ₀ tan θ, with
κ₀ = 28 m for dense urban, predicting growth by a factor of **15.6** between
10° and 70°. The correlation distance of the binary line-of-sight indicator
field was measured directly, using the normalised indicator autocorrelation
ρ(d) = [E(b_i b_j) − p²] / [p(1 − p)] without detrending, for which the 1/e
crossing equals κ under a two-state Markov assumption.

| | 10° | 30° | 50° | 70° |
|---|---|---|---|---|
| Measured (9-azimuth mean) | 34.1 m | 36.7 m | 31.5 m | 24.4 m |
| κ(θ) = 28 tan θ | 4.9 m | 16.2 m | 33.4 m | 76.9 m |
| Measured / predicted | 6.90 | 2.27 | 0.95 | 0.32 |

**[final]** The measured persistence distance is approximately constant at
24–42 m. The four azimuths with full elevation coverage give 10°→70° ratios
of 0.57, 0.66, 0.74 and 1.24 against the predicted 15.6, and the along-street
and diagonal groups agree in direction, so the refutation is not an artefact
of street orientation. The low-elevation end is robust to span bias, which
can only shorten an estimate; the high-elevation end is span-limited in
magnitude but not in direction.

This result **inverts a common argument**. It is frequently reasoned that,
because the line-of-sight *state* has a strong measured elevation dependence,
the LSP correlation distances cannot legitimately be elevation-independent.
The present data indicate the opposite: the state process is approximately
elevation-independent, whereas the LSP correlation distances are not
(Section III-C).

### III-B. Doppler Shift and Stationary Time

Fifteen outdoor user positions were simulated over 281 snapshots each, with
edge diffraction enabled.

| Elevation band | 10–25° | 25–40° | 40–55° | 55–70° | 70–81° |
|---|---|---|---|---|---|
| Doppler shift [kHz] | 42.14 | 37.23 | 29.78 | 20.30 | 11.31 |
| Doppler rate [Hz/s] | −31.6 | −107.6 | −235.5 | −383.3 | −482.6 |
| **Doppler spread [Hz]** | **0.065** | 0.117 | 0.145 | 0.163 | 0.154 |
| 99 % spectral width [Hz] | 0.386 | 0.663 | 0.509 | 0.599 | 0.686 |

**[final]** The shift and the rate are geometric quantities determined by the
orbit. The spread is a channel quantity; it rises with elevation by a factor
of 2.5 and remains below 0.2 Hz throughout, i.e. three to four orders of
magnitude below the shift.

**Stationary time.** Because the user is quasi-static, decorrelation along a
pass is driven by satellite motion. The stationary time is obtained as
T = Δθ_corr / (dθ/dt), where Δθ_corr is the 1/e crossing of the LSP
autocorrelation in the elevation variable.

| | 10–25° | 25–40° | 40–55° | 55–70° | 70–81° |
|---|---|---|---|---|---|
| dθ/dt [°/s] | 0.136 | 0.259 | 0.413 | 0.560 | 0.647 |
| CL | 1.17° / **8.6 s** | 1.44° / 5.5 s | 1.16° / 2.8 s | 1.45° / 2.6 s | 1.17° / **1.8 s** |
| lgDS | 1.20° / 8.8 s | 1.23° / 4.7 s | 1.16° / 2.8 s | 1.18° / 2.1 s | 0.90° / 1.4 s |
| Doppler spread | 1.08° / 8.0 s | 1.43° / 5.5 s | 1.20° / 2.9 s | 1.22° / 2.2 s | 0.91° / 1.4 s |

**[final]** The angular decorrelation distance is nearly invariant — 0.84° to
1.45° across five elevation bands and five parameters. The entire reduction
of the stationary time from 8.6 s to 1.8 s is attributable to the 4.8-fold
increase of the angular rate, not to any change in the channel itself. This
is a structural difference from terrestrial models, in which the stationary
time is set by user velocity.

### III-C. Correlation Distance

#### Extraction protocol

The measured correlation distance depends on the measurement support. The
protocol must therefore be declared with the result; the following was used
throughout.

| Item | Value |
|---|---|
| Region span | 400 m × 400 m, two independent regions |
| Sampling | 2 m master grid, randomly thinned to 1000–1500 points per region |
| Detrending | First-order plane fitted over the whole region |
| Binning | 2 m, minimum 300 point pairs per bin |
| Criterion | 1/e crossing of the autocorrelation, linearly interpolated between bins |
| Gates | ≥ 3 valid bins within 10 m; gaps ≤ 6 m; ≥ 100 minority-state samples |
| Bias correction | Recovery curve of Section II-D |

Random thinning to 25 % of the master grid was verified not to degrade the
estimate (recovery 1.08 and 0.99 at true values of 7 m and 10 m, against
1.02 and 0.96 for the full grid), because distance-binned estimation does not
require a regular lattice.

#### Support dependence of the estimate — a methodological result

Applying a first-order detrend over a window of length L removes all
structure at scales comparable to and above L. Consequently the estimate
grows with L even for a single-scale field.

| Detrend window L [m] | 20 | 30 | 44 | 60 | 100 | 200 |
|---|---|---|---|---|---|---|
| Measured CL d_corr [m] | 1.34 | 1.44 | 1.71 | 1.94 | 3.00 | 4.47 |
| Single-scale synthetic, true 8.5 m | 1.50 | 1.76 | 1.93 | 2.23 | 3.17 | 4.76 |

**[final]** A synthetic field with a *single* exponential correlation length
of 8.5 m, evaluated on the identical receiver coordinates, reproduces the
measurement to within 10 % at every window, with log-log slopes of 0.51
against 0.55. The observed growth therefore carries no information about the
field; it is a property of the estimator.

The same underlying field yields estimates from **1.34 m to 8.52 m**, a
factor of 6.4, depending only on the detrending support. This quantifies why
reported LSP correlation distances in the literature are scattered, and the
recovery curves supplied here permit conversion between protocols.

#### Test and rejection of a two-scale hypothesis

The support dependence initially suggested that the LSP field possesses two
distinct correlation scales, which a single-exponential spatial-consistency
model could not represent. This hypothesis was tested by merging a dense
0.5 m sub-sampling (three 20 m × 20 m patches, 4096 points) with the 2 m
regional grid, detrending jointly over the whole region, and fitting a nested
variogram

```
γ(h) = s₁ [1 − exp(−h/d₁)] + s₂ [1 − exp(−h/d₂)]
```

against a single-component model, with model choice by AIC. The measurement
at 20° in the NLOS state favoured two components with d₁ = 2.14 m and
d₂ = 65.6 m.

A control was then run in which synthetic **single-scale** fields were
generated on the same merged coordinates and passed through the identical
fit.

| Field | Single-component d [m] | Two-component d₁ + d₂ [m] | AIC selects two |
|---|---|---|---|
| Measured CL | 6.7 | **2.14 + 65.6** | yes |
| Synthetic, true 2.0 m | 1.9 | 1.67 + 94.6 | 2 of 8 |
| Synthetic, true 8.5 m | 10.0 | **2.19 + 65.9** | 3 of 8 |
| Synthetic, true 20.0 m | 29.5 | 1.74 + 72.9 | 2 of 8 |

**[final]** A single-scale field of 8.5 m reproduces the two fitted "scales"
to within 2 %. The recovered values of d₁ ≈ 2 m and d₂ ≈ 66–95 m are
artefacts of the sampling design — the former tracking the grid pitch, the
latter a fixed fraction of the region size — and appear at the same positions
for three different true values. The two-scale hypothesis is **rejected**,
and the field is consistent with a single correlation scale.

#### Correlation distance values

Azimuth-averaged over nine azimuths and bias-corrected with the recovery
curve. The state is selected by elevation: at 70° only ~480 of 2000 positions
are in the NLOS state, which fails the reliability gate, so the LOS state is
reported there.

| LSP | 10° NLOS | 30° NLOS | 50° NLOS | 70° LOS | TR 38.811 |
|---|---|---|---|---|---|
| CL (≈ SF) | **26.1** (16.0–28.9) | **12.6** (7.2–16.6) | **7.6** (6.5–10.5) | 4.7 (3.9–7.1) | 50 / 37 |
| lgDS | **16.5** (12.9–19.5) | **20.6** (12.9–25.3) | **18.3** (11.2–22.8) | **≳ 50** (37.2–40.8) | 40 / 30 |
| lgASA | **12.9** (7.6–20.0) | **10.1** (4.5–17.8) | **7.3** (5.2–9.4) | 6.3 (5.0–7.3) | 50 / 15 |
| lgZSA | **24.7** (15.8–26.1) | 4.9 (3.9–7.3) | **7.9** (2.6–12.0) | 3.5 (2.8–4.4) | 50 / 15 |

Bold entries are bias-corrected; the remainder lie below the 7 m lower limit
of the calibration for this geometry, where the recovery ratio is close to
unity and the correction is in any case small. Parentheses give the range
over the nine azimuths. The 70° delay-spread entry is reported as a lower
bound because a measured 39.4 m lies in the saturation region of the recovery
curve, where true values of 50 m and 70 m are indistinguishable.

**[final]** The correlation distances are of order **5–26 m**, a factor of
**2 to 7** below the values tabulated in TR 38.811. The single exception is
the delay spread in the line-of-sight state at 70°, which **exceeds** the
tabulated value. The spread across azimuths (a factor of 2.3 for CL and 4.0
for ASA at 30°) is comparable to the discrepancy with the standard and must
be reported alongside the mean.

#### Elevation dependence

Three qualitatively distinct behaviours are observed. The table below gives
the azimuth-averaged, bias-corrected values in the NLOS state; the
single-azimuth eight-elevation sweep is shown alongside for the shape.

| LSP | 10° | 30° | 50° | max/min (9 az.) | max/min (1 az., 6 elev.) | Shape |
|---|---|---|---|---|---|---|
| **lgDS** | 16.5 | 20.6 | 18.3 | **1.23** | 1.10 | **flat** |
| lgASA | 12.9 | 10.1 | 7.3 | 1.59 | 1.96 | monotone decreasing |
| **CL** | 26.1 | 12.6 | 7.6 | **2.95** | 4.62 | **monotone decreasing** |
| **lgZSA** | 24.7 | 4.9 | 7.9 | **≈ 4.4** | 6.08 | **U-shaped, minimum at 30°** |

**[final]** All three shapes survive azimuth averaging over nine azimuths, so
the elevation dependence is **not conditional on the street orientation**.
The ranges are smaller after averaging, as expected when extremes across
azimuths are averaged out.

The delay-spread correlation distance is **constant to within 23 %** across
the measured elevations, so the elevation-independent assumption of the
standard is correct in form for this parameter and only the value requires
revision. The zenith angular spread is **U-shaped** with a minimum near 30°,
so for this parameter the standard is wrong in functional form, not merely in
value. The clutter loss decreases monotonically by a factor of about three.

The single-azimuth sweep at eight elevations, retained for the finer
elevation resolution, gives the same shapes: lgDS 15.2–16.7 m (1.10),
lgASA 5.6–10.9 m (1.96), CL 28.0 → 6.1 m (4.62), and lgZSA 24.8 → 4.1 →
12.0 m (6.08) with its minimum between 30° and 40°.

#### Azimuth dependence

At 30° the four parameters respond coherently to the satellite azimuth
relative to the street grid, along-street divided by diagonal:

| lgASA | CL | lgZSA | lgDS |
|---|---|---|---|
| **2.72** | 1.54 | 1.39 | 1.26 |

**[final]** No consistent pattern is present at 10°, 50° or 70° (ratios
scattered between 0.62 and 1.44). The street-grid orientation is an
independent variable that has no counterpart in the parameter tables of
TR 38.811, which are indexed only by scenario, state and parameter.

#### Rician K-factor

**[final]** The correlation distance of the K-factor is **below 0.5 m**,
equivalently 2.7 wavelengths at 2 GHz. The value is insensitive to the
micro-grid aperture over a sevenfold range (0.286 m to 2.0 m gives 0.35 m to
0.41 m), so it is not an artefact of spatial averaging; the bound is set by
the 0.5 m receiver spacing. Since K decorrelates on essentially the
small-scale fading scale, it does not behave as a large-scale parameter in
this environment, which plausibly explains why TR 38.811 lists the NLOS entry
as not available.

### III-D. Cluster Birth and Death

Paths were clustered at each snapshot using a normalised distance in
(delay, azimuth, zenith) space, with the normalisation scales taken from the
intra-cluster spreads of TR 38.811 itself (3.9 ns, 11°/15°, 7°), so that the
resulting cluster count is directly comparable with the tabulated N. Clusters
were tracked between consecutive snapshots by nearest-centroid matching, and
only clusters carrying at least 1 % of the windowed power were tracked.

| Elevation band | 10–25° | 25–40° | 40–55° | 55–70° | 70–81° |
|---|---|---|---|---|---|
| Significant clusters, median | 5 | 4 | 3 | 2 | 2 |
| Significant clusters, mean | 9.4 | 6.1 | 4.7 | 3.6 | 3.8 |
| Interquartile range | 3–17 | 3–6 | 2–4 | 2–3 | 2–3 |
| Births per 0.25° | 1.72 | 0.52 | 0.20 | 0.13 | 0.04 |
| Deaths per 0.25° | 1.85 | 0.50 | 0.27 | 0.11 | 0.05 |

TR 38.811 specifies N = 4 for NLOS and N = 3 for LOS in this scenario.

**[RETRACTED]** An earlier version of these notes reported that the
significant-cluster count "agrees with the standard to within ±1 across the
whole elevation range". That statement rested on the median; the mean of the
same data is 9.4 at low elevation, or 2.4 times the tabulated N, and the
interquartile range at 10–25° spans 3 to 17. The count is too dispersed and
too sensitive to the choice of statistic for either the agreement or the
disagreement to be asserted.

**Algorithm sensitivity.** Because TR 38.901 Clause 7.5 is generative — its
Steps 5 to 7 *generate* cluster delays, powers and angles from prescribed
distributions — the standard specifies no procedure for *identifying*
clusters in measured or simulated data, and the tabulated N originates from
external campaigns whose clustering method it does not record (NOTE 9:
"based on a limited data"). The per-path data were therefore re-dumped
(`dump_paths_b.py`, 5 UEs × 281 snapshots, 4.3–15.0 M paths per UE) and the
same path lists were clustered by three algorithms from the channel
literature, sharing the same 40 dB window, the same normalised (MCD)
coordinates and the same 1 % significance threshold.

| Mean significant clusters, window ≥ 500 paths | 17.5° | 32.5° | 47.5° | 62.5° | 75.5° |
|---|---|---|---|---|---|
| Leader (power-ordered, bounded radius) | 17.3 | 10.2 | 16.5 | 15.0 | 15.7 |
| DBSCAN (ε = 2.5, minPts = 4) | 4.6 | 2.5 | 2.5 | 1.0 | 1.0 |
| KPowerMeans (K by weighted Calinski–Harabasz) | 7.8 | 9.1 | 7.6 | 4.3 | 4.0 |
| TR 38.811, N (NLOS) | 4 | 4 | 4 | 4 | 4 |

**[final]** The count is not an algorithm-independent quantity. Over the 405
snapshots in which the 40 dB window retains more than 500 paths, the three
algorithms differ by a median of 12 clusters, 146 % of their mean, and by a
factor of 3.8 between the extremes at the lowest elevation. The direction of
the elevation dependence is not preserved either: the leader count is flat
across the pass (17.3 to 15.7, slope +0.011 per degree) while DBSCAN falls by
4.6× and KPowerMeans by 1.9×.

**[final]** The apparent decay of the unrestricted count tracks the rise in
LOS probability, not a change in cluster structure. Once a dominant direct
ray appears, a median of only 18 paths remain within 40 dB of the peak out of
up to 187 000 solved, so there is nothing left to cluster; restricting
attention to snapshots where clustering is meaningful removes the trend
entirely under the leader algorithm.

**[final]** DBSCAN is unsuitable for this data and is reported only as a
reference point: once the link is LOS it labels the dominant direct ray as
noise, because that ray is isolated in the MCD space and has fewer than
minPts neighbours. At 72° and 78° elevation 99.7 % of the received power is
assigned to the noise label. Sweeping ε over 1.5–4.0 does not change this.

**[final]** The turnover rate falls by a factor of 40 from low to high
elevation. This is a ratio within one algorithm and one threshold, so it is
less exposed to the sensitivities above than the absolute count, but it
inherits the same regime transition and should be read as tracking the LOS
fraction.

**Recommendation for the paper.** Report the methodological finding rather
than a measurement of N: the number of clusters is not empirically
well-defined at the precision at which TR 38.811 tabulates it, and agreement
or disagreement with N = 3–4 cannot be established without first
standardising an identification procedure. See Figure 28.

**Cluster lifetime.** Lifetimes were obtained from the fine windows by
Little's law, mean lifetime = mean cluster count / birth rate, which is
insensitive to censoring. The naive alternative — the median lifetime of
tracks that begin and end inside the window — is strongly biased, because the
censored tracks are precisely the long-lived ones; at 75° elevation 81 % of
tracks are censored and the naive median collapses to the sampling step.

| Window | Mean clusters | Births per degree | Lifetime | Surviving the 2° window |
|---|---|---|---|---|
| 15° | 8.89 | 65.7 | 0.135° / **1.13 s** | 1 % |
| 45° | 6.11 | 7.1 | 0.865° / **2.23 s** | 35 % |
| 75° | 3.80 | 2.7 | 1.407° / **2.17 s** | 63 % |

**[final]** Clusters turn over two to five times faster than the aggregate
statistics decorrelate (lifetimes of 1.1–2.2 s against stationary times of
1.8–8.6 s).

**Intra-cluster spreads.** The clustering radius constrains the recoverable
spread from above; the measured values occupy only 9–43 % of that bound, so
they are informative rather than algorithmic.

| Elevation band | Intra-cluster DS [ns] | Intra-cluster ASA [°] | Intra-cluster ZSA [°] |
|---|---|---|---|
| 10–25° NLOS | 3.87 | 5.94 | 4.00 |
| 40–55° NLOS | 4.03 | 8.90 | 3.63 |
| 70–81° NLOS | 4.21 | 14.60 | 4.14 |
| TR 38.811 | 3.9 | 15 | 7 |

**[final]** In the NLOS state the intra-cluster delay spread matches the
standard within ±25 % at every elevation, and the azimuth spread converges to
the tabulated value at high elevation. The zenith spread is consistently
about half the tabulated value.

**[final]** In the LOS state the cluster concept has no counterpart: the
fraction of single-path "clusters" rises from 54 % at 25–40° to **84 %** at
70–81°, and even the multipath clusters have intra-cluster spreads of
0.05–0.10 ns and 0.4–0.9°, one to two orders of magnitude below the tabulated
values. At high elevation under line-of-sight the channel consists of a few
discrete rays that are isolated in the delay–angle domain, and a clustered
description is not appropriate.

**[limitation]** Without a power threshold the total cluster count exceeds the
storage cap of 128 in 37 % of low-elevation snapshots (verified over all 15
UEs: 36.7 % in the 10–25° band, 15.9 % overall); those counts are censored
and excluded. Only the significant-cluster statistics are reported, and those
are unaffected — the largest significant count observed anywhere in the
dataset is 29.

### III-E. Polarisation

Transmit and receive ends are modelled as single-element dual-polarised
isotropic antennas, so the recorded 2 × 2 coefficient matrix is the
polarimetric transfer matrix rather than a scalar projection, and arbitrary
antennas can be applied in post-processing.

#### Circular-to-linear mismatch

With a right-hand circularly polarised satellite and a linearly polarised
handset at attitude ψ, the mismatch factor is

```
m(ψ) = ½ + A cos 2ψ + B sin 2ψ,
A = (|e₁|² − |e₂|²) / 2|e|²,   B = Re(e₁ e₂*) / |e|²
```

so that the mean over a uniformly distributed attitude is **exactly ½,
i.e. 3.01 dB, independently of the channel**. The dispersion is governed
entirely by r = (A² + B²)^½, the degree of linear polarisation of the
arriving field; r = 0 corresponds to circular polarisation and r = ½ to
linear.

| LOS power fraction | r | Best attitude | Worst attitude |
|---|---|---|---|
| No LOS | 0.447 | 0.23 dB | **12.79 dB** |
| 50–70 % | 0.395 | 0.48 dB | 9.77 dB |
| 70–90 % | 0.355 | 0.68 dB | 8.38 dB |
| 90–99 % | 0.064 | 2.49 dB | 3.61 dB |

**[final]** The fixed 3 dB allowance of TR 38.811 is exactly correct as a
mean. What the standard omits is the dispersion: in the NLOS state the
arriving field is close to fully linearly polarised, and the loss ranges from
0.2 dB to 12.8 dB depending on handset attitude. The 3 dB value is therefore
adequate for average link budgets and optimistic by about 10 dB for outage
and margin design. The monotone dependence of r on the LOS power fraction
provides an empirical parameterisation. The near-pure-LOS row doubles as a
validation: r collapses to 0.064 and the range narrows to 2.49–3.61 dB about
the analytic 3.01 dB.

#### Cross-polarisation ratio

**[final]** In the LOS state the XPR agrees with TR 38.811 to **0.07 dB** at
10° (24.33 dB against 24.40 dB) and follows the same declining trend with
elevation. This regime is dominated by the direct and specularly reflected
paths, for which the Fresnel and UTD dyadics are rigorous.

**[limitation]** In the NLOS state, where diffuse scattering dominates, the
XPR is 10–13 dB below the tabulated values. Part of this is attributable to
the depolarisation parameter of the ray tracer; see below.

#### Fidelity of the diffuse depolarisation model

The diffuse depolarisation of the ray tracer is implemented as the Jones
matrix

```
[ √(1 − Kx)   −√Kx    ]
[   √Kx       √(1 − Kx) ]
```

that is, a rigid rotation by arcsin √Kx with Kx a scalar material constant.
A single-wall experiment confirms the three structural consequences: the
cross-polarisation ratio equals 10 log₁₀[(1 − Kx)/Kx] **identically at five
different incidence and scattering geometries**; the matrix satisfies
HᴴH ∝ I exactly; and a purely linear incident field emerges purely linear
(r = 0.5000). A single diffuse scattering event therefore rotates the
polarisation but does not depolarise it, and carries no information about the
scattering geometry.

**[limitation]** This is structurally inequivalent to effective-roughness
formulations in which the scattered polarisation vector is determined by the
interaction geometry. No calibration of a scalar can reproduce a
geometry-dependent vector.

**Sensitivity bound.** To quantify the consequence, the entire 2000-position
set at 30° was re-simulated with Kx reduced from 0.1 to 0.00415, the value
that matches the tabulated NLOS XPR. A twenty-four-fold change of Kx, which
changes the per-event XPR by 14.3 dB:

| Quantity | Kx = 0.1 | Kx = 0.00415 | Change |
|---|---|---|---|
| Aggregate NLOS XPR | 8.88 dB | 11.95 dB | +3.07 dB |
| Degree of linear polarisation r | 0.397 | 0.397 | −0.001 |
| XPR correlation distance | 18.7 m (3.7–23.0) | 14.8 m (10.9–23.8) | CIs overlap |
| CL correlation distance (control) | 11.12 m | 11.11 m | 1.00 |
| lgDS correlation distance (control) | 16.88 m | 16.81 m | 1.00 |

**[final]** The aggregate XPR is dominated by *geometric* depolarisation —
the differing local bases of paths arriving from different directions, and the
TE/TM asymmetry of specular reflection — with the scalar rotation
contributing only about 3 dB. The correlation distance of the XPR and the
degree of linear polarisation are **insensitive** to the parameter; the
controls confirm the test itself is clean. The spatial statistics of the
polarisation are therefore physical results, while the absolute NLOS XPR
level is calibrated by an uncalibrated input and should be reported as such.
After calibration a discrepancy of 7.8 dB remains, of the same origin as the
clutter-loss deficit discussed in Section IV.

### III-F. Large-Scale Parameter Statistics and Cross-Correlations

Reported for completeness and as a validation of the multipath geometry.

**[final]** The means of lgDS, lgASA and lgZSA agree with TR 38.811 to within
**0.02–0.14 in log₁₀** at elevations of 30° and above, in both states. The
standard's own lgASA entry at 10° carries a standard deviation of 1.60, so the
larger discrepancy there is within its stated uncertainty.

**[final]** The cross-correlation lgDS–lgASA is 0.45–0.49 across four
elevations against a tabulated 0.6. The remaining entries agree in sign at
40° and deviate at 10°, the same pattern as the correlation distances. The
XPR row, absent from the standard, is supplied: its correlation with the
clutter loss falls from −0.81 at 10° to +0.08 at 40°.

**[limitation]** The clutter loss is **14–17 dB below** the tabulated values.
Three candidate explanations were tested and rejected: a receiver dynamic
range limit (a 20 dB window retains 97 % of the power and changes the clutter
loss by 0.1 dB); a difference in the definition of the NLOS population
(matching the standard's LOS probability by quantile accounts for 0.8–3.7 dB);
and absent tree shadowing (the ITU-R P.681 term decreases with elevation and
vanishes by 50°, whereas the deficit increases with elevation). The residual
10–15 dB is attributed to the geometric idealisation of the scene described
in Section II-A.

---

## IV. Discussion: Implications for TR 38.811

Organised by the table entry requiring revision rather than by physical
quantity.

| Entry | Finding | Recommendation |
|---|---|---|
| LOS probability (Table 6.6.1-1) | Accurate ≥ 30°; 2.57× too high at 10°; azimuth spread 22 pp | Revise the low-elevation values; **add street orientation as a variable** |
| Correlation distance, DS | Constant assumption **correct**; value too large | 40 m → ≈ 17–21 m |
| Correlation distance, ZSA | **U-shaped**, factor 6.1 | Replace the constant by a function of elevation |
| Correlation distance, SF | Monotone, factor 4.6 | Replace the constant by a function of elevation |
| Correlation distance, K (NLOS) | Listed as N/A | Report as **< 0.5 m**; note that K is not a large-scale parameter here |
| Correlation distance table | No XPR row | **Add XPR**; the value is insensitive to the depolarisation parameter |
| Cross-correlation matrix | No XPR row; entries accurate at 40°, deviating at 10° | Add XPR; consider elevation dependence |
| Cluster count N | **Not algorithm-independent**: 17.3 / 4.6 / 7.8 from three algorithms on identical data | **Report the methodological gap, not a value** |
| Intra-cluster spreads | DS matches; ZSA about half | Revise ZSA |
| Cluster model under LOS | 84 % single-path at high elevation | **Replace the clustered description by discrete rays** |
| Polarisation mismatch (3 dB) | Correct as a mean; dispersion absent | Add an attitude distribution parameterised by LOS power fraction |
| Spatial consistency procedure | Inherited unchanged from the terrestrial model; never validated for NTN | Single exponential is adequate; the **protocol** must be specified |

Two framing points deserve emphasis. First, the tables fail in three distinct
ways — a correct form with an incorrect value (DS), an incorrect functional
form (ZSA, SF), and a missing independent variable (street orientation) — and
distinguishing among them is more useful to an implementer than a global
rejection. Second, the ray tracer is reliable for *relative* and *structural*
quantities (correlation distances, cross-correlations, angular and delay
statistics, cluster structure) and unreliable for the *absolute* clutter loss;
the scope of what a deterministic model of this kind can contribute should be
stated explicitly rather than left implicit.

---

## V. Conclusion

Limitations that belong in the conclusion rather than in a footnote:

1. **Absolute clutter loss is not reportable.** The deficit of 14–17 dB
   survives all tested explanations and is attributed to geometric
   idealisation of the building stock. Absolute path loss should continue to
   be taken from measurement-based models.
2. **Elevation resolution and azimuth averaging are not simultaneous.** The
   azimuth-averaged values rest on nine azimuths at four elevations; the
   finer eight-elevation resolution rests on a single diagonal azimuth. The
   three trend shapes agree between the two, but a nine-azimuth
   eight-elevation grid was not computed.
3. **Long correlation scales are bounded, not resolved.** The recovery curve
   saturates above 50 m, so values in that range can only be reported as lower
   bounds. Resolving them requires a scene containing a uniformly dense
   district of roughly 1.5 km extent; in the present scene the dense fabric
   lies at the periphery and the centre is open ground.
4. **Diffuse depolarisation is not physically parameterised.** Its influence
   is bounded at 3 dB on the aggregate XPR and is negligible for the
   correlation distance and the degree of polarisation, but the absolute NLOS
   XPR carries this dependence.
5. **The 180° azimuth asymmetry is real and partly an artefact.** Opposite
   azimuths differ because the measurement regions are off-centre, so
   outward-looking azimuths see less clutter. Reported azimuth spreads are
   therefore upper bounds.

---

## Figures required

| # | Figure | Source data | Why it is needed |
|---|---|---|---|
| 1 | Scene overview, top view, with the two 400 m regions, the receiver sample and the two dominant street directions marked | scene meshes + point sets | Establishes the morphology quantitatively, not by adjective |
| 2 | Wall-orientation histogram weighted by segment length, showing the 66°/156° peaks | `diag_street_orient.py` | Justifies the azimuth selection |
| 3 | Pass geometry: elevation, azimuth and dθ/dt against time | `leo_orbit.py` | Shows the 0.81° azimuth drift that avoids the zenith singularity |
| 4 | **Estimator recovery curve**: measured against true correlation length, for the 60 m track and 400 m region geometries | `validate_span.py` | The single most important validation figure; carries the saturation above 50 m |
| 5 | LOS probability against elevation: nine azimuth curves, their mean, and the standard | axis C | Shows that the azimuth spread exceeds the discrepancy with the standard |
| 6 | **Measured LOS-state persistence against κ₀ tan θ**, all azimuths | `analyze_kappa_azimuth.py` | The refutation; one of the strongest results |
| 7 | Doppler shift, rate and spread against elevation, with the unscaled spread as a dashed control | axis B v2 | The 36× ratio validates the proxy-range correction |
| 8 | Stationary time against elevation, with Δθ_corr on a secondary axis | axis B v2 | Makes visible that the angular scale is constant and only the rate changes |
| 9 | **Correlation distance against elevation, four LSPs**, with the TR 38.811 constants as dashed lines | elevation sweep | The central result of Section III-C |
| 10 | **Support dependence**: measured d_corr against detrend window, with the single-scale synthetic overlaid | `diag_window_synth.py` | Shows the 6.4× artefact and its explanation in one panel |
| 11 | Nested-variogram control: measured variogram with both fits, beside the single-scale synthetic | `diag_twoscale_control.py` | Documents the rejected hypothesis |
| 12 | Correlation distance by azimuth at 30°, along-street against diagonal, four LSPs | axis C | The missing independent variable |
| 13 | Significant cluster count and birth/death rate against elevation, with N = 3/4 marked | axis B v2 | Agreement with the standard within ±1 |
| 14 | Cluster lifetime: survival fraction against angular displacement, three fine windows | axis B v2 | Shows the censoring problem and the Little's-law result |
| 15 | **Mismatch loss against handset attitude**, several LOS power fractions, with the 3 dB line | axis B grids | Shows the mean is right and the dispersion is missing |
| 16 | Single-wall diffuse XPR against incidence angle, several Kx | `diag_diffuse_pol.py` | Demonstrates the geometry independence in one line each |
| 17 | Propagation mechanism and scatterer material shares against elevation | elevation sweep | Supports the physical interpretation of the elevation trends |

Figures 4, 6, 9, 10 and 15 are the ones that carry the novel claims; the rest
are supporting.
