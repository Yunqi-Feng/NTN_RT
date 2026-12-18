# Definitions, formulas and standard references

Source documents actually consulted:
- **TR 38.901 V19.2.0 (2025-12)** — `3GPP_TR_38_901_2026_release19.pdf`
- **TR 38.811 V15.1.0 (2019-06)** — `38811.pdf`

Equation and table numbers below were read from those PDFs, with the page of
the printed header given for locating them. Nothing is cited from memory.

---

## 0. Structural note: what 38.811 inherits

TR 38.811 §6.7.2 (p.61) states that for frequency-selective fading *"the
process in 7.5 of TR 38.901 is used"* and that *"instead of the
parameterization tables in TR 38.901 [...] the following tables shall be
used"*. The **procedure** is therefore terrestrial and unchanged; only the
**parameter values** are NTN-specific. Two notes on the same page record the
standard's own reservations: that the correlation distances may be shorter in
reality, and that the model may be pessimistic at high elevation because of a
high cluster count and a low K-factor.

This matters for how the paper frames every definition below: where 38.811 is
silent, the definition is inherited from 38.901 and has never been validated
for a satellite link.

---

## 1. LOS probability

### 1.1 Standard definition

| Document | Location | Form |
|---|---|---|
| TR 38.901 | §7.4.2, **Table 7.4.2-1** (p.38) | Closed-form `Pr_LOS(d_2D-out)`, per scenario; UMa additionally depends on UT height |
| TR 38.811 | §6.6.1, **Table 6.6.1-1** (p.48) | Tabulated `P_LOS(α)` at nine reference elevations 10°–90°, for dense urban / urban / suburban-and-rural |

The two are structurally different. Terrestrially the LOS probability is a
function of **horizontal separation**; for NTN it is a function of
**elevation angle only**, and 38.811 instructs that the value at the nearest
reference elevation be used.

### 1.2 Spatial consistency of the LOS state

TR 38.901 §7.6.3.3 (p.66) treats the LOS/NLOS state as a spatially consistent
random field, with its own correlation distance listed in
**Table 7.6.3.1-2** (p.61–62) in the row `LOS/NLOS state` — 50 m for UMi and
UMa, 60 m for RMa. TR 38.811 provides **no** counterpart for NTN.

### 1.3 Definition adopted here

For a given satellite direction (α, φ) and a set of N outdoor receiver
positions,

```
P_LOS(α, φ) = (1/N) Σ_i  1[ P_LOS,i > 0 ]
```

where `P_LOS,i` is the power carried by the unobstructed direct ray at
position i, obtained from the interaction type of each traced path. The
criterion is purely geometric: a position is classified LOS if any direct
ray reaches it, irrespective of how much of the total power that ray carries.

The spatial correlation of the state is measured as the normalised
autocorrelation of the binary indicator `b_i ∈ {0,1}`,

```
ρ(h) = ( E[b_i b_j]|_{|x_i − x_j| = h} − p² ) / ( p (1 − p) ),   p = E[b]
```

which for a two-state Markov field equals `exp(−h/κ)`, so that the 1/e
crossing of ρ is the persistence distance κ. **No detrending is applied** to
the indicator field; fitting and removing a plane would remove the very
state pattern being measured.

---

## 2. Doppler shift, Doppler rate and Doppler spread

### 2.1 Standard definitions

| Quantity | Document | Location |
|---|---|---|
| Doppler shift, Doppler variation rate (verbal definitions, with geometry figure) | TR 38.811 | §5.3.1.3 and **Figure 5.3.1.3-1** (p.26) |
| Time-invariant Doppler phase term | TR 38.901 | Eq. **(7.5-22)**, the factor `exp(j2π r̂ᵀ_rx,n,m · v̄ t / λ₀)` |
| Time-varying Doppler phase term, Rx motion only | TR 38.901 | §7.6.6, Eq. **(7.6-31)** (p.75) |
| Time-varying Doppler phase term, **Rx and Tx motion** | TR 38.811 | §6.8.1 (p.85), unnumbered |
| Slant range from altitude and elevation | TR 38.811 | Eq. **(6.6-3)** (p.48) |

TR 38.901 Eq. (7.6-31) reads

```
exp( j 2π ∫_{t0}^{t} r̂ᵀ_rx,n,m(t̃) · v̄(t̃) / λ₀  dt̃ )
```

and the standard notes explicitly that Eq. (7.5-22) *"only holds for
time-invariant Doppler shift"*. TR 38.811 §6.8.1 generalises this by adding
the transmitter term with the satellite velocity `v̄_sat(t)`, which is the
dominant term for a quasi-static handset.

### 2.2 Definition adopted here

Per path i, with `û_i` the unit vector from the last interaction point toward
the satellite,

```
f_D,i = − (1/λ₀) û_i · v̄_sat
```

Three aggregates are reported:

```
mean (shift)   f̄_D = Σ_i w_i f_D,i ,                 w_i = P_i / Σ_j P_j
rate           ḟ_D = d f_D,LOS / dt
RMS spread     σ_D = sqrt( Σ_i w_i ( f_D,i − f̄_D )² )
99 % width     the narrowest interval containing 99 % of Σ P_i
```

**The Doppler spread is not a parameter of either standard.** TR 38.901
specifies the Doppler phase per ray and leaves the resulting spread implicit
in the cluster geometry; no tabulated value exists. It is defined here by
analogy with the delay and angular spreads, as the power-weighted
second central moment, so that it is directly comparable with them.

**Proxy-range correction.** Because the satellite is placed at a reduced
range, the angular offset of each path relative to the line of sight is
compressed by `R_slant / R_proxy` and must be restored before the Doppler is
evaluated:

```
Δû_real = Δû_proxy · ( R_proxy / R_slant ),   û_i = û_LOS + Δû_real
```

---

## 3. Stationary time

### 3.1 Standard position

**Neither document defines a stationary time or stationarity interval.** The
nearest provisions are:

| Provision | Document | Location |
|---|---|---|
| Update distance limited to 1 m in spatially consistent mobility | TR 38.901 | §7.6.3.2, Procedure A (p.62) |
| Correlation distances for cluster- and ray-specific random variables | TR 38.901 | **Table 7.6.3.1-2** (p.61–62) |
| Temporal correlation of the blocker position, `R(Δx, Δt) = exp(−(Δx/d_corr + Δt/t_corr))` | TR 38.901 | §7.6.4.1, Eq. **(7.6-28)** (p.70) |

Note that §7.6.14 "Spatial non-stationarity channel model" (p.81) concerns
**array** non-stationarity over a large aperture, not temporal stationarity,
and should not be cited for this quantity.

Equation (7.6-28) is the only place where the standard pairs a spatial with a
temporal correlation scale, and it applies to blockers rather than to the
large-scale parameters.

### 3.2 Definition adopted here

For a quasi-static user, decorrelation along a pass is produced by satellite
motion. For each large-scale parameter X,

```
T_stat(X) = Δθ_corr(X) / | dθ/dt |
```

where `Δθ_corr(X)` is the 1/e crossing of the autocorrelation of X evaluated
in the **elevation variable** along the pass, after removal of a first-order
trend in θ, and `dθ/dt` is the instantaneous angular rate of the satellite.

The terrestrial analogue is `d_corr / v_UE`; the substitution of the angular
coordinate for the spatial one is the defining difference of the NTN case and
should be stated as such.

---

## 4. Correlation distance

### 4.1 Standard definition

TR 38.901 §7.4.4 (p.41) defines it explicitly:

> the normalised autocorrelation function R(x) can be described with
> sufficient accuracy by the exponential function

```
R(x) = exp( − x / d_cor )                              (7.4-5)
```

with x in the horizontal plane, citing ITU-R Rec. P.1816. The same clause
states that the correlation length depends on the environment and refers to
**Table 7.5-6** for shadow fading *and the other large-scale parameters*.

| Purpose | Document | Location |
|---|---|---|
| Definition of the exponential ACF | TR 38.901 | §7.4.4, Eq. **(7.4-5)** (p.41) |
| Correlation distances per LSP, terrestrial | TR 38.901 | **Table 7.5-6** |
| Correlation distances for the spatial-consistency random variables and for the LOS/NLOS and indoor/outdoor states | TR 38.901 | **Table 7.6.3.1-2** (p.61–62) |
| Correlation distances per LSP, NTN | TR 38.811 | last rows of **Tables 6.7.2-1a** (LOS, S band, p.62–63) and **6.7.2-2a** (NLOS, S band, p.64–65), headed *"Correlation distance in the horizontal plane [m]"* |

Dense urban, S band, from TR 38.811: LOS — DS 30, ASD 18, ASA 15, SF 37,
K 12, ZSA 15, ZSD 15 m; NLOS — DS 40, ASD 50, ASA 50, SF 50, **K N/A**,
ZSA 50, ZSD 50 m. All nine reference elevations carry the same value.

### 4.2 Definition adopted here

Writing the LSP in its standard parameterisation (`lgDS = log10(DS/1 s)`,
`lgASA`, `lgZSA`, SF and CL in dB), the residual after removal of a
first-order spatial trend over the measurement region is

```
Δ(x) = X(x) − [ a₀ + a₁ x₁ + a₂ x₂ ]
```

and the distance-binned autocorrelation is

```
ρ̂(h) = ( 1 / (σ̂² |S_h|) ) Σ_{(i,j) ∈ S_h} Δ(x_i) Δ(x_j),
S_h = { (i,j) : |x_i − x_j| ∈ bin h }
```

with `d_corr` the lag at which ρ̂ crosses 1/e, obtained by linear
interpolation between adjacent bins. The LOS and NLOS states are separated
before estimation, as the standard separates them in its tables.

**The estimate depends on the measurement support and the protocol must be
reported with it.** Detrending over a window of extent L removes structure at
scales comparable to L; the same field yields 1.34 m at L = 20 m and 8.52 m
over a 400 m region. A recovery curve obtained by passing synthetic fields of
known correlation length through the identical chain is used to convert the
reading to an unbiased value.

---

## 5. Cluster birth and death

### 5.1 Standard position — this is a genuine gap

**Neither document defines a cluster birth–death process.** The string
"birth" does not occur anywhere in TR 38.901 V19.2.0. The nearest provisions
are:

| Provision | Document | Location | What it does |
|---|---|---|---|
| Spatially consistent UT/BS mobility, Procedure A | TR 38.901 | §7.6.3.2 (p.62–66) | Updates cluster power, delay and angles continuously as the UT moves, with the update step limited to 1 m. Clusters evolve; none are created or destroyed. |
| Spatially consistent mobility, Procedure B | TR 38.901 | §7.6.3.2 | Regenerates the cluster-specific random variables from the spatially consistent random field of §7.6.3.1. Clusters change implicitly, but no birth or death event is defined or counted. |
| **Number of cluster variability model** | TR 38.901 | §7.6.15, **Table 7.6.15-1** (p.85) | *New in Release 19.* The number of clusters per link may be drawn from a range [D₁, D₂] — UMi-Street Canyon 6–12 (LOS) and 6–19 (NLOS), UMa 10–12 and 15–20. Explicitly *"determined by the user of the model"*, i.e. **fixed per link**, describing variability **between** links and not **along** a trajectory. |
| Fixed cluster count N | TR 38.811 | Tables 6.7.2-1a / 2a | N = 3 (LOS) and N = 4 (NLOS) for dense urban S band, constant over all nine elevations |

Release 19 therefore acknowledges that the cluster count varies, but models
that variability as a per-link draw. The temporal evolution of the cluster
set along a satellite pass is not covered by either document.

### 5.2 Definition adopted here

**Cluster.** Paths are grouped in the joint delay–angle domain using a
distance normalised by the **standard's own intra-cluster spreads**, so that
the resulting count is directly comparable with the tabulated N:

```
D(i, c) = sqrt(  ((τ_i − τ_c)/c_DS)²
               + ((φ_i − φ_c)/c_ASA)²
               + ((θ_i − θ_c)/c_ZSA)²  )
```

with `c_DS = 3.9 ns`, `c_ASA = 11°` (LOS) or `15°` (NLOS) and `c_ZSA = 7°`
taken from TR 38.811 Tables 6.7.2-1a and 6.7.2-2a. Paths within
`D ≤ r_a` of the power-ordered seed are assigned to it, the centroid is
re-estimated once, and centroids closer than `r_m` are merged. The azimuth
difference is taken as the wrapped difference.

**Significant cluster.** A cluster carrying at least 1 % of the windowed
power. The threshold is required: without it the count exceeds 128 in deep
NLOS, because the residual power is distributed over a large number of weak
micro-clusters that carry no useful structure.

**Birth and death.** Between consecutive snapshots, clusters are matched by
nearest centroid under the same normalised distance with a gate `D ≤ 2`.
An unmatched cluster in the current snapshot is a **birth**; an unmatched
cluster in the previous snapshot is a **death**.

**Lifetime.** Estimated by Little's law,

```
E[L] = N̄ / λ_birth
```

where `N̄` is the mean number of significant clusters and `λ_birth` the birth
rate per unit of angular displacement. The naive alternative — the median
duration of tracks that both begin and end inside the observation window — is
severely biased, because the censored tracks are precisely the long-lived
ones.

---

## 6. Summary of where a definition had to be supplied

| Quantity | Defined by the standards? | Our source |
|---|---|---|
| LOS probability | Yes — 38.811 Table 6.6.1-1 | Direct, geometric criterion |
| LOS state correlation distance | 38.901 only (Table 7.6.3.1-2); **no NTN value** | Indicator-field autocorrelation |
| Doppler shift, rate | Yes — 38.811 §5.3.1.3, §6.8.1 | Per-path, with proxy-range correction |
| **Doppler spread** | **No** | Power-weighted second central moment |
| **Stationary time** | **No** | Δθ_corr / (dθ/dt) |
| Correlation distance | Yes — 38.901 Eq. (7.4-5) | Same definition; protocol declared |
| Cluster count N | Yes — 38.811 tables; range in 38.901 Table 7.6.15-1 | Same, with a 1 % power threshold |
| **Cluster birth, death, lifetime** | **No** | Nearest-centroid tracking; Little's law |

Four of the eight quantities required a definition to be supplied. In each
case the definition was constructed to be comparable with an existing
tabulated quantity rather than invented independently: the Doppler spread by
analogy with the delay and angular spreads, the stationary time by
substituting the angular for the spatial coordinate, and the cluster
definition by adopting the standard's own intra-cluster spreads as the metric.
