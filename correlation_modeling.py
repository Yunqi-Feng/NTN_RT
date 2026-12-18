# -*- coding: utf-8 -*-
"""
相关距离建模的三个快速结果(纯后处理,不跑 RT)

全部基于已保存的二维 LSP 网格数据:
  A. 方向性 ACF —— 沿街 / 垂直街 / 斜向的去相关距离是否不同?
     38.811 只给标量,而北京是强正交路网,各向异性预期显著。
  B. 与 38.811 基线对标 —— 标准把相关距离在 9 个仰角上设为恒定,
     我们的 d_1/e(θ) 直接检验这一假设。
  C. ACF 函数形式检验 —— 标准假设 R=exp(-Δ/d_corr),半对数坐标应为直线。
     若非直线,则"指数 ACF 模型在 NTN 下不适用"本身是个可报告的发现。
"""
import os
import glob
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

FULL_DIR = r"E:\SionnaProjects\results\Beijing_NTN\lsp\full"
OUT_DIR = r"E:\SionnaProjects\results\Beijing_NTN"

# 38.811 的相关距离基线 [m]（dense urban/urban）
BASE_811 = {"SF": (37, 50), "K1": (12, None), "DS": (30, 40),
            "ASA": (15, 50), "ZSA": (15, 50)}      # (LOS, NLOS)

LSPS = [("pg_db", "SF", False), ("K1_db", "K1", False),
        ("ds_ns", "DS", True), ("asa_deg", "ASA", True),
        ("zsa_deg", "ZSA", True)]

# 方向扇区(北京主街沿 X 与 Y)
SECTORS = [(0.0, "Along-street X (0$\\degree$)"),
           (45.0, "Diagonal (45$\\degree$)"),
           (90.0, "Cross-street Y (90$\\degree$)")]
SECTOR_HALF = 22.5
MIN_PAIRS = 80
MIN_SAMPLES = 200


def lsp_values(d, key, use_log):
    v = np.array(d[key], float)
    v[~np.isfinite(v)] = np.nan
    if use_log:
        v = np.where(v > 0, np.log10(np.maximum(v, 1e-12)), np.nan)
    return v


def acf_directional(xy, val, sector_deg=None, max_d=120.0, n_bins=40,
                    detrend_order=0):
    """方向性空间自相关;sector_deg=None 表示全向"""
    ok = np.isfinite(val)
    P, z = xy[ok], val[ok]
    if len(z) < MIN_SAMPLES:
        return None
    # 去趋势(0 阶=减均值;1/2 阶=减多项式面)
    if detrend_order == 0:
        z = z - z.mean()
    else:
        A = [np.ones(len(P))]
        for o in range(1, detrend_order + 1):
            for k in range(o + 1):
                A.append(P[:, 0] ** (o - k) * P[:, 1] ** k)
        A = np.vstack(A).T
        z = z - A @ np.linalg.lstsq(A, z, rcond=None)[0]
    s2 = np.mean(z ** 2)
    if s2 <= 0:
        return None

    dx = P[:, None, 0] - P[None, :, 0]
    dy = P[:, None, 1] - P[None, :, 1]
    d = np.sqrt(dx ** 2 + dy ** 2)
    pr = np.outer(z, z) / s2
    iu = np.triu_indices(len(z), k=1)
    d, pr = d[iu], pr[iu]
    if sector_deg is not None:
        ang = np.degrees(np.arctan2(dy[iu], dx[iu])) % 180.0
        sd = sector_deg % 180.0
        diff = np.minimum(np.abs(ang - sd), 180.0 - np.abs(ang - sd))
        m = diff <= SECTOR_HALF
        d, pr = d[m], pr[m]

    bins = np.linspace(0, max_d, n_bins + 1)
    idx = np.digitize(d, bins) - 1
    c, R = [], []
    for b in range(n_bins):
        m = idx == b
        if m.sum() > MIN_PAIRS:
            c.append(0.5 * (bins[b] + bins[b + 1])); R.append(pr[m].mean())
    c, R = np.array(c), np.array(R)
    if len(c) < 3:
        return None
    thr = np.exp(-1.0)
    below = np.where(R < thr)[0]
    if not len(below):
        d1e = np.nan
    elif below[0] == 0:
        d1e = c[0]
    else:
        i = below[0]
        d1e = c[i-1] + (R[i-1]-thr)/(R[i-1]-R[i]+1e-30)*(c[i]-c[i-1])
    return dict(d=c, R=R, d_1e=d1e, n=len(z))


# ============================================================
# 载入
# ============================================================
snaps = {}
for fn in sorted(glob.glob(os.path.join(FULL_DIR, "lsp_el*.npz"))):
    d = np.load(fn, allow_pickle=True)
    snaps[float(d["elevation_deg"])] = d
els = sorted(snaps)
print("=" * 86)
print(f"相关距离建模快速结果  北京场景  载入 {len(els)} 个仰角快照")
print("=" * 86)

# ============================================================
# A. 各向异性
# ============================================================
print("\n[A] 方向性去相关距离 d_1/e [m] —— 38.811 只给标量")
print(f"  {'仰角':>5}{'LSP':>6}" + "".join(f"{lab.split('(')[0][:14]:>16}"
                                           for _, lab in SECTORS)
      + f"{'全向':>9}{'各向异性比':>11}")
print("  " + "-" * 82)
aniso = {}
for el in [10.0, 30.0, 60.0]:
    d = snaps[el]
    xy = d["ue_positions"][:, :2]
    for key, lab, lg in LSPS:
        v = lsp_values(d, key, lg)
        rs = [acf_directional(xy, v, s) for s, _ in SECTORS]
        iso = acf_directional(xy, v, None)
        vals = [r["d_1e"] if r else np.nan for r in rs]
        isov = iso["d_1e"] if iso else np.nan
        fin = [x for x in vals if np.isfinite(x)]
        ratio = max(fin) / min(fin) if len(fin) >= 2 and min(fin) > 0 else np.nan
        aniso[(el, lab)] = (vals, isov, ratio)
        f = lambda x: f"{x:.1f}" if np.isfinite(x) else "—"
        print(f"  {el:>5.0f}{lab:>6}" + "".join(f"{f(x):>16}" for x in vals)
              + f"{f(isov):>9}{f(ratio):>11}")

# ============================================================
# B. 与 38.811 对标
# ============================================================
print("\n[B] 与 38.811 基线对标(标准值在 9 个仰角上恒定)")
print(f"  {'LSP':>5}{'38.811 LOS':>12}{'38.811 NLOS':>13}"
      + "".join(f"{f'{e:.0f}°':>8}" for e in els))
print("  " + "-" * 82)
ours = {}
for key, lab, lg in LSPS:
    row = []
    for el in els:
        d = snaps[el]
        r = acf_directional(d["ue_positions"][:, :2], lsp_values(d, key, lg), None)
        row.append(r["d_1e"] if r else np.nan)
    ours[lab] = np.array(row)
    b = BASE_811[lab]
    f = lambda x: f"{x:.1f}" if np.isfinite(x) else "—"
    print(f"  {lab:>5}{str(b[0]):>12}{str(b[1]):>13}"
          + "".join(f"{f(x):>8}" for x in row))

# ============================================================
# C. ACF 函数形式 + 去趋势敏感性
# ============================================================
print("\n[C] 去趋势阶数敏感性(陷阱 #2:轨迹太短会系统性低估 d_corr)")
print(f"  {'LSP':>5}" + "".join(f"{f'{o} 阶':>10}" for o in (0, 1, 2)))
print("  " + "-" * 36)
d30 = snaps[30.0]
xy30 = d30["ue_positions"][:, :2]
for key, lab, lg in LSPS:
    v = lsp_values(d30, key, lg)
    row = []
    for o in (0, 1, 2):
        r = acf_directional(xy30, v, None, detrend_order=o)
        row.append(r["d_1e"] if r else np.nan)
    f = lambda x: f"{x:.1f}" if np.isfinite(x) else "—"
    print(f"  {lab:>5}" + "".join(f"{f(x):>10}" for x in row))

# ============================================================
# 绘图
# ============================================================
fig, ax = plt.subplots(1, 3, figsize=(17, 4.8))

# (1) 各向异性:SF @30°
d = snaps[30.0]; xy = d["ue_positions"][:, :2]
v = lsp_values(d, "pg_db", False)
for (s, lab), c in zip(SECTORS, ["C0", "C1", "C2"]):
    r = acf_directional(xy, v, s)
    if r:
        ax[0].plot(r["d"], r["R"], "o-", ms=3, color=c,
                   label=f"{lab}  ($d_{{1/e}}$={r['d_1e']:.0f} m)")
r = acf_directional(xy, v, None)
ax[0].plot(r["d"], r["R"], "k--", lw=1.5, label=f"Omnidirectional ({r['d_1e']:.0f} m)")
ax[0].axhline(np.exp(-1), color="gray", ls=":", lw=1)
ax[0].set_xlabel("Distance d (m)"); ax[0].set_ylabel("ACF  R(d)")
ax[0].set_title("A. Directional ACF of SF, $\\theta$=30$\\degree$\n"
                "(Beijing has an orthogonal street grid)")
ax[0].grid(alpha=.3); ax[0].legend(fontsize=8); ax[0].set_ylim(-0.2, 1.05)

# (2) 与 38.811 对标
for lab, c in zip(["SF", "K1", "DS", "ASA", "ZSA"],
                  ["C0", "C1", "C2", "C3", "C4"]):
    ax[1].plot(els, ours[lab], "o-", color=c, label=f"RT: {lab}")
    b = BASE_811[lab][0]
    if b:
        ax[1].axhline(b, color=c, ls="--", lw=1, alpha=.6)
ax[1].set_xlabel("Elevation $\\theta$ (deg)")
ax[1].set_ylabel("$d_{1/e}$ (m)")
ax[1].set_title("B. RT vs 3GPP TR 38.811 baseline\n"
                "(dashed = standard's constant LOS values)")
ax[1].grid(alpha=.3); ax[1].legend(fontsize=7, ncol=2)

# (3) 半对数:检验指数形式
for key, lab, lg in LSPS:
    r = acf_directional(xy, lsp_values(d, key, lg), None)
    if r:
        m = r["R"] > 0.02
        ax[2].semilogy(r["d"][m], r["R"][m], "o-", ms=3, label=lab)
ax[2].axhline(np.exp(-1), color="k", ls=":", lw=1, label="1/e")
ax[2].set_xlabel("Distance d (m)"); ax[2].set_ylabel("ACF  R(d)  [log]")
ax[2].set_title("C. Exponential-form check, $\\theta$=30$\\degree$\n"
                "(exponential ACF $\\Rightarrow$ straight line here)")
ax[2].grid(alpha=.3, which="both"); ax[2].legend(fontsize=8)

plt.tight_layout()
out = os.path.join(OUT_DIR, "correlation_modeling.png")
plt.savefig(out, dpi=130)
print("\n已保存:", out)
