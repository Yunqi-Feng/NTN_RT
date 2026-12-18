# -*- coding: utf-8 -*-
"""
局部平稳区检验:单点 LSP 的"跳变"有多少是真实空间结构?

文档要求 LSP 在"局部平稳区"内提取,而非单点。本脚本用细网格(1 m)数据,
对 LSP 做不同窗口的邻域空间平均,再重算去相关距离:

  若 d_1/e 随平均窗口显著增长 -> 短相关距离主要来自单点跳变(路径集离散变化),
     真实 LSP 场更平滑,应按平稳区提取;
  若 d_1/e 基本不变           -> 短相关距离是真实的空间结构。

无需重跑 RT,纯后处理。
"""
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

FINE_DIR = r"E:\SionnaProjects\results\Beijing_NTN\lsp\fine"
WINDOWS = [1.0, 3.0, 5.0, 9.0]          # 平均窗口边长(m);1 m = 不平均
LSPS = [("pg_db", "SF", False), ("K1_db", "K1", False),
        ("K2_db", "K2", False), ("ds_ns", "DS", True),
        ("asa_deg", "ASA", True), ("zsa_deg", "ZSA", True)]
MIN_SAMPLES = 200


def d_1e_of(xy, val, max_d=36.0, n_bins=36):
    ok = np.isfinite(val)
    xy, val = xy[ok], val[ok]
    if len(val) < MIN_SAMPLES:
        return np.nan, None, None
    z = val - val.mean()
    s2 = np.mean(z ** 2)
    if s2 <= 0:
        return np.nan, None, None
    d = np.linalg.norm(xy[:, None, :] - xy[None, :, :], axis=-1)
    iu = np.triu_indices(len(val), k=1)
    d, pr = d[iu], (np.outer(z, z) / s2)[iu]
    bins = np.linspace(0, max_d, n_bins + 1)
    idx = np.digitize(d, bins) - 1
    c, R = [], []
    for b in range(n_bins):
        m = idx == b
        if m.sum() > 50:
            c.append(0.5 * (bins[b] + bins[b + 1])); R.append(pr[m].mean())
    c, R = np.array(c), np.array(R)
    thr = np.exp(-1.0)
    below = np.where(R < thr)[0]
    if not len(below):
        return np.nan, c, R
    i = below[0]
    if i == 0:
        return c[0], c, R
    r0, r1 = R[i - 1], R[i]
    return (c[i - 1] + (r0 - thr) / (r0 - r1 + 1e-30) * (c[i] - c[i - 1])), c, R


def spatial_average(xy, val, win):
    """对每个点取边长 win 的方形邻域内的均值(窗口=1 时原样返回)"""
    if win <= 1.0:
        return val.copy()
    out = np.full(len(val), np.nan)
    h = win / 2.0
    for i in range(len(val)):
        m = (np.abs(xy[:, 0] - xy[i, 0]) <= h) & (np.abs(xy[:, 1] - xy[i, 1]) <= h)
        v = val[m]
        v = v[np.isfinite(v)]
        if len(v):
            out[i] = v.mean()
    return out


for fn in sorted(os.listdir(FINE_DIR)):
    if not fn.endswith(".npz"):
        continue
    d = np.load(os.path.join(FINE_DIR, fn), allow_pickle=True)
    el = float(d["elevation_deg"])
    xy = d["ue_positions"][:, :2]
    print("=" * 70)
    print(f"仰角 {el:.0f}°  细网格 {len(xy)} 点(步长 {float(d['grid_step']):.0f} m)")
    print(f"  邻域平均窗口对去相关距离 d_1/e 的影响(m):")
    print(f"  {'LSP':<8}" + "".join(f"{w:.0f}m窗口".rjust(11) for w in WINDOWS))
    print("  " + "-" * 56)
    curves = {}
    for k, lab, use_log in LSPS:
        v0 = np.array(d[k], float)
        v0[~np.isfinite(v0)] = np.nan
        if use_log:
            v0 = np.where(v0 > 0, np.log10(np.maximum(v0, 1e-12)), np.nan)
        row, cs = [], {}
        for w in WINDOWS:
            v = spatial_average(xy, v0, w)
            dd, c, R = d_1e_of(xy, v)
            row.append(dd)
            if c is not None:
                cs[w] = (c, R)
        curves[lab] = cs
        print(f"  {lab:<8}" + "".join(
            (f"{x:.1f}".rjust(11) if np.isfinite(x) else "—".rjust(11))
            for x in row))

    # 绘图:以 ZSA / K1 为例展示平均窗口的影响
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.6))
    for ax, lab in zip(axes, ["ZSA", "K1", "SF"]):
        for w, (c, R) in curves[lab].items():
            ax.plot(c, R, "o-", ms=3, lw=1.4,
                    label=f"{w:.0f} m averaging window")
        ax.axhline(np.exp(-1), color="k", ls="--", lw=1, alpha=.6,
                   label="1/e level")
        ax.set_xlabel("Distance d (m)")
        ax.set_ylabel("Spatial autocorrelation R(d)")
        ax.set_title(f"{lab} — effect of local averaging "
                     f"(elevation {el:.0f}$\\degree$)")
        ax.grid(alpha=.3); ax.legend(fontsize=8); ax.set_ylim(-0.2, 1.05)
    plt.tight_layout()
    out = os.path.join(FINE_DIR, f"stationarity_el{el:04.1f}.png")
    plt.savefig(out, dpi=130)
    print("  已保存:", out)
