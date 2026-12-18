# -*- coding: utf-8 -*-
"""
大尺度参数(LSP)的空间相关距离 —— 文档 gap 2 / 第二批优先级

在密集 UE 网格上逐点提取 LSP,再由空间自相关拟合相关距离 d_cor,
并给出 LSP 之间的互相关矩阵(GBSCM 生成空间一致的 LSP 场需要这两样)。

★ 网格尺度:城区 LSP 相关距离典型 10–50 m,网格步长必须远小于它。
  原仰角扫描用 100 m 步长,比待测量还大,无法采样相关函数 —— 故此处加密到 5 m。

★ 文档要求"网格尺度需统一":所有 LSP 都在同一套网格、同一套路径集合上提取,
  否则参数间不可比、不能进同一个互相关矩阵。本脚本一次求解同时算出全部 LSP。

提取的 LSP(均在 UE 侧,对应真实下行的接收端):
  SF      阴影衰落 = 总路径增益相对空间均值的偏差(dB),按 LOS/NLOS 分开统计
  K1      K 因子定义一:LOS / 其余全部
  K2      K 因子定义二:(LOS+相干镜面) / (漫散射+绕射)     ← 两种定义并存
  DS      RMS 时延扩展(有明确功率门限)
  ASA/ZSA 到达角的方位/天顶扩展(38.901 圆周角度扩展定义)
"""
import os
os.environ["OPTIX_CACHE_MAXSIZE"] = "0"

import time
import numpy as np
import drjit as dr
import mitsuba as mi
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

from sionna.rt import (load_scene, PlanarArray, Transmitter, Receiver,
                       PathSolver)

# ============================================================
# 配置
# ============================================================
SCENE_PATH = r"E:\SionnaProjects\xml\Beijing\Beijing_sionna.xml"
OUT_DIR    = r"E:\SionnaProjects\results\Beijing_NTN\lsp"

FREQ_HZ       = 2e9
AZIMUTH_DEG   = 45.0
PROXY_DIST_KM = 20.0

SCAT_COEFF, XPD_COEFF = 0.3, 0.1

UE_HEIGHT    = 1.5
UE_BATCH     = 4                  # 4GB 显存限制

# ---- 双尺度设计 ----
# LSP 的相关距离跨度很大:SF/K1/ASA 约 18–36 m,而 ZSA/K2/DS 短到 5 m 以下。
# 单一网格无法同时覆盖:步长要远小于最短的,区域要远大于最长的。故分两种模式。
#   full : 粗网格大区域 -> 测 d_cor(θ) 随仰角的变化(长相关距离可靠)
#   fine : 细网格小区域 -> 分辨 ZSA/K2/DS 的短相关距离
import sys
MODE = (sys.argv[1] if len(sys.argv) > 1 else "full").lower()
if MODE == "fine":
    GRID_HALF, GRID_STEP = 30.0, 1.0        # 60×60 m,步长 1 m
    ELEVATIONS = [30.0, 60.0]
elif MODE == "full":
    GRID_HALF, GRID_STEP = 100.0, 5.0       # 200×200 m,步长 5 m
    ELEVATIONS = list(np.arange(10.0, 91.0, 10.0))
else:
    raise SystemExit("用法: python lsp_correlation.py [full|fine]")

DS_THRESH_DB = 30.0               # DS/角度扩展的功率门限(相对该 UE 最强径)

SOLVER = dict(max_depth=5, samples_per_src=2_000_000,
              los=True, specular_reflection=True, diffuse_reflection=True,
              diffraction=True, refraction=False)

OUT_DIR = os.path.join(OUT_DIR, MODE)
os.makedirs(OUT_DIR, exist_ok=True)
IT_SPEC, IT_DIFF, IT_REFR, IT_DIFFR = 1, 2, 4, 8


# ============================================================
# 场景(只加载一次,后续只换发射机)
# ============================================================
def init_scene():
    scene = load_scene(SCENE_PATH)
    scene.frequency = FREQ_HZ
    for obj in scene.objects.values():
        m = obj.radio_material
        m.scattering_coefficient = SCAT_COEFF
        m.xpd_coefficient = XPD_COEFF
    scene.tx_array = PlanarArray(num_rows=1, num_cols=1,
                                 pattern="iso", polarization="VH")
    scene.rx_array = PlanarArray(num_rows=1, num_cols=1,
                                 pattern="iso", polarization="VH")
    return scene


def make_grid(scene):
    """密集网格,向上打射线剔除落在建筑内部的点"""
    g = np.arange(-GRID_HALF, GRID_HALF + 1e-6, GRID_STEP)
    cand = [(float(x), float(y)) for x in g for y in g]
    ray = mi.Ray3f(o=mi.Point3f(mi.Float([c[0] for c in cand]),
                                mi.Float([c[1] for c in cand]),
                                mi.Float([UE_HEIGHT] * len(cand))),
                   d=mi.Vector3f(0.0, 0.0, 1.0))
    t = np.array(scene.mi_scene.ray_intersect(ray).t)
    outdoor = ~(np.isfinite(t) & (t < 60.0))
    return np.array([[c[0], c[1], UE_HEIGHT]
                     for c, ok in zip(cand, outdoor) if ok]), len(cand)


def sat_position(el_deg):
    el, az = np.radians(el_deg), np.radians(AZIMUTH_DEG)
    d = PROXY_DIST_KM * 1e3
    return [float(d * np.cos(el) * np.cos(az)),
            float(d * np.cos(el) * np.sin(az)),
            float(UE_HEIGHT + d * np.sin(el))]


# ============================================================
# 逐 UE 提取 LSP
# ============================================================
def circular_spread(ang_rad, pw):
    """38.901 圆周角度扩展:对角度缠绕稳健"""
    if pw.sum() <= 0:
        return np.nan
    mu = np.sum(pw * np.exp(1j * ang_rad)) / pw.sum()
    v = -2.0 * np.log(np.abs(mu) + 1e-30)
    return np.degrees(np.sqrt(max(v, 0.0)))


def lsp_of_batch(paths, a, tau, n_ue):
    M = np.transpose(a[0, :, :, :, :, 0], (1, 3, 0, 2))      # [ue,P,2,2]
    pw = np.sum(np.abs(M) ** 2, axis=(-1, -2))               # [ue,P]
    tau_a = np.asarray(tau).reshape(n_ue, -1)
    it = np.asarray(paths.interactions)
    it = it.reshape(it.shape[0], n_ue, -1)
    th_ue = np.asarray(paths.theta_t).reshape(n_ue, -1)      # UE 侧 = 下行到达端
    ph_ue = np.asarray(paths.phi_t).reshape(n_ue, -1)
    valid = tau_a > 0

    has = lambda b: (it == b).any(axis=0)
    is_los = (it == 0).all(axis=0) & valid
    is_spec = (~has(IT_DIFF) & ~has(IT_DIFFR) & ~has(IT_REFR)
               & has(IT_SPEC) & valid)
    is_inc = (has(IT_DIFF) | has(IT_DIFFR)) & valid          # 非相干部分

    out = {k: np.full(n_ue, np.nan) for k in
           ("pg_db", "K1_db", "K2_db", "ds_ns", "asa_deg", "zsa_deg")}
    out["has_los"] = np.zeros(n_ue, bool)
    out["n_paths"] = np.zeros(n_ue, int)

    for u in range(n_ue):
        v = valid[u]
        if not v.any():
            continue
        p = np.where(v, pw[u], 0.0)
        tot = p.sum()
        if tot <= 0:
            continue
        p_los = p[is_los[u]].sum()
        p_spec = p[is_spec[u]].sum()
        p_inc = p[is_inc[u]].sum()
        out["pg_db"][u] = 10 * np.log10(tot)
        out["has_los"][u] = p_los > 0
        out["n_paths"][u] = int(v.sum())
        out["K1_db"][u] = 10 * np.log10(p_los / max(tot - p_los, 1e-30)) \
            if p_los > 0 else -np.inf
        out["K2_db"][u] = 10 * np.log10((p_los + p_spec) / max(p_inc, 1e-30)) \
            if (p_los + p_spec) > 0 else -np.inf

        # 门限内的路径参与 DS / 角度扩展
        m = v & (p > p.max() * 10 ** (-DS_THRESH_DB / 10))
        pm, tm = p[m], tau_a[u][m]
        if pm.sum() > 0:
            mu = np.sum(pm * tm) / pm.sum()
            out["ds_ns"][u] = np.sqrt(np.sum(pm * (tm - mu) ** 2) / pm.sum()) * 1e9
            out["asa_deg"][u] = circular_spread(ph_ue[u][m], pm)
            out["zsa_deg"][u] = circular_spread(th_ue[u][m], pm)
    return out


def run_elevation(scene, ue_pos, el_deg):
    sat = sat_position(el_deg)
    for n in list(scene.receivers.keys()):
        scene.remove(n)
    scene.add(Receiver("sat", sat))

    keys = ("pg_db", "K1_db", "K2_db", "ds_ns", "asa_deg", "zsa_deg",
            "has_los", "n_paths")
    acc = {k: [] for k in keys}
    t0 = time.time()
    for b0 in range(0, len(ue_pos), UE_BATCH):
        batch = ue_pos[b0:b0 + UE_BATCH]
        for n in list(scene.transmitters.keys()):      # 场景复用:只换发射机
            scene.remove(n)
        for i, p in enumerate(batch):
            scene.add(Transmitter(f"ue{i}", [float(v) for v in p]))
        paths = PathSolver()(scene, seed=42, **SOLVER)
        a, tau = paths.cir(out_type="numpy", normalize_delays=False)
        dr.sync_thread()
        r = lsp_of_batch(paths, a, tau, len(batch))
        for k in keys:
            acc[k].append(r[k])
    for k in keys:
        acc[k] = np.concatenate(acc[k])
    acc["elapsed_s"] = time.time() - t0
    return acc


# ============================================================
# 相关距离
# ============================================================
MIN_SAMPLES = 200          # 样本太少时相关拟合不可信(NLOS 子集尤其容易)


def correlation_distance(xy, val, max_d=None, n_bins=40):
    """空间自相关 R(d);同时给出
       d_cor : 指数拟合 R=exp(-d/d_cor)(易被长尾主导)
       d_1e  : R 首次降到 1/e 的距离(3GPP/COST 惯例,更稳健)
    """
    ok = np.isfinite(val)
    xy, val = xy[ok], val[ok]
    if len(val) < MIN_SAMPLES:
        return None
    z = val - val.mean()
    s2 = np.mean(z ** 2)
    if s2 <= 0:
        return None
    d = np.linalg.norm(xy[:, None, :] - xy[None, :, :], axis=-1)
    prod = np.outer(z, z) / s2
    iu = np.triu_indices(len(val), k=1)
    d, prod = d[iu], prod[iu]
    max_d = max_d or (GRID_HALF * 1.2)
    bins = np.linspace(0, max_d, n_bins + 1)
    idx = np.digitize(d, bins) - 1
    centers, R = [], []
    for b in range(n_bins):
        m = idx == b
        if m.sum() > 50:
            centers.append(0.5 * (bins[b] + bins[b + 1]))
            R.append(prod[m].mean())
    centers, R = np.array(centers), np.array(R)

    # (a) 指数拟合
    m = R > 0.05
    d_cor = np.nan
    if m.sum() >= 3:
        slope = np.polyfit(centers[m], np.log(R[m]), 1)[0]
        d_cor = (-1.0 / slope) if slope < 0 else np.nan

    # (b) 1/e 交点(线性插值),更稳健,不受长尾影响
    thr = np.exp(-1.0)
    d_1e = np.nan
    below = np.where(R < thr)[0]
    if len(below):
        i = below[0]
        if i == 0:
            d_1e = centers[0]
        else:
            r0, r1 = R[i - 1], R[i]
            d_1e = centers[i - 1] + (r0 - thr) / (r0 - r1 + 1e-30) * \
                (centers[i] - centers[i - 1])
    return dict(d=centers, R=R, d_cor=d_cor, d_1e=d_1e, n=len(val))


# ============================================================
# 主流程
# ============================================================
if __name__ == "__main__":
    scene = init_scene()
    ue_pos, n_cand = make_grid(scene)
    xy = ue_pos[:, :2]
    print("=" * 78)
    print(f"LSP 相关距离  北京场景  {FREQ_HZ/1e9:.1f} GHz")
    print(f"网格 {2*GRID_HALF:.0f}×{2*GRID_HALF:.0f} m,步长 {GRID_STEP:.0f} m:"
          f"候选 {n_cand} -> 室外 {len(ue_pos)} 个 UE")
    print("=" * 78)

    # log=True 的量是对数正态分布(DS/AS),按 3GPP 惯例对 log10 做空间相关,
    # 否则长尾离群点会主导相关函数
    # (键, 控制台中文名, 图中英文名, 是否取 log10)
    LSPS = [("pg_db",   "SF 阴影衰落",    "SF (shadow fading)",      False),
            ("K1_db",   "K 因子(定义1)",  "K-factor (def. 1)",       False),
            ("K2_db",   "K 因子(定义2)",  "K-factor (def. 2)",       False),
            ("ds_ns",   "DS 时延扩展",    "DS (delay spread)",       True),
            ("asa_deg", "ASA 方位扩展",   "ASA (azimuth spread)",    True),
            ("zsa_deg", "ZSA 天顶扩展",   "ZSA (zenith spread)",     True)]

    def lsp_values(r, key, use_log):
        v = np.array(r[key], float)
        v[~np.isfinite(v)] = np.nan
        if use_log:
            v = np.where(v > 0, np.log10(np.maximum(v, 1e-12)), np.nan)
        return v
    results = {}
    for el in ELEVATIONS:
        r = run_elevation(scene, ue_pos, el)
        results[el] = r
        np.savez_compressed(os.path.join(OUT_DIR, f"lsp_el{el:04.1f}.npz"),
                            ue_positions=ue_pos, elevation_deg=el,
                            grid_step=GRID_STEP, ds_thresh_db=DS_THRESH_DB,
                            scattering_coefficient=SCAT_COEFF, **r)
        los_m = r["has_los"].astype(bool)
        print(f"\n仰角 {el:.0f}°  耗时 {r['elapsed_s']:.0f}s  "
              f"P_LoS={los_m.mean():.2f}  "
              f"(LOS {los_m.sum()} / NLOS {(~los_m).sum()} 个 UE)")
        print(f"  {'LSP':<18}{'均值':>9}{'标准差':>8}"
              f"{'d_1/e':>9}{'d_cor拟合':>11}"
              f"{'d_1/e(LOS)':>12}{'d_1/e(NLOS)':>13}")
        print("  " + "-" * 82)
        for k, lab, _lab_en, use_log in LSPS:
            v = lsp_values(r, k, use_log)
            c_all = correlation_distance(xy, v)
            # σ_SF 等必须按 LOS/NLOS 分开(混在一起会把遮挡切换误当空间相关)
            v_l = np.where(los_m, v, np.nan)
            v_n = np.where(~los_m, v, np.nan)
            c_los, c_nlos = correlation_distance(xy, v_l), correlation_distance(xy, v_n)
            g = lambda c, key: (f"{c[key]:.1f}" if c and np.isfinite(c[key])
                                else "—")
            unit = "(log10)" if use_log else ""
            print(f"  {lab+unit:<18}{np.nanmean(v):>9.2f}{np.nanstd(v):>8.2f}"
                  f"{g(c_all,'d_1e'):>9}{g(c_all,'d_cor'):>11}"
                  f"{g(c_los,'d_1e'):>12}{g(c_nlos,'d_1e'):>13}")
            r[f"corr_{k}"] = c_all
            r[f"corr_{k}_los"], r[f"corr_{k}_nlos"] = c_los, c_nlos
        print(f"  (样本 <{MIN_SAMPLES} 的子集记为 —,拟合不可信)")

    # ---- 绘图 ----
    # full: 关心 d_1/e 随仰角的依赖;fine: 关心自相关曲线本身
    n_curve = 2 if MODE == "full" else len(ELEVATIONS)
    fig, axes = plt.subplots(1, n_curve + 1,
                             figsize=(5.5 * (n_curve + 1), 4.6))
    axes = np.atleast_1d(axes)

    if MODE == "full":
        # (左) d_1/e 随仰角变化 —— 本模式的核心输出
        els = np.array(ELEVATIONS, float)
        for k, _, lab_en, _ in LSPS:
            y = [results[e].get(f"corr_{k}", {}).get("d_1e", np.nan)
                 if results[e].get(f"corr_{k}") else np.nan for e in ELEVATIONS]
            axes[0].plot(els, y, "o-", lw=1.8, label=lab_en)
        axes[0].set_xlabel("Elevation $\\theta$ (deg)")
        axes[0].set_ylabel("Decorrelation distance $d_{1/e}$ (m)")
        axes[0].set_title(f"LSP decorrelation distance vs elevation "
                          f"(grid step {GRID_STEP:.0f} m)")
        axes[0].grid(alpha=.3); axes[0].legend(fontsize=8)
        axes[0].axhspan(0, GRID_STEP, color="r", alpha=.12)
        axes[0].text(els[0], GRID_STEP * .45,
                     "below grid resolution — upper bound only",
                     fontsize=7, color="r")
        # (中) P_LoS 与 σ_SF 随仰角
        ax = axes[1]
        ax.plot(els, [results[e]["has_los"].mean() for e in ELEVATIONS],
                "o-", color="C0", label="$P_{LoS}$")
        ax.set_xlabel("Elevation $\\theta$ (deg)")
        ax.set_ylabel("$P_{LoS}$", color="C0")
        ax.set_ylim(0, 1.05); ax.grid(alpha=.3)
        ax2 = ax.twinx()
        for msk, lab, c in [(True, "$\\sigma_{SF}$ (LOS)", "C1"),
                            (False, "$\\sigma_{SF}$ (NLOS)", "C3")]:
            s = []
            for e in ELEVATIONS:
                lm = results[e]["has_los"].astype(bool)
                v = np.array(results[e]["pg_db"], float)
                sub = v[lm if msk else ~lm]
                sub = sub[np.isfinite(sub)]
                s.append(np.std(sub) if len(sub) >= MIN_SAMPLES else np.nan)
            ax2.plot(els, s, "s--", color=c, label=lab)
        ax2.set_ylabel("$\\sigma_{SF}$ (dB)")
        h1, l1 = ax.get_legend_handles_labels()
        h2, l2 = ax2.get_legend_handles_labels()
        ax.legend(h1 + h2, l1 + l2, fontsize=8, loc="lower right")
        ax.set_title("LOS probability and shadow-fading std. dev.")
    else:
        for ax, el in zip(axes[:-1], ELEVATIONS):
            for k, _, lab_en, _ in LSPS:
                c = results[el].get(f"corr_{k}")
                if c is None:
                    continue
                ax.plot(c["d"], c["R"], "o-", ms=3, lw=1.4,
                        label=f"{lab_en} (1/e: {c['d_1e']:.1f} m)"
                        if np.isfinite(c["d_1e"]) else lab_en)
            ax.axhline(np.exp(-1), color="k", ls="--", lw=1, alpha=.6,
                       label="1/e level")
            ax.set_xlabel("Distance d (m)")
            ax.set_ylabel("Spatial autocorrelation R(d)")
            ax.set_title(f"LSP spatial autocorrelation — elevation {el:.0f}$\\degree$"
                         f" (grid step {GRID_STEP:.0f} m)")
            ax.grid(alpha=.3); ax.legend(fontsize=8); ax.set_ylim(-0.2, 1.05)

    # 互相关矩阵(取第一个仰角)
    el0 = ELEVATIONS[0]
    names = [en for _, _, en, _ in LSPS]
    mat = np.vstack([lsp_values(results[el0], k, lg) for k, _, _, lg in LSPS])
    good = np.all(np.isfinite(mat), axis=0)
    C = np.corrcoef(mat[:, good])
    im = axes[-1].imshow(C, vmin=-1, vmax=1, cmap="RdBu_r")
    axes[-1].set_xticks(range(len(names))); axes[-1].set_yticks(range(len(names)))
    axes[-1].set_xticklabels(names, rotation=45, ha="right", fontsize=8)
    axes[-1].set_yticklabels(names, fontsize=8)
    axes[-1].set_title(f"LSP cross-correlation matrix — "
                       f"elevation {el0:.0f}$\\degree$")
    for i in range(len(names)):
        for j in range(len(names)):
            axes[-1].text(j, i, f"{C[i,j]:.2f}", ha="center", va="center",
                          fontsize=7,
                          color="w" if abs(C[i, j]) > 0.5 else "k")
    plt.colorbar(im, ax=axes[-1], shrink=.8)
    plt.tight_layout()
    out = os.path.join(OUT_DIR, "lsp_correlation.png")
    plt.savefig(out, dpi=130)
    print("\n已保存:", out)
