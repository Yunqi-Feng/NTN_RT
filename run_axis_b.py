# -*- coding: utf-8 -*-
"""轴 B 串联:轨道引擎 -> 逐快照 RT -> 在线聚合 -> 落盘

把三块串起来:
    leo_orbit.py         近天顶过境,10°->80°,dtheta=0.25°,仅上升支(281 快照)
    snapshot_pipeline.py 单点求解 + 分块累加微网格 + 聚合成 13 KB
    本文件               加轨道元数据、逐径 Doppler(含代理距离缩放修正)、
                         glint 事件的自适应二分细化

逐径 Doppler 的关键(方案 §5.2):
    f_D,i = -(1/lam) * u_i . v_sat      u_i = 末跳交互点指向卫星的单位矢量
  代理距离下 u_i 相对 LOS 的偏角是真实值的 R_slant/R_proxy 倍,必须缩放:
      delta_real = delta_proxy * (R_proxy / R_slant)
  不缩放会把 spread 高估约 70 倍(实测 110 Hz vs 1.6 Hz)。

用法:
    python run_axis_b.py                      # 默认 UE,10-80°
    python run_axis_b.py -380 -600 10 80      # UE x y, 仰角下限 上限
"""
import os
os.environ.setdefault("OPTIX_CACHE_MAXSIZE", "0")
os.environ.setdefault("PYTHONIOENCODING", "utf-8")

import sys
import time
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from leo_orbit import axis_b_pass, sample_pass, scene_xy_to_latlon  # noqa
from snapshot_pipeline import Snapshotter                            # noqa

SCENE = r"E:\SionnaProjects\xml\Paris1\Paris1_sionna.xml"
OUT_DIR = r"E:\SionnaProjects\results\axis_b"
FREQ = 2e9
PROXY_KM = 20.0
C0 = 299792458.0
LAM = C0 / FREQ

D_THETA = 0.25
# ---- 事件检测判据 ----
# 只看 CL 会漏掉"功率不变、角度谱重排"的事件 —— 实测 75.37° 处 CL 只变
# 0.75 dB,而 ASA 从 15° 跳到 52.6°,单用 CL 判据整个漏掉。
# 改成三个量各自归一化后取最大:任一超过 1 即判为事件。
REFINE_TOL = dict(cl_db=3.0, lg_ds=0.3, asa_deg=10.0)
REFINE_MIN_DEG = 0.01     # 细化到此分辨率为止
REFINE_MAX = 400          # 细化次数上限,防失控


def feat(g):
    """事件检测用的特征向量"""
    return np.array([float(g["cl_db"]),
                     np.log10(max(float(g["ds_ns"]), 1e-3)),
                     float(g["asa_deg"])])


def fdist(a, b):
    """归一化距离:> 1 即判为突变"""
    t = np.array([REFINE_TOL["cl_db"], REFINE_TOL["lg_ds"],
                  REFINE_TOL["asa_deg"]])
    return float(np.max(np.abs(a - b) / t))


def doppler_from_paths(d, v_enu, r_enu, slant_m, cache):
    """逐径 Doppler(卫星运动项),含代理距离缩放修正"""
    th = np.radians(d["theta_r"])
    ph = np.radians(d["phi_r"])
    k = np.stack([np.sin(th) * np.cos(ph),
                  np.sin(th) * np.sin(ph),
                  np.cos(th)], axis=1)              # [path, 3]
    w = d["P"] / d["P"].sum()
    k_los = (w[:, None] * k).sum(0)
    k_los /= np.linalg.norm(k_los)

    rhat = r_enu / np.linalg.norm(r_enu)            # UE -> 卫星
    # Sionna 的 (theta_r, phi_r) 指向哪一侧?用 LOS 方向定号,只判一次
    if "s" not in cache:
        cache["s"] = float(np.sign(k_los @ rhat))
        cache["cos"] = float(k_los @ rhat)
    s = cache["s"]

    u_los = s * k_los                               # 末跳 -> 卫星
    delta = s * k - u_los                           # 相对 LOS 的偏差
    scale = (PROXY_KM * 1e3) / slant_m              # 代理距离缩放因子

    def _spread(uu):
        uu = uu / np.linalg.norm(uu, axis=1, keepdims=True)
        f = -(uu @ v_enu) / LAM
        m = float((w * f).sum())
        return f, m, float(np.sqrt((w * (f - m) ** 2).sum()))

    fd, mean, spread = _spread(u_los + delta * scale)
    _, _, spread_unc = _spread(u_los + delta)       # 不缩放的对照

    # 与文献对比需要**可比的定义**。Ning 报的"路径间离散度 1-3 Hz"
    # 更像谱宽/极差,而非功率加权 RMS。这里同时给出:
    #   rms   : 功率加权二阶中心矩(本研究的主指标,与 38.901 的 AS 同族)
    #   w99   : 含 99% 功率的最窄频率区间宽度(与"谱宽"可比)
    #   ptp   : 全部路径的极差(含极弱径,对门限极敏感,仅作参照)
    o = np.argsort(fd)
    cw = np.cumsum(w[o]) / w.sum()
    lo = fd[o][np.searchsorted(cw, 0.005)]
    hi = fd[o][min(np.searchsorted(cw, 0.995), len(fd) - 1)]
    return fd, spread, dict(mean=mean, spread_unc=spread_unc,
                            cos=cache["cos"], w99=float(hi - lo),
                            ptp=float(fd.max() - fd.min()))


def main():
    a = sys.argv[1:]
    ue_xy = (float(a[0]), float(a[1])) if len(a) >= 2 else (-380.0, -600.0)
    el_lo = float(a[2]) if len(a) >= 3 else 10.0
    el_hi = float(a[3]) if len(a) >= 4 else 80.0
    ue = [ue_xy[0], ue_xy[1], 1.5]
    os.makedirs(OUT_DIR, exist_ok=True)

    lat, lon = scene_xy_to_latlon(*ue_xy)
    print("=" * 94)
    print("轴 B 扫描   UE 场景 (%.0f, %.0f, 1.5) -> %.5f N  %.5f E"
          % (ue_xy[0], ue_xy[1], lat, lon))
    print("=" * 94)

    sat, el_max, t_pk = axis_b_pass()
    snaps = sample_pass(sat, t_pk, el_min=el_lo, el_max=el_hi,
                        d_theta=D_THETA, freq_hz=FREQ)
    az = np.array([s["azim_scene_deg"] for s in snaps])
    print("  %d 个快照,仰角 %.2f~%.2f°,方位角漂移 %.2f°"
          % (len(snaps), snaps[0]["elev_deg"], snaps[-1]["elev_deg"],
             az.max() - az.min()))

    S = Snapshotter(SCENE, freq_hz=FREQ, proxy_km=PROXY_KM)
    cache = {}

    def run_one(st):
        d = S.solve(ue, st["elev_deg"], st["azim_scene_deg"])
        g = S.aggregate(d, st["elev_deg"], st["azim_scene_deg"], ue)
        fd, spread, diag = doppler_from_paths(
            d, st["v_enu"], st["r_enu"], st["slant_m"], cache)
        g.update(
            slant_m=np.float32(st["slant_m"]),
            excess_loss_db=np.float32(
                20 * np.log10(st["slant_m"] / (PROXY_KM * 1e3))),
            fd_los_hz=np.float32(st["fd_los_hz"]),
            dfd_dt_hz_s=np.float32(st["dfd_dt_hz_s"]),
            dtheta_dt=np.float32(st["dtheta_dt_deg_s"]),
            fd_mean_hz=np.float32(diag["mean"]),
            fd_spread_hz=np.float32(spread),
            fd_spread_uncorr_hz=np.float32(diag["spread_unc"]),
            fd_w99_hz=np.float32(diag["w99"]),
            fd_ptp_hz=np.float32(diag["ptp"]),
            fd_hist=np.histogram(fd - diag["mean"], bins=128,
                                 range=(-20.0, 20.0),
                                 weights=d["P"])[0].astype(np.float32),
        )
        return g

    rows, t0 = [], time.perf_counter()
    for i, st in enumerate(snaps):
        rows.append(run_one(st))
        if i % 40 == 0 or i == len(snaps) - 1:
            r = rows[-1]
            print("  [%3d/%3d] el=%5.2f  CL=%6.2f dB  DS=%6.1f ns  "
                  "ASA=%5.1f  XPR=%5.1f dB  fd=%7.2f kHz  spread=%.2f Hz"
                  % (i + 1, len(snaps), r["elev"], r["cl_db"], r["ds_ns"],
                     r["asa_deg"], r["xpr_db"], r["fd_los_hz"] / 1e3,
                     r["fd_spread_hz"]))
    t_uni = time.perf_counter() - t0
    print("  均匀扫描完成 %.1f s  (%.2f s/快照)" % (t_uni, t_uni / len(snaps)))

    # ---- 突变事件:自适应二分细化 ----
    print("\n自适应细化: CL/lgDS/ASA 任一超过 (%.0f dB, %.1f, %.0f°) "
          "的区间二分到 %.2f°"
          % (REFINE_TOL["cl_db"], REFINE_TOL["lg_ds"],
             REFINE_TOL["asa_deg"], REFINE_MIN_DEG))
    el = np.array([float(r["elev"]) for r in rows])
    F = np.array([feat(r) for r in rows])
    jumps = [(el[i], el[i + 1], F[i], F[i + 1], fdist(F[i], F[i + 1]))
             for i in range(len(el) - 1)
             if fdist(F[i], F[i + 1]) > 1.0]
    print("  检出 %d 处突变" % len(jumps))

    el_all = np.array([s["elev_deg"] for s in snaps])
    extra, n_ref = [], 0
    for lo, hi, f_lo, f_hi, dist in jumps:
        d_cl, d_ds, d_as = f_hi - f_lo          # 原始跳变幅度(带符号)
        while hi - lo > REFINE_MIN_DEG and n_ref < REFINE_MAX:
            mid = 0.5 * (lo + hi)
            stm = dict(snaps[int(np.argmin(np.abs(el_all - mid)))])
            stm["elev_deg"] = mid
            g = run_one(stm)
            extra.append(g)
            n_ref += 1
            # 二分方向:中点更像哪一侧
            if fdist(feat(g), f_lo) > fdist(feat(g), f_hi):
                hi, f_hi = mid, feat(g)
            else:
                lo, f_lo = mid, feat(g)
        print("    ΔCL %+6.2f dB  ΔlgDS %+5.2f  ΔASA %+6.1f°  "
              "-> 边界 %.3f°,宽度 %.3f°"
              % (d_cl, d_ds, d_as, 0.5 * (lo + hi), hi - lo))
    print("  细化用了 %d 次额外求解" % n_ref)

    # ---- 落盘 ----
    allr = sorted(rows + extra, key=lambda r: float(r["elev"]))
    ka = [k for k, v in allr[0].items() if isinstance(v, np.ndarray)]
    ks = sorted({k for r in allr for k, v in r.items()
                 if isinstance(v, (np.floating, np.integer, int, float))})
    out = {k: np.stack([r[k] for r in allr]) for k in ka}
    out.update({k: np.array([float(r.get(k, 0.0)) for r in allr])
                for k in ks})
    out["ue"] = np.asarray(ue, np.float32)
    out["n_uniform"], out["n_refined"] = len(rows), len(extra)
    fn = os.path.join(OUT_DIR, "axis_b_ue_%+05d_%+05d.npz"
                      % (ue_xy[0], ue_xy[1]))
    np.savez_compressed(fn, **out)
    print("\n已保存 %s  (%.1f MB, %d 个快照)"
          % (fn, os.path.getsize(fn) / 1e6, len(allr)))

    # ---- 概览 ----
    print("\n" + "=" * 94)
    print("LSP 随仰角(每 5° 抽样)")
    print("=" * 94)
    print("%8s %9s %9s %8s %8s %9s %11s %11s"
          % ("仰角", "CL dB", "DS ns", "ASA", "ZSA", "XPR dB",
             "f_D kHz", "spread Hz"))
    els = np.array([float(r["elev"]) for r in allr])
    for tgt in np.arange(el_lo, el_hi + 0.1, 5.0):
        r = allr[int(np.argmin(np.abs(els - tgt)))]
        print("%8.2f %9.2f %9.1f %8.2f %8.2f %9.2f %11.2f %11.3f"
              % (r["elev"], r["cl_db"], r["ds_ns"], r["asa_deg"],
                 r["zsa_deg"], r["xpr_db"], r["fd_los_hz"] / 1e3,
                 r["fd_spread_hz"]))

    sp = np.array([float(r["fd_spread_hz"]) for r in allr])
    spu = np.array([float(r["fd_spread_uncorr_hz"]) for r in allr])
    w99 = np.array([float(r["fd_w99_hz"]) for r in allr])
    ptp = np.array([float(r["fd_ptp_hz"]) for r in allr])
    print("\nDoppler spread(卫星运动项,已做代理距离缩放)")
    print("  功率加权 RMS(主指标)         : %.3f ~ %.3f Hz"
          % (sp.min(), sp.max()))
    print("  含 99%% 功率的谱宽(可比文献)  : %.3f ~ %.3f Hz"
          % (w99.min(), w99.max()))
    print("  全部路径极差(含极弱径,仅参照): %.2f ~ %.2f Hz"
          % (ptp.min(), ptp.max()))
    print("  不缩放则 RMS 为 %.1f ~ %.1f Hz,高估 %.0f 倍"
          % (spu.min(), spu.max(), float(np.mean(spu / np.maximum(sp, 1e-9)))))
    print("  Ning (ICCC 2024) 报的路径间离散度 1-3 Hz —— 其定义更接近"
          "谱宽/极差,与 RMS 不可直接比")
    print("  LOS 判号自检: k_los . rhat = %+.4f (应接近 +1 或 -1)"
          % cache.get("cos", float("nan")))


if __name__ == "__main__":
    main()
