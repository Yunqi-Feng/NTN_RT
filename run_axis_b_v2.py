# -*- coding: utf-8 -*-
"""轴 B 重跑 v2:绕射开启 + 在线聚类跟踪 + Doppler

为什么必须重跑 v1:
  v1 的 PathSolver 只设了 diffraction=True,实测给出**精确的零绕射功率**
  (mech_diffraction = 0.0000);两个开关都开后,NLOS 下绕射占
  **14-23% 功率**、CL 低 2.2 dB。Doppler spread 与簇结构都依赖多径的
  角度分布,所以 v1 的 spread 与机制占比不可用。

一次跑交付三项:
  1. Doppler shift / drift(几何量,v1 已验证到 1e-3)与 **spread**(信道量)
  2. Stationary time = Δθ_corr / (dθ/dt)
  3. **Cluster birth & death** —— v1 完全没有,因为逐路径数据从未落盘

两种采样:
  * coarse:10-80°,Δθ=0.25°(约 341 快照)-> Doppler、稳态时间、LSP
  * fine  :3 个窗(15/45/75° 各 ±1°),Δθ=0.02°(约 100 快照/窗)
            -> 簇生灭。粗采样看不见:glint 分析实测单条二次反射径能在
               **< 0.01°** 内切换并带走 47-93% 功率,Δθ=0.25° 直接跨过。

v1 的自适应二分细化在此取消 —— 系统的细窗设计比事件触发的二分更可报,
也避免"细化点集依赖触发判据"这一层耦合。

微网格(K 因子)默认关闭:它要对全部路径做 [81, n_path] 的展开,
高仰角下 13.5 万条路径时约 0.3-0.5 s/快照,会把总时长翻倍。
要 K 就加 --grid,届时用 n_side=9 / grid_a=1.143 m —— 孔径扫描实测
9x9(1.14 m)与 15x15(2.0 m)给出的 K 中位数差 0.01-0.24 dB、
d_corr 差 0.03-0.17 m,所以缩小孔径不损失 K。

用法:
    python run_axis_b_v2.py                   # 全部 UE,coarse + fine
    python run_axis_b_v2.py --mode coarse     # 只跑粗扫
    python run_axis_b_v2.py --ue 0 1 2        # 只跑前 3 个 UE
    python run_axis_b_v2.py --grid            # 额外算 K(约翻倍耗时)


【项目索引】
  所属    3. 轨道、Doppler、稳态时间(轴 B 正式版)
  论文    fig01-03 过境几何、fig04-06 Doppler、fig07-08 角度去相关与稳态时间、
          fig22-24 簇数与簇生灭(均经 make_figures.py / gen_matlab.py)
  输入    xml/Paris1/Paris1_sionna.xml
          results/axis_b/axis_b_ue_*.npz(只取 v1 的 15 个 UE 位置,见 ue_list)
  输出    results/axis_b2/b2_ue{ii}_{coarse|fine}.npz,每个快照一行:
          仰角、方位、LSP 标量、LOS Doppler 及其变化率、逐径 Doppler 扩展、
          在线聚类得到的簇数与簇生灭事件等
  依赖    leo_orbit(轨道)、snapshot_pipeline(求解)、cluster_tracking(在线聚类)
  运行    python run_axis_b_v2.py [--mode coarse|fine|both] [--ue ...] [--grid]
  设置    UE 高 1.5 m,代理卫星 20 km,max_depth 4,2e6 采样,
          diffraction 与 edge_diffraction 都开;粗扫 Δθ = 0.25°(281 个快照)
  注意    在线聚类只存了簇参数,没存逐路径数据;要换聚类算法须用 dump_paths_b.py 重跑
  状态    已完成(15 个 UE)
"""
import os
os.environ.setdefault("OPTIX_CACHE_MAXSIZE", "0")
os.environ.setdefault("PYTHONIOENCODING", "utf-8")

import sys
import gc
import time
import glob
import argparse
import numpy as np
import drjit as dr

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from leo_orbit import axis_b_pass, sample_pass, scene_xy_to_latlon   # noqa
from snapshot_pipeline import Snapshotter                             # noqa
from cluster_tracking import (cluster_paths, match_clusters,       # noqa
                              MAX_CL, P_STRONG)

SCENE = r"E:\SionnaProjects\xml\Paris1\Paris1_sionna.xml"
OUT = r"E:\SionnaProjects\results\axis_b2"
OLD = r"E:\SionnaProjects\results\axis_b"
FREQ, PROXY_KM = 2e9, 20.0
C0 = 299792458.0
LAM = C0 / FREQ
D_THETA_COARSE = 0.25
D_THETA_FINE = 0.02
FINE_WINDOWS = [(14.0, 16.0), (44.0, 46.0), (74.0, 76.0)]
CLEAN_EVERY = 100          # Snapshotter 自己不清理 drjit 内核缓存


def ue_list():
    """沿用 v1 的 UE 位置 —— 15 个,全部室外

    3 个室内点((480,-620)、(270,800)、(-260,800))早已移入
    results/axis_b/_rejected_indoor/,所以这里不需要再过滤。
    (旧脚本里残留的 INDOOR 集合是死代码,匹配不到任何文件。)
    """
    return [(float(d["ue"][0]), float(d["ue"][1]))
            for d in (np.load(fn, allow_pickle=True) for fn in
                      sorted(glob.glob(os.path.join(OLD,
                                                    "axis_b_ue_*.npz"))))]


def doppler_from_paths(d, v_enu, r_enu, slant_m, cache):
    """逐径 Doppler(卫星运动项),含代理距离缩放修正

    ★ 代理距离下各径相对 LOS 的偏角是真实值的 R_slant/R_proxy 倍,
      必须缩放 delta_real = delta_proxy * (R_proxy / R_slant)。
      不缩放会把 spread 高估约 70 倍(v1 实测 110 Hz vs 1.6 Hz)。
    """
    th, ph = np.radians(d["theta_r"]), np.radians(d["phi_r"])
    k = np.stack([np.sin(th) * np.cos(ph), np.sin(th) * np.sin(ph),
                  np.cos(th)], axis=1)
    w = d["P"] / d["P"].sum()
    k_los = (w[:, None] * k).sum(0)
    k_los /= np.linalg.norm(k_los)
    rhat = r_enu / np.linalg.norm(r_enu)
    if "s" not in cache:
        cache["s"] = float(np.sign(k_los @ rhat))
        cache["cos"] = float(k_los @ rhat)
    s = cache["s"]
    u_los = s * k_los
    delta = s * k - u_los
    scale = (PROXY_KM * 1e3) / slant_m

    def _sp(uu):
        uu = uu / np.linalg.norm(uu, axis=1, keepdims=True)
        f = -(uu @ v_enu) / LAM
        m = float((w * f).sum())
        return f, m, float(np.sqrt((w * (f - m) ** 2).sum()))

    fd, mean, spread = _sp(u_los + delta * scale)
    _, _, unc = _sp(u_los + delta)
    o = np.argsort(fd)
    cw = np.cumsum(w[o]) / w.sum()
    lo = fd[o][np.searchsorted(cw, 0.005)]
    hi = fd[o][min(np.searchsorted(cw, 0.995), len(fd) - 1)]
    return fd, spread, dict(mean=mean, spread_unc=unc, cos=cache["cos"],
                            w99=float(hi - lo),
                            ptp=float(fd.max() - fd.min()))


def lsp_of(d, fspl):
    """标量 LSP —— 用**全部**路径,不设门限

    剪枝会系统性破坏 DS 与 K:65° / 40 dB 下只剩 2/193147 条路径,
    DS 从 11.6 ns 塌到 2.1 ns。聚类那边另设动态范围窗,两者分开存。
    """
    P = d["P"]
    if P.size == 0:                 # ★ 零路径:深度阴影,记 NaN 不中断
        out = {k: np.nan for k in ("cl_db", "ds_ns", "mean_ex_ns",
                                   "asa_deg", "zsa_deg", "xpr_db")}
        out["n_full"] = 0.0
        for nm in ("specular", "diffuse", "refraction", "diffraction",
                   "los"):
            out["mech_" + nm] = np.nan
        return out
    tot = P.sum()
    w = P / tot
    ex = d["tau"] * 1e9
    ex = ex - ex.min()
    mu = float((w * ex).sum())

    def cs(a):
        r = np.abs((w * np.exp(1j * np.radians(a))).sum())
        return float(np.degrees(np.sqrt(-2 * np.log(max(r, 1e-12)))))

    A = d["A"]
    co = np.abs(A[0, 0]) ** 2 + np.abs(A[1, 1]) ** 2
    cr = np.abs(A[0, 1]) ** 2 + np.abs(A[1, 0]) ** 2
    out = dict(cl_db=-10 * np.log10(tot) - fspl,
               ds_ns=float(np.sqrt((w * (ex - mu) ** 2).sum())),
               mean_ex_ns=mu, asa_deg=cs(d["phi_t"]), zsa_deg=cs(d["theta_t"]),
               xpr_db=10 * np.log10(co.sum() / max(cr.sum(), 1e-30)),
               n_full=float(d["n_full"]))
    for b, nm in ((1, "specular"), (2, "diffuse"), (4, "refraction"),
                  (8, "diffraction")):
        m = (d["inter"] == b).any(axis=0)
        out["mech_" + nm] = float(P[m].sum() / tot) if m.any() else 0.0
    out["mech_los"] = float(P[(d["inter"] == 0).all(axis=0)].sum() / tot)
    return out


def scan(S, ue, snaps, tag, want_grid, fspl):
    """跑一段轨迹,返回落盘用的字典"""
    cache = {}
    rows, CL, IDS, NC, BD = [], [], [], [], []
    prev, prev_ids, next_id = np.zeros((0, 7)), np.array([], np.int64), 0
    t0 = time.perf_counter()
    for i, st in enumerate(snaps):
        d = S.solve(ue, st["elev_deg"], st["azim_scene_deg"])
        g = lsp_of(d, fspl)
        fd, spread, diag = doppler_from_paths(
            d, st["v_enu"], st["r_enu"], st["slant_m"], cache)
        g.update(elev=st["elev_deg"], azim=st["azim_scene_deg"],
                 slant_m=st["slant_m"],
                 excess_loss_db=20 * np.log10(st["slant_m"]
                                              / (PROXY_KM * 1e3)),
                 fd_los_hz=st["fd_los_hz"], dfd_dt_hz_s=st["dfd_dt_hz_s"],
                 dtheta_dt=st["dtheta_dt_deg_s"], fd_mean_hz=diag["mean"],
                 fd_spread_hz=spread, fd_spread_uncorr_hz=diag["spread_unc"],
                 fd_w99_hz=diag["w99"], fd_ptp_hz=diag["ptp"])
        if want_grid:
            F = S.grid_field(d)
            p = np.abs(F[:, 0, 0]) ** 2          # ★ K 必须单极化(VV)
            m1, m2 = p.mean(), (p ** 2).mean()
            sq = np.sqrt(max(2 * m1 ** 2 - m2, 0.0))
            g["k_vv_db"] = (10 * np.log10(max(sq / max(m1 - sq, 1e-30), 1e-6))
                            if m1 - sq > 1e-30 else 30.0)
        # ---- 聚类与跟踪 ----
        state = "LOS" if g["mech_los"] > 1e-9 else "NLOS"
        A = cluster_paths(d["tau"] * 1e9, d["phi_t"], d["theta_t"], d["P"],
                          state=state)
        # ★ 生灭只在**显著簇**(功率占比 >= P_STRONG)上跟踪;
        #   弱簇数量多且不稳定,跟踪它们会把生灭率淹没在虚假事件里。
        #   全部簇仍然落盘,簇数按多个覆盖度分别记录。
        St = A[A[:, 3] >= P_STRONG] if len(A) else A
        ids, next_id, nb, nd = match_clusters(prev, St, prev_ids, next_id,
                                              state=state)
        prev, prev_ids = St, ids
        pad = np.full((MAX_CL, 7), np.nan, np.float32)
        pid = np.full(MAX_CL, -1, np.int64)
        n = min(len(A), MAX_CL)
        pad[:n] = A[:n]
        pid[:min(len(ids), MAX_CL)] = ids[:min(len(ids), MAX_CL)]
        CL.append(pad)
        IDS.append(pid)
        # 簇数:全部 / 显著 / 覆盖 90% 与 95% 窗内功率所需的簇数
        cum = np.cumsum(A[:, 3]) if len(A) else np.array([0.0])
        NC.append((len(A), len(St),
                   int(np.searchsorted(cum, 0.90) + 1) if len(A) else 0,
                   int(np.searchsorted(cum, 0.95) + 1) if len(A) else 0))
        BD.append((nb, nd))
        rows.append(g)
        if (i + 1) % CLEAN_EVERY == 0:
            gc.collect()
            dr.flush_malloc_cache()
            dr.flush_kernel_cache()
        if i % 50 == 0 or i == len(snaps) - 1:
            print("    [%s %3d/%3d] el=%5.2f CL=%6.2f DS=%5.1f "
                  "spread=%5.2f Hz  簇 全%3d 显%2d 90%%%2d  生%d 灭%d"
                  % (tag, i + 1, len(snaps), g["elev"], g["cl_db"],
                     g["ds_ns"], g["fd_spread_hz"], len(A), len(St),
                     NC[-1][2], nb, nd), flush=True)
    el = time.perf_counter() - t0
    print("    %s 完成 %.1f s (%.2f s/快照)" % (tag, el, el / len(snaps)),
          flush=True)
    ks = sorted({k for r in rows for k in r})
    out = {k: np.array([float(r.get(k, np.nan)) for r in rows]) for k in ks}
    BD = np.array(BD)
    NCa = np.array(NC)
    out.update(cl_params=np.stack(CL), cl_ids=np.stack(IDS),
               n_cluster=NCa[:, 0], n_cluster_strong=NCa[:, 1],
               n_cluster_p90=NCa[:, 2], n_cluster_p95=NCa[:, 3],
               n_birth=BD[:, 0], n_death=BD[:, 1],
               d_theta=float(np.median(np.diff(
                   [s["elev_deg"] for s in snaps]))))
    return out


def main():
    """解析参数,逐 UE、逐段(coarse / fine)扫描并落盘;已存在的文件跳过"""
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["coarse", "fine", "both"],
                    default="both")
    ap.add_argument("--ue", type=int, nargs="*", default=None)
    ap.add_argument("--grid", action="store_true")
    a = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    UES = ue_list()
    idx = a.ue if a.ue else list(range(len(UES)))
    print("=" * 96)
    print("轴 B v2   绕射开启 + 在线聚类 + Doppler")
    print("  UE %d 个(沿用 v1 的室外点),模式 %s,微网格(K)%s"
          % (len(idx), a.mode, "开" if a.grid else "关"))
    print("=" * 96, flush=True)

    sat, el_max, t_pk = axis_b_pass(verbose=False)
    plan = []
    if a.mode in ("coarse", "both"):
        s = sample_pass(sat, t_pk, el_min=10.0, el_max=80.0,
                        d_theta=D_THETA_COARSE, freq_hz=FREQ)
        plan.append(("coarse", s))
        print("  coarse: %d 快照, %.2f-%.2f°, 方位漂移 %.2f°"
              % (len(s), s[0]["elev_deg"], s[-1]["elev_deg"],
                 max(x["azim_scene_deg"] for x in s)
                 - min(x["azim_scene_deg"] for x in s)), flush=True)
    if a.mode in ("fine", "both"):
        for lo, hi in FINE_WINDOWS:
            s = sample_pass(sat, t_pk, el_min=lo, el_max=hi,
                            d_theta=D_THETA_FINE, freq_hz=FREQ)
            plan.append(("fine%02.0f" % ((lo + hi) / 2), s))
            print("  fine%02.0f: %d 快照, %.3f-%.3f°, dtheta=%.3f°"
                  % ((lo + hi) / 2, len(s), s[0]["elev_deg"],
                     s[-1]["elev_deg"], D_THETA_FINE), flush=True)
    tot = len(idx) * sum(len(s) for _, s in plan)
    print("  合计 %d 次求解" % tot, flush=True)

    S = Snapshotter(SCENE, freq_hz=FREQ, proxy_km=PROXY_KM,
                    n_side=9, grid_a=1.143)
    S.cfg["edge_diffraction"] = True        # ★ 两个开关都要开
    fspl = 20 * np.log10(4 * np.pi * PROXY_KM * 1e3 * FREQ / C0)
    for ui in idx:
        x, y = UES[ui]
        lat, lon = scene_xy_to_latlon(x, y)
        for tag, snaps in plan:
            fn = os.path.join(OUT, "b2_ue%02d_%s.npz" % (ui, tag))
            if os.path.exists(fn):
                print("  %s 已存在,跳过" % os.path.basename(fn), flush=True)
                continue
            print("  UE %d (%.0f, %.0f) = %.5fN %.5fE  -- %s"
                  % (ui, x, y, lat, lon, tag), flush=True)
            out = scan(S, [x, y, 1.5], snaps, tag, a.grid, fspl)
            np.savez_compressed(fn, ue=np.array([x, y, 1.5]), ue_idx=ui,
                                tag=tag, edge=1, samples=2_000_000, **out)
            print("  已保存 %s" % os.path.basename(fn), flush=True)
    print("完成")


if __name__ == "__main__":
    main()
