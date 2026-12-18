# -*- coding: utf-8 -*-
"""同一份路径表上的三种聚类算法对照:簇数 N 对算法的敏感度

为什么要做:3GPP 38.901/38.811 是**生成式**模型(Clause 7.5 的
Step 5-7 全是 "Generate cluster ..."),它不规定如何从数据里**识别**簇。
所以我们报的 N 与表里的 N = 3/4 不是同一套程序产生的。门限敏感度
已量化(全部簇 vs >=1% 功率差约 6 倍),**算法敏感度**此前无法量化,
因为逐路径数据没落盘。dump_paths_b.py 补上了那份数据。

三种算法共用同一套设定,否则对照无意义:
  * 同一个 40 dB 动态范围窗
  * 同一个归一化坐标 (tau/c_DS, dphi/c_ASA, dtheta/c_ZSA),
    即 MCD(multipath component distance)
  * 同一个显著性门限:簇功率占窗内总功率 >= 1%

算法:
  leader  —— 本文用的功率序 leader + 有界半径(cluster_tracking.py)
  dbscan  —— 密度聚类,自带实现(scipy cKDTree,不引入 sklearn)
             注意 DBSCAN 靠密度**传递链接**,簇可被拉成任意形状
  kpmeans —— KPowerMeans(功率加权 k-means,信道文献通行做法)
             K 需预先给定,这里扫 K 并用功率加权的 Calinski-Harabasz
             指标自动选 K

用法:
    python compare_clustering.py --ue 0
    python compare_clustering.py --ue 0 --eps-sweep


【项目索引】
  所属    7. 簇数(三种聚类算法对比)
  论文    fig28_cluster_algorithms;簇数一节的"算法敏感性"表格
  输入    results/path_dump/paths_ue{ii}.npz(dump_paths_b.py)
  输出    results/path_dump/clustering_compare_ue{ii}.npz:
          每个快照的 leader / dbscan / kpm 显著簇数,leader_all / dbscan_all 全部簇数,
          kpm_k(CH 指标选出的 K)
  依赖    cluster_tracking(cluster_paths 与常量)、scipy
  运行    python compare_clustering.py --ue N [--eps 2.5] [--eps-sweep]   约 10-16 分钟 / UE
  结论    (5 个 UE,窗内 >= 500 条径的快照,10-25 / 25-40 / 40-55 / 55-70 / 70-81°)
          leader 17.3/10.2/16.5/15.0/15.7;DBSCAN 4.6/2.5/2.5/1.0/1.0;
          KPowerMeans 7.8/9.1/7.6/4.3/4.0。数值依赖算法,"簇数随仰角下降"不是算法无关的结论
  状态    已完成 UE 0-4
"""
import argparse
import os
import sys
import numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.distance import cdist

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.stdout.reconfigure(encoding="utf-8")
from cluster_tracking import (cluster_paths, C_DS_NS, C_ASA_DEG,   # noqa
                              C_ZSA_DEG, DR_DB, P_STRONG)

DUMP = r"E:\SionnaProjects\results\path_dump"
OUT = r"E:\SionnaProjects\results\path_dump"
BANDS = [(10, 25), (25, 40), (40, 55), (55, 70), (70, 81)]
RNG = np.random.default_rng(3)


# ------------------------------------------------------------------
def norm_coords(tau, phi, theta, state):
    """归一化到 MCD 空间。方位先搬到均值附近再除尺度,避免 ±180 跨越。"""
    s_a = C_ASA_DEG[state]
    ph0 = np.degrees(np.angle(np.mean(np.exp(1j * np.radians(phi)))))
    dphi = (phi - ph0 + 180.0) % 360.0 - 180.0
    return np.c_[tau / C_DS_NS, dphi / s_a, theta / C_ZSA_DEG]


def dbscan(X, eps, min_pts):
    """最小实现的 DBSCAN,返回标签(-1 = 噪声)"""
    T = cKDTree(X)
    nb = T.query_ball_point(X, r=eps)
    core = np.array([len(v) >= min_pts for v in nb])
    lab = np.full(len(X), -1, np.int64)
    cid = 0
    for i in range(len(X)):
        if lab[i] != -1 or not core[i]:
            continue
        stack, lab[i] = [i], cid
        while stack:                       # 密度可达的传递展开
            j = stack.pop()
            for k in nb[j]:
                if lab[k] == -1:
                    lab[k] = cid
                    if core[k]:
                        stack.append(k)
        cid += 1
    return lab


def kpowermeans(X, w, k, n_init=5, iters=60):
    """功率加权 k-means。返回 (标签, 质心, 加权簇内平方和)"""
    best = None
    for _ in range(n_init):
        p = w / w.sum()
        c = X[RNG.choice(len(X), size=k, replace=False, p=p)].copy()
        lab = np.zeros(len(X), np.int64)
        for _ in range(iters):
            D = cdist(X, c, "sqeuclidean")   # 与广播写法等价,但快得多
            new = D.argmin(1)
            if np.array_equal(new, lab):
                break
            lab = new
            for j in range(k):
                m = lab == j
                if m.any():
                    c[j] = (w[m, None] * X[m]).sum(0) / w[m].sum()
        D = ((X - c[lab]) ** 2).sum(1)
        wss = float((w * D).sum())
        if best is None or wss < best[2]:
            best = (lab.copy(), c.copy(), wss)
    return best


def ch_index(X, w, lab, c):
    """功率加权 Calinski-Harabasz。k=1 无定义,返回 -inf"""
    k = len(c)
    if k < 2:
        return -np.inf
    mu = (w[:, None] * X).sum(0) / w.sum()
    wb = np.array([w[lab == j].sum() for j in range(k)])
    bss = float((wb * ((c - mu) ** 2).sum(1)).sum())
    wss = float((w * ((X - c[lab]) ** 2).sum(1)).sum())
    if wss <= 0:
        return -np.inf
    return (bss / (k - 1)) / (wss / max(w.sum() - k, 1e-9))


def n_strong(lab, w, thr=P_STRONG):
    """按簇功率占比计显著簇数;噪声标签不计入"""
    tot = w.sum()
    n = 0
    for j in np.unique(lab):
        if j < 0:
            continue
        if w[lab == j].sum() / tot >= thr:
            n += 1
    return n


# ------------------------------------------------------------------
def run(ue, eps, min_pts, kmax, eps_sweep):
    """对一个 UE 的全部快照跑三种算法,打印仰角档平均并落盘"""
    fn = os.path.join(DUMP, "paths_ue%02d.npz" % ue)
    if not os.path.exists(fn):
        sys.exit("找不到 %s,先运行:python dump_paths_b.py --ue %d"
                 % (fn, ue))
    d = np.load(fn)
    off = np.asarray(d["offset"], np.int64)
    el = np.asarray(d["elev"], float)
    losf = np.asarray(d["los_frac"], float)
    tau_a = np.asarray(d["tau_ns"], float)
    phi_a = np.asarray(d["phi_deg"], float)
    the_a = np.asarray(d["theta_deg"], float)
    pw_a = np.asarray(d["power"], float)
    ns = len(el)
    print("载入 %s:%d 个快照,%d 条路径(落盘窗 %.0f dB)"
          % (os.path.basename(fn), ns, off[-1], float(d["dr_keep_db"])))
    print("聚类窗 %.0f dB,显著性门限 %.0f%% 功率\n" % (DR_DB, 100 * P_STRONG))

    res = {k: np.full(ns, np.nan) for k in
           ("leader", "leader_all", "dbscan", "dbscan_all", "kpm", "kpm_k")}
    for i in range(ns):
        s = slice(off[i], off[i + 1])
        if off[i + 1] - off[i] < 3:
            continue
        tau, phi, the, P = tau_a[s], phi_a[s], the_a[s], pw_a[s]
        state = "LOS" if (np.isfinite(losf[i]) and losf[i] > 1e-9) \
            else "NLOS"
        keep = P >= P.max() * 10.0 ** (-DR_DB / 10.0)   # 统一的 40 dB 窗
        tau, phi, the, P = tau[keep], phi[keep], the[keep], P[keep]
        tau = tau - tau.min()
        if len(P) < 3:
            continue

        A = cluster_paths(tau, phi, the, P, state=state)
        res["leader_all"][i] = len(A)
        res["leader"][i] = int((A[:, 3] >= P_STRONG).sum()) if len(A) else 0

        X = norm_coords(tau, phi, the, state)
        lab = dbscan(X, eps, min_pts)
        res["dbscan_all"][i] = len(set(lab[lab >= 0]))
        res["dbscan"][i] = n_strong(lab, P)

        kk = min(kmax, len(P) - 1)
        best = (-np.inf, 1, None)
        for k in range(2, kk + 1):
            lb, c, _ = kpowermeans(X, P, k)
            v = ch_index(X, P, lb, c)
            if v > best[0]:
                best = (v, k, lb)
        if best[2] is not None:
            res["kpm_k"][i] = best[1]
            res["kpm"][i] = n_strong(best[2], P)
        if (i + 1) % 40 == 0:
            print("  %3d/%d 快照" % (i + 1, ns), flush=True)

    def bmean(v):
        """仰角档平均;档内无有效快照时给 NaN,不触发空切片告警"""
        out = []
        for lo, hi in BANDS:
            x = v[(el >= lo) & (el < hi)]
            x = x[np.isfinite(x)]
            out.append(float(x.mean()) if len(x) else np.nan)
        return out

    from cluster_tracking import MAX_CL
    cap = np.nanmean(res["leader_all"] >= MAX_CL - 0.5)
    if cap > 0.01:
        print("⚠ leader 的全部簇数有 %.0f%% 的快照顶到了 MAX_CL=%d 的上限,"
              % (100 * cap, MAX_CL))
        print("  那一行是封顶值而非实测值。显著簇数不受影响"
              "(>=1%% 功率最多 100 个簇)。\n")

    print("\n" + "=" * 78)
    print("显著簇数(>= %.0f%% 功率),按仰角档平均" % (100 * P_STRONG))
    print("%-26s" % "仰角档" + "".join("%10s" % ("%d-%d" % b)
                                     for b in BANDS))
    for key, lab in (("leader", "leader(本文)"), ("dbscan", "DBSCAN"),
                     ("kpm", "KPowerMeans")):
        row = bmean(res[key])
        print("%-26s" % lab + "".join("%10.1f" % v for v in row))
    print("%-26s" % "38.811 (N)" + "".join("%10s" % "3 / 4" for _ in BANDS))
    print("\n全部簇(不设门限)")
    for key, lab in (("leader_all", "leader"), ("dbscan_all", "DBSCAN")):
        row = bmean(res[key])
        print("%-26s" % lab + "".join("%10.1f" % v for v in row))
    row = bmean(res["kpm_k"])
    print("%-26s" % "KPowerMeans 选出的 K" + "".join("%10.1f" % v for v in row))

    a, b, c = (res["leader"], res["dbscan"], res["kpm"])
    m = np.isfinite(a) & np.isfinite(b) & np.isfinite(c)
    sp = np.nanmax(np.c_[a[m], b[m], c[m]], 1) \
        - np.nanmin(np.c_[a[m], b[m], c[m]], 1)
    print("\n算法间离散度(逐快照,三算法的极差)")
    print("  中位 %.1f,90 分位 %.1f,最大 %.0f 个簇"
          % (np.median(sp), np.percentile(sp, 90), sp.max()))
    print("  相对门限敏感度(全部簇 / 显著簇 = %.1f 倍)作参照"
          % (np.nanmean(res["leader_all"]) / max(np.nanmean(a), 1e-9)))

    if eps_sweep:
        print("\nDBSCAN 的 eps 敏感度(min_pts=%d)" % min_pts)
        print("%-10s" % "eps" + "".join("%10s" % ("%d-%d" % b)
                                        for b in BANDS))
        for e in (1.5, 2.0, 2.5, 3.0, 4.0):
            v = np.full(ns, np.nan)
            for i in range(ns):
                s = slice(off[i], off[i + 1])
                if off[i + 1] - off[i] < 3:
                    continue
                P = pw_a[s]
                state = "LOS" if (np.isfinite(losf[i])
                                  and losf[i] > 1e-9) else "NLOS"
                keep = P >= P.max() * 10.0 ** (-DR_DB / 10.0)
                if keep.sum() < 3:
                    continue
                X = norm_coords(tau_a[s][keep] - tau_a[s][keep].min(),
                                phi_a[s][keep], the_a[s][keep], state)
                v[i] = n_strong(dbscan(X, e, min_pts), P[keep])
            print("%-10.1f" % e + "".join("%10.1f" % x for x in bmean(v)))

    fo = os.path.join(OUT, "clustering_compare_ue%02d.npz" % ue)
    np.savez_compressed(fo, elev=el, eps=eps, min_pts=min_pts, **res)
    print("\n已存 %s" % fo)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--ue", type=int, default=0)
    ap.add_argument("--eps", type=float, default=2.5,
                    help="DBSCAN 半径,默认取与 leader 的 R_ASSIGN 相同")
    ap.add_argument("--min-pts", type=int, default=4)
    ap.add_argument("--kmax", type=int, default=16)
    ap.add_argument("--eps-sweep", action="store_true")
    a = ap.parse_args()
    run(a.ue, a.eps, a.min_pts, a.kmax, a.eps_sweep)
