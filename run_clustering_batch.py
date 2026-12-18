# -*- coding: utf-8 -*-
"""15 个 UE 的三算法聚类对照:落盘 + 对照 + 跨 UE 汇总

单 UE 的结果不够用:轴 B 一条过境上 LOS/NLOS 状态会来回跳,
40 dB 窗内的径数随之在 ~20 与 ~40000 之间摆动,于是单个 UE 的
仰角档平均会混进两个完全不同的区间(实测 UE0 出现 6.0 -> 11.2
的非单调)。15 个 UE 平均才能判断**仰角趋势是否算法无关**。

每个 UE 两步,都可断点续跑(文件已存在就跳过):
  1. dump_paths_b.py      逐路径落盘   约 2 分钟/UE,58 MB/UE
  2. compare_clustering.py 三算法对照   约 10-16 分钟/UE

★ 磁盘:15 个 UE 的路径转储合计约 900 MB。保留它们是故意的 ——
  以后换别的聚类算法就不必再跑射线追踪。--clean 可在对照完成后删除。

用法:
    python run_clustering_batch.py              # 全部 15 个
    python run_clustering_batch.py --ue 0 1 2   # 指定若干
    python run_clustering_batch.py --summary    # 只汇总,不跑


【项目索引】
  所属    7. 簇数(多 UE 批处理与跨 UE 汇总)
  论文    fig28_cluster_algorithms 的数据(algo_summary.npz)
  输入    results/path_dump/paths_ue*.npz 与 clustering_compare_ue*.npz
  输出    results/path_dump/algo_summary.npz:n_ue、elev、nwin(40 dB 窗内径数)、
          bands 与三种算法的逐快照显著簇数
  依赖    子进程调用 dump_paths_b.py 与 compare_clustering.py
  运行    python run_clustering_batch.py --ue 0 1 2 3 4 ;  --summary 只汇总
  注意    文件头写的是 15 个 UE,实际只跑了 5 个(UE 0-4);每 UE 约 12-18 分钟
  状态    5 个 UE 已完成
"""
import argparse
import glob
import os
import subprocess
import sys
import time
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.stdout.reconfigure(encoding="utf-8")
PY = sys.executable
DUMP = r"E:\SionnaProjects\results\path_dump"
BANDS = [(10, 25), (25, 40), (40, 55), (55, 70), (70, 81)]
ALGOS = [("leader", "leader(本文)"), ("dbscan", "DBSCAN"),
         ("kpm", "KPowerMeans")]


def sh(args):
    """用当前解释器运行一个子脚本,失败即退出;返回耗时 [s]"""
    t0 = time.perf_counter()
    r = subprocess.run([PY] + args, cwd=HERE)
    if r.returncode != 0:
        raise SystemExit("失败:%s (退出码 %d)" % (" ".join(args),
                                               r.returncode))
    return time.perf_counter() - t0


def summary(ues):
    """跨 UE 汇总。按**窗内径数**同时分一次档,因为 40 dB 窗
    在 LOS 下只剩十几条径,那种快照的簇数不可解释。"""
    EL, NW, R = [], [], {k: [] for k, _ in ALGOS}
    nfound = 0
    for ue in ues:
        fc = os.path.join(DUMP, "clustering_compare_ue%02d.npz" % ue)
        fp = os.path.join(DUMP, "paths_ue%02d.npz" % ue)
        if not (os.path.exists(fc) and os.path.exists(fp)):
            continue
        nfound += 1
        c = np.load(fc)
        d = np.load(fp)
        off = np.asarray(d["offset"], np.int64)
        P = np.asarray(d["power"], float)
        nw = np.array([int((P[off[i]:off[i + 1]] >=
                            P[off[i]:off[i + 1]].max() * 1e-4).sum())
                       if off[i + 1] > off[i] else 0
                       for i in range(len(c["elev"]))])
        EL.append(np.asarray(c["elev"], float))
        NW.append(nw)
        for k, _ in ALGOS:
            R[k].append(np.asarray(c[k], float))
    if not nfound:
        print("没有可汇总的结果")
        return
    el = np.concatenate(EL)
    nw = np.concatenate(NW)
    for k in R:
        R[k] = np.concatenate(R[k])
    print("\n" + "=" * 78)
    print("跨 %d 个 UE 汇总,%d 个快照" % (nfound, len(el)))

    def tab(mask, title):
        """打印 mask 选中快照的三算法仰角档平均,返回 {算法: 各档均值}"""
        print("\n%s" % title)
        print("%-20s" % "仰角档" + "".join("%11s" % ("%d-%d" % b)
                                        for b in BANDS))
        rows = {}
        for k, lab in ALGOS:
            row = []
            for lo, hi in BANDS:
                m = mask & (el >= lo) & (el < hi) & np.isfinite(R[k])
                row.append(R[k][m].mean() if m.any() else np.nan)
            rows[k] = np.array(row)
            print("%-20s" % lab + "".join("%11.1f" % v for v in row))
        print("%-20s" % "38.811 (N)" + "".join("%11s" % "3 / 4"
                                               for _ in BANDS))
        n = [int((mask & (el >= lo) & (el < hi)).sum()) for lo, hi in BANDS]
        print("%-20s" % "快照数" + "".join("%11d" % v for v in n))
        return rows

    tab(np.ones(len(el), bool), "全部快照")
    rows = tab(nw >= 500, "只看 40 dB 窗内 >= 500 条径的快照"
                          "(聚类有意义的区间)")

    print("\n仰角趋势是否算法无关")
    for k, lab in ALGOS:
        v = rows[k]
        g = np.isfinite(v)
        if g.sum() < 3:
            print("  %-14s 有效档位不足" % lab)
            continue
        x = np.array([0.5 * (a + b) for a, b in BANDS])[g]
        sl = np.polyfit(x, v[g], 1)[0]
        rat = v[g][0] / v[g][-1] if v[g][-1] > 0 else np.inf
        print("  %-14s 首档/末档 = %.2f 倍,线性斜率 %+.3f /度,%s"
              % (lab, rat, sl, "下降" if sl < 0 else "上升"))
    print("\n判据:三条曲线若同为下降且倍数同量级,则'簇数随仰角下降'"
          "是算法无关的,可照常报;若方向不一致,簇数一节须降级为定性。")

    np.savez_compressed(os.path.join(DUMP, "algo_summary.npz"),
                        n_ue=nfound, elev=el, nwin=nw,
                        bands=np.array(BANDS, float),
                        **{k: R[k] for k, _ in ALGOS})
    print("\n汇总已存 %s" % os.path.join(DUMP, "algo_summary.npz"))

    m = (nw >= 500)
    A = np.c_[[R[k][m] for k, _ in ALGOS]].T
    g = np.isfinite(A).all(1)
    sp = A[g].max(1) - A[g].min(1)
    print("\n算法间极差(窗内 >= 500 条径的 %d 个快照)" % g.sum())
    print("  中位 %.1f,90 分位 %.1f,最大 %.0f;极差/均值中位 %.0f%%"
          % (np.median(sp), np.percentile(sp, 90), sp.max(),
             100 * np.median(sp / A[g].mean(1))))


def main():
    """逐 UE 落盘 + 对比(已有文件跳过),最后跨 UE 汇总"""
    ap = argparse.ArgumentParser()
    ap.add_argument("--ue", type=int, nargs="*", default=list(range(15)))
    ap.add_argument("--summary", action="store_true")
    ap.add_argument("--clean", action="store_true",
                    help="对照完成后删除该 UE 的路径转储以省磁盘")
    a = ap.parse_args()
    os.makedirs(DUMP, exist_ok=True)
    if a.summary:
        summary(a.ue)
        return
    print("=" * 78)
    print("三算法聚类对照批处理   UE %s" % a.ue)
    print("预计 %d 个 UE x 约 12-18 分钟,磁盘约 %.1f GB"
          % (len(a.ue), 0.058 * len(a.ue)))
    print("=" * 78, flush=True)
    t_all = time.perf_counter()
    for n, ue in enumerate(a.ue):
        fp = os.path.join(DUMP, "paths_ue%02d.npz" % ue)
        fc = os.path.join(DUMP, "clustering_compare_ue%02d.npz" % ue)
        print("\n---- UE %d  (%d/%d,已用 %.1f min)"
              % (ue, n + 1, len(a.ue), (time.perf_counter() - t_all) / 60),
              flush=True)
        if os.path.exists(fp):
            print("  路径转储已存在,跳过落盘", flush=True)
        else:
            print("  [1/2] 逐路径落盘…", flush=True)
            print("  落盘用时 %.1f min"
                  % (sh(["dump_paths_b.py", "--ue", str(ue)]) / 60),
                  flush=True)
        if os.path.exists(fc):
            print("  对照结果已存在,跳过", flush=True)
        else:
            print("  [2/2] 三算法对照…", flush=True)
            print("  对照用时 %.1f min"
                  % (sh(["compare_clustering.py", "--ue", str(ue)]) / 60),
                  flush=True)
        if a.clean and os.path.exists(fc) and os.path.exists(fp):
            os.remove(fp)
            print("  已删除路径转储(--clean)", flush=True)
    print("\n全部完成,总用时 %.1f min" % ((time.perf_counter() - t_all) / 60))
    summary(a.ue)


if __name__ == "__main__":
    main()
