# -*- coding: utf-8 -*-
"""把轴 B 一条过境的**逐条路径**落盘,供聚类算法对照用

动机:轴 B v2 的聚类是**在线**做的,只存了簇参数与聚合直方图,
逐路径的 (tau, phi, theta, P) 从未落盘。于是"换一个聚类算法会得到
什么 N"这个问题无法事后回答 —— 而 38.901/38.811 是生成式模型,
根本没有规定聚类方法,这个敏感度正是簇数结果最大的未量化不确定度。

本脚本只重跑**一个 UE** 的粗扫(281 个快照),把路径表存下来。
设置与 run_axis_b_v2.py 逐项一致(2e6 采样、max_depth=4、
两个绕射开关都开、代理卫星 20 km),否则对照没有意义。

用法:
    python dump_paths_b.py                 # 默认 UE 0
    python dump_paths_b.py --ue 3 --max-snap 60
输出:results/path_dump/paths_ue{ii}.npz


【项目索引】
  所属    7. 簇数(为聚类算法对比准备逐路径数据)
  论文    fig28_cluster_algorithms 的原始数据
  输入    xml/Paris1/Paris1_sionna.xml;轨道与 UE 位置同 run_axis_b_v2.py
  输出    results/path_dump/paths_ue{ii}.npz:逐路径 tau_ns、phi_deg、theta_deg、power,
          以 offset 切片到各快照;另存 elev、los_frac、n_full(60 dB 窗内保留)
  依赖    leo_orbit、snapshot_pipeline、run_axis_b_v2(ue_list 与常量)
  运行    python dump_paths_b.py --ue N      约 2 分钟 / UE,文件 30-200 MB / UE
  状态    已完成 UE 0-4(其余 10 个 UE 未跑)
"""
import argparse
import os
import sys
import time
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.stdout.reconfigure(encoding="utf-8")
from leo_orbit import axis_b_pass, sample_pass                   # noqa
from snapshot_pipeline import Snapshotter                        # noqa
from run_axis_b_v2 import ue_list, SCENE, FREQ, PROXY_KM, C0     # noqa
from run_axis_b_v2 import D_THETA_COARSE                         # noqa

OUT = r"E:\SionnaProjects\results\path_dump"
DR_KEEP_DB = 60.0      # 落盘时的动态范围窗,比聚类用的 40 dB 宽,
#                        这样门限敏感性仍可事后重算


def main():
    """重跑一个 UE 的 281 个快照,把 60 dB 窗内的逐路径参数落盘"""
    ap = argparse.ArgumentParser()
    ap.add_argument("--ue", type=int, default=0)
    ap.add_argument("--max-snap", type=int, default=0,
                    help="只跑前 N 个快照(0 = 全部 281)")
    a = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)

    UES = ue_list()
    x, y = UES[a.ue]
    sat, el_max, t_pk = axis_b_pass(verbose=False)
    snaps = sample_pass(sat, t_pk, el_min=10.0, el_max=80.0,
                        d_theta=D_THETA_COARSE, freq_hz=FREQ)
    if a.max_snap:
        snaps = snaps[:a.max_snap]

    print("=" * 76)
    print("逐路径落盘   UE %d (%.0f, %.0f),%d 个快照,仰角 %.2f-%.2f 度"
          % (a.ue, x, y, len(snaps), snaps[0]["elev_deg"],
             snaps[-1]["elev_deg"]))
    print("设置与 run_axis_b_v2.py 一致:2e6 采样,max_depth=4,"
          "edge_diffraction=True,代理 %.0f km" % PROXY_KM)
    print("=" * 76, flush=True)

    S = Snapshotter(SCENE, freq_hz=FREQ, proxy_km=PROXY_KM,
                    n_side=9, grid_a=1.143)
    S.cfg["edge_diffraction"] = True
    fspl = 20 * np.log10(4 * np.pi * PROXY_KM * 1e3 * FREQ / C0)

    TAU, PHI, THE, PWR, OFF, EL, LOS, NF = [], [], [], [], [0], [], [], []
    t0 = time.perf_counter()
    for i, st in enumerate(snaps):
        d = S.solve([x, y, 1.5], st["elev_deg"], st["azim_scene_deg"])
        P = np.asarray(d["P"], float)
        n_full = int(P.size)
        if n_full:
            keep = P >= P.max() * 10.0 ** (-DR_KEEP_DB / 10.0)
            tau = np.asarray(d["tau"], float)[keep] * 1e9
            TAU.append(tau - tau.min())            # 超量时延 [ns]
            PHI.append(np.asarray(d["phi_t"], float)[keep])
            THE.append(np.asarray(d["theta_t"], float)[keep])
            PWR.append(P[keep])
            los = float(P[(d["inter"] == 0).all(axis=0)].sum() / P.sum())
        else:
            los = np.nan
        OFF.append(OFF[-1] + (int(keep.sum()) if n_full else 0))
        EL.append(st["elev_deg"])
        LOS.append(los)
        NF.append(n_full)
        if (i + 1) % 20 == 0 or i == len(snaps) - 1:
            el_s = time.perf_counter() - t0
            print("  %3d/%d  仰角 %5.2f  路径 %5d (存 %5d)  用时 %.1f s"
                  % (i + 1, len(snaps), st["elev_deg"], n_full,
                     OFF[-1] - OFF[-2], el_s), flush=True)

    if not TAU:
        sys.exit("全部快照都没有路径,检查 UE 位置与场景")
    fn = os.path.join(OUT, "paths_ue%02d.npz" % a.ue)
    np.savez_compressed(
        fn, ue=np.array([x, y, 1.5]), ue_idx=a.ue,
        tau_ns=np.concatenate(TAU).astype(np.float32),
        phi_deg=np.concatenate(PHI).astype(np.float32),
        theta_deg=np.concatenate(THE).astype(np.float32),
        power=np.concatenate(PWR).astype(np.float64),
        offset=np.array(OFF, np.int64),          # 快照 i 的切片 [off[i], off[i+1])
        elev=np.array(EL, float), los_frac=np.array(LOS, float),
        n_full=np.array(NF, np.int64), dr_keep_db=DR_KEEP_DB,
        edge=1, samples=2_000_000, fspl_db=fspl)
    print("\n已存 %s" % fn)
    print("  %d 个快照,%d 条路径,文件 %.1f MB"
          % (len(snaps), OFF[-1], os.path.getsize(fn) / 1e6))
    print("  下一步:python compare_clustering.py --ue %d" % a.ue)


if __name__ == "__main__":
    main()
