# -*- coding: utf-8 -*-
"""轴 C:方位角扫描 —— 补掉唯一未验证的维度

为什么必须做:到目前为止全部结果都在单一方位 AZ = -154° 上。而
diag_street_orient.py 实测场景是**规则矩形路网**,两个主导墙面走向
66° 与 156°(相差 90°),而 -154° 等效于 26°(mod 180),距两者
分别 40° 与 50° —— 恰好是"既不沿街也不穿街"的近对角方位,遮挡最重。

这直接影响已报的结论:10° 时 RT 的 LOS 占比 6.9% 对标准的 28.2%
(差 4.11x),若 26° 本就是最坏方位,则这个差距里有相当一部分来自
方位而非物理。方位平均后会向标准靠。

设计:
  * 方位 21 / 66 / 111 / 156°,45° 间隔覆盖 180° 独立范围
    (街道峡谷在 180° 旋转下对称)。66 与 156 沿两组街道,
    21 与 111 为两条对角 —— 故意包含最好与最坏两种极端。
  * 仰角 10 / 30 / 50 / 70°:覆盖最低(方位影响最大)、lgZSA 的
    U 形谷底(30-40°)、中段、高段。
  * 点集取 run_elev_sweep 的 1500/区域 的**前 1000 个**。
    build_points 用固定种子的同一置换,所以 perm[:1000] 是
    perm[:1500] 的嵌套子集 —— 现有 -154° 数据在这四个仰角上可直接
    取同样的点,**白送第 5 个方位**,无需重跑。

⚠️ 未测:180° 歧义。卫星从街道一端照射与从另一端照射,对规则路网的
   位置集合统计上应当相近,但本扫描不覆盖。

用法:
    python run_axis_c.py                       # 全部 4 方位 x 4 仰角
    python run_axis_c.py --azims 66 156        # 只跑沿街两个


【项目索引】
  所属    4. LOS 概率与方位依赖(轴 C:固定仰角,改方位)
  论文    fig13_dcorr_azimuth_mean、fig26_azimuth_ratio、fig11_kappa 的方位维;
          也是 horizon_los.py 的 RT 验证参照
  输入    xml/Paris1/Paris1_sionna.xml;点集复用 run_elev_sweep.build_points
          (每区前 1000 个,与仰角扫描嵌套,见 nested_subset)
  输出    results/axis_c/c_az{方位}_el{仰角}.npz:px、py、region 与各 LSP 标量
  依赖    fast_solver.FastSolver、run_elev_sweep
  运行    python run_axis_c.py [--azims ...] [--elevs ...]
  设置    方位 21/66/111/156°(66 与 156 为沿街,21 与 111 为对角),仰角 10/30/50/70°;
          -154° 的结果直接取自仰角扫描
  注意    FastSolver 原先的 mat_asphalt 有 bug(见 fast_solver.py),已存盘的该字段不可用
  状态    已完成
"""
import os
os.environ.setdefault("OPTIX_CACHE_MAXSIZE", "0")
os.environ.setdefault("PYTHONIOENCODING", "utf-8")

import sys
import time
import argparse
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from fast_solver import FastSolver                              # noqa
from run_elev_sweep import build_points, SCENE, FREQ, PROXY, CENTERS  # noqa

OUT = r"E:\SionnaProjects\results\axis_c"
AZIMS = [21.0, 66.0, 111.0, 156.0]
ELEVS = [10.0, 30.0, 50.0, 70.0]
N_PER_REGION = 1000          # 取现有 1500 的前 1000(嵌套子集)
SAMPLES = 2_000_000


def nested_subset():
    """取 run_elev_sweep 点集每个区域的前 N_PER_REGION 个

    build_points 内部对每个区域做 rng.permutation(n0)[:1500],
    返回时按区域顺序堆叠。所以按区域切片取前 1000 个,
    得到的是 perm[:1500] 的嵌套子集 —— 与现有 -154° 数据同点。
    """
    P, R = build_points(verbose=False)
    keep = np.concatenate([np.flatnonzero(R == r)[:N_PER_REGION]
                           for r in np.unique(R)])
    keep.sort()
    return P[keep], R[keep]


def main():
    """逐 (方位, 仰角) 求解全部点并落盘;已存在的文件跳过"""
    ap = argparse.ArgumentParser()
    ap.add_argument("--azims", type=float, nargs="*", default=AZIMS)
    ap.add_argument("--elevs", type=float, nargs="*", default=ELEVS)
    a = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    print("载入几何与布点…", flush=True)
    PTS, REG = nested_subset()
    for r in np.unique(REG):
        print("  区域 %d 中心 (%.0f, %.0f): %d 点"
              % (r, CENTERS[int(r)][0], CENTERS[int(r)][1], (REG == r).sum()))
    tot = len(PTS) * len(a.azims) * len(a.elevs)
    print("合计 %d 点 x %d 方位 x %d 仰角 = %d 次求解"
          % (len(PTS), len(a.azims), len(a.elevs), tot), flush=True)
    print("  方位 %s(场景坐标,主导街道走向 66° 与 156°)"
          % ", ".join("%.0f°" % z for z in a.azims), flush=True)

    S = FastSolver(SCENE, freq_hz=FREQ, proxy_km=PROXY, samples=SAMPLES,
                   edge_diffraction=True)
    for az in a.azims:
        for el in a.elevs:
            fn = os.path.join(OUT, "c_az%03.0f_el%02.0f.npz" % (az % 360, el))
            if os.path.exists(fn):
                print("  %s 已存在,跳过" % os.path.basename(fn), flush=True)
                continue
            rows, pdps, apss = [], [], []
            t0 = time.perf_counter()
            for i, (x, y) in enumerate(PTS):
                d = S.solve([x, y, 1.5], el, az)
                g, pd, ap = S.lsp(d)
                rows.append(g)
                pdps.append(pd)
                apss.append(ap)
                if (i + 1) % 250 == 0:
                    e = time.perf_counter() - t0
                    print("    az %.0f el %.0f  %5d/%d  %.1f min"
                          "(剩约 %.1f min)"
                          % (az, el, i + 1, len(PTS), e / 60,
                             e / (i + 1) * (len(PTS) - i - 1) / 60),
                          flush=True)
            ks = sorted({k for r in rows for k in r})
            out = {k: np.array([float(r.get(k, 0.0)) for r in rows])
                   for k in ks}
            np.savez_compressed(fn, px=PTS[:, 0], py=PTS[:, 1], region=REG,
                                elev=el, azim=az, samples=SAMPLES, edge=1,
                                pdp=np.stack(pdps), aps=np.stack(apss), **out)
            print("  已保存 %s (%d 点, %.1f min)"
                  % (os.path.basename(fn), len(PTS),
                     (time.perf_counter() - t0) / 60), flush=True)
    print("完成")


if __name__ == "__main__":
    main()
