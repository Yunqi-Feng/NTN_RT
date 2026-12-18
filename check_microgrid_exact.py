# -*- coding: utf-8 -*-
"""微网格平面波合成 vs 逐阵元真实追踪(synthetic_array=False)

问题:microgrid.field 用平面波近似把单点求解的路径平移到网格上。对镜面反射这是严格的
(20 km 代理卫星的平面波经平面墙反射仍是平面波),对近处的漫散射和绕射是近似。
早先 snapshot_pipeline.validate_grid 是和 Sionna 的 synthetic_array 比 —— 它用的是同一个
近似,所以只验证了实现,没验证近似本身。这里改和逐阵元真实追踪比。

做法(S2 场景,方位 206°,仰角 10/40/70°,每个仰角 LOS、NLOS 点各 5 个):
  - 发端装 7 × 7 的 "V" 极化阵列,边长 2 m(间距 0.333 m ≈ 2.2λ);阵元坐标直接读
    Sionna 的 normalized_positions(PlanarArray 在 y-z 竖直面内,所以同时覆盖水平与竖直偏移)。
  - 真实追踪:synthetic_array=False,种子 42 与 43 各一次(两次之差 = 蒙特卡洛底噪,主要来自
    漫散射采样)。
  - 平面波合成:单阵元求解(种子 42),在同样的 49 个位置上合成。
  - 指标:复场归一化误差 NMSE = Σ|F_a − F_b|² / Σ|F_b|²;功率起伏 γ = Var[P]/E[P]²;
    由 γ 算的 Greenstein K [dB](49 个样本,只作两边对比,不作结果)。
  - 射线数:每源 2e5(正式扫描是 2e6)。49 个源 × 2e6 在 4 GB 卡上 OOM;平面波一侧也用 2e5,
    所以比较的是同一采样密度下的近似误差,不是正式扫描本身的精度。
  - 另做一遍关掉漫散射(只剩直射、镜面、绕射、折射),把近似误差与漫散射分开。
判据:平面波 vs 真实 的误差应与 真实(42) vs 真实(43) 的底噪同量级。

【项目索引】
  所属    2. 求解器辅助(微网格核对)
  输出    results/microgrid/exact_check.txt
  依赖    fast_solver、microgrid、analyze_formal_sweep(点集、LOS 判定)、validation(常量)
  运行    python check_microgrid_exact.py
  状态    2026-12-01 新建
"""
import os
import sys
import time
import numpy as np

sys.stdout.reconfigure(encoding="utf-8")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import validation as V                     # noqa
import analyze_formal_sweep as AF          # noqa
import microgrid as MG                     # noqa
from fast_solver import FastSolver         # noqa
from sionna.rt import PlanarArray          # noqa

OUT = os.path.join(V.ROOT, "results", "microgrid")
N_SIDE, A_GRID = 7, 2.0
ELS = [10, 40, 70]
N_EACH = 5
MAXP = 100_000      # 每源路径缓冲上限;默认 1e6 × 49 源会一次申请 > 1 GB
SAMP = 200_000      # 每源射线数;7×7 阵元 × 2e6 在 4 GB 卡上 OOM,两侧都用 2e5 以保持可比


def exact(S, ue, el, az, seed, arr):
    S.scene.tx_array = arr
    S.scene.transmitters["tx"].position = [float(v) for v in ue]
    S.scene.receivers["rx"].position = S._sat(ue, el, az)
    cfg = dict(S.cfg, synthetic_array=False, seed=seed, max_num_paths_per_src=MAXP)
    p = S.solver(S.scene, **cfg)
    n_valid = int(np.sum(np.asarray(p.valid)))
    if n_valid >= MAXP * N_SIDE ** 2 * 0.99:
        print("  ⚠ 路径数接近缓冲上限,可能被截断", flush=True)
    a, tau = p.cir(out_type="numpy", normalize_delays=False)
    # a: [rx, rx_ant, tx, tx_ant, path, t];无效径的增益为 0,直接相干求和
    F = np.sum(a[0, :, 0, :, :, 0], axis=-1)          # [rx_pol, elem]
    return F.T                                          # [elem, rx_pol]


def main():
    lines = []

    def pr(s=""):
        print(s, flush=True)
        lines.append(s)

    S = FastSolver(V.SCENES["S2"], freq_hz=V.FREQ, proxy_km=V.PROXY, samples=V.SAMPLES,
                   edge_diffraction=True, seed=42, clean_every=0)
    S.cfg["samples_per_src"] = SAMP
    lam = MG.C0 / V.FREQ
    sp = (A_GRID / (N_SIDE - 1)) / lam
    arr = PlanarArray(num_rows=N_SIDE, num_cols=N_SIDE, vertical_spacing=sp, horizontal_spacing=sp,
                      pattern="iso", polarization="V")
    off = np.asarray(arr.normalized_positions).T * lam          # [49, 3]
    single = PlanarArray(num_rows=1, num_cols=1, pattern="iso", polarization="VH")
    pr("阵元偏移范围 x %.2f..%.2f  y %.2f..%.2f  z %.2f..%.2f m(%d 个)"
       % (off[:, 0].min(), off[:, 0].max(), off[:, 1].min(), off[:, 1].max(),
          off[:, 2].min(), off[:, 2].max(), len(off)))

    rows = []
    for diffuse in (True, False):
        S.cfg["diffuse_reflection"] = diffuse
        pr("\n=== 漫散射 %s ===" % ("开" if diffuse else "关"))
        pr("%-4s %-4s %4s | %8s %8s | %7s %7s %7s | %6s %6s %6s"
           % ("仰角", "状态", "点", "NMSE平面", "NMSE底噪", "γ真42", "γ真43", "γ平面", "K真42", "K真43", "K平面"))
        for el in ELS:
            f = AF.load("S2", 42, AF.AZ_REF, el)
            los = AF.los_of(f)
            for state in ("LOS", "NLOS"):
                idx = np.flatnonzero(los if state == "LOS" else ~los)[:N_EACH]
                for i in idx:
                    ue = [f["px"][i], f["py"][i], 1.5]
                    t0 = time.time()
                    E42 = exact(S, ue, el, AF.AZ_REF, 42, arr)
                    E43 = exact(S, ue, el, AF.AZ_REF, 43, arr)
                    S.scene.tx_array = single
                    S.cfg["seed"] = 42
                    d = S.solve(ue, el, AF.AZ_REF)
                    Fp = MG.field(d["A"], d["theta_t"], d["phi_t"], off, lam)[:, :, 0]   # tx 端口 V
                    nm = lambda a, b: float(np.sum(np.abs(a - b) ** 2) / np.sum(np.abs(b) ** 2))
                    e_pw, e_mc = nm(Fp, E42), nm(E43, E42)
                    P = {k: np.abs(F[:, 0]) ** 2 for k, F in (("e42", E42), ("e43", E43), ("pw", Fp))}
                    gam = {k: p.var() / p.mean() ** 2 for k, p in P.items()}
                    K = {k: float(MG.k_moment(p)) for k, p in P.items()}
                    rows.append((diffuse, el, state, e_pw, e_mc, gam["e42"], gam["e43"], gam["pw"],
                                 K["e42"], K["e43"], K["pw"]))
                    pr("%-4d %-4s %4d | %8.4f %8.4f | %7.3f %7.3f %7.3f | %6.1f %6.1f %6.1f   (%.0f s)"
                       % (el, state, i, e_pw, e_mc, gam["e42"], gam["e43"], gam["pw"],
                          K["e42"], K["e43"], K["pw"], time.time() - t0))
        S.scene.tx_array = single

    R = np.array([r[3:] for r in rows], float)
    dif = np.array([r[0] for r in rows])
    pr("\n汇总(中位数):")
    for flag, nm in ((True, "漫散射开"), (False, "漫散射关")):
        m = dif == flag
        pr("  %s:NMSE 平面波 vs 真实 %.4f,真实种子底噪 %.4f;|K平面 − K真42| %.2f dB,|K真43 − K真42| %.2f dB"
           % (nm, np.median(R[m, 0]), np.median(R[m, 1]),
              np.median(np.abs(R[m, 7] - R[m, 5])), np.median(np.abs(R[m, 6] - R[m, 5]))))
    os.makedirs(OUT, exist_ok=True)
    fn = os.path.join(OUT, "exact_check.txt")
    open(fn, "w", encoding="utf-8").write("\n".join(lines) + "\n")
    print("已写入", fn)


if __name__ == "__main__":
    main()
