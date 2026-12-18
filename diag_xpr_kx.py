# -*- coding: utf-8 -*-
"""XPR 的相关距离对 xpd_coefficient 敏感吗 —— 决定破口 #4 存废

背景(diag_diffuse_pol.py 已证):Sionna 的漫散射去极化是按
alpha = arcsin(sqrt(Kx)) 的**刚性旋转**,与几何无关、单次事件不去极化。
于是 NLOS 的 XPR **绝对值**基本上在报 Kx:
    Kx = 0.1 -> 单次事件 XPR = 9.54 dB
    实测 NLOS 聚合 XPR(10-50°)= 11.27 / 10.10 / 9.01 / 7.80 / 6.48 dB
两者同量级,所以绝对值不构成物理证据。

但**绝对值被 Kx 决定,不等于空间相关结构也被 Kx 决定**:Kx 是常数,
XPR 的空间起伏来自镜面/漫散射配比与几何的变化,那是物理的。

本脚本把 Kx 从 0.1 换到 0.00415(校准到 38.811 的 NLOS XPR 23.8 dB
@10°),在**同一批 2000 点**上对比:
    * XPR 均值        —— 预期大幅变化(确认 Kx 起作用)
    * XPR 的 d_corr   —— 关键:几乎不变则破口 #4 活,显著变则废
    * 线偏振度 r      —— CP->LP 分布结果受同一污染,一并测
    * CL/DS/ASA/ZSA   —— ★ 内置校验:Kx 的旋转是酉的、不改路径几何,
                          这四个量**必须逐点相同**,否则说明改动串了别的东西

r 不需要微网格:取逐路径系数的相干和 H = sum_i A_i(2x2),
再按 f_tx = RHCP 算到达场 e = H f_tx,r 为其线偏振度。
微网格只有 K 因子才需要。


【项目索引】
  所属    8. 极化(XPR 及其相关距离对 Kx 的敏感性)
  论文    不出图;决定 XPR 的空间相关结构能否作为物理结论报告(破口 #4)。
          Kx 从 0.1 改到 0.00415(约 24 倍),结论以运行输出为准
  输入    xml/Paris1/Paris1_sionna.xml;点集复用轴 C 的子集
  输出    results/xpr_kx/kx{Kx}_el{仰角}.npz
  依赖    fast_solver、run_axis_c、analyze_elev_sweep
  运行    python diag_xpr_kx.py [--elev 30] [--azim -154]
  注意    FastSolver 原先的 mat_asphalt 有 bug,本脚本存的同名字段不可用(不影响 XPR)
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
sys.stdout.reconfigure(encoding="utf-8")
from fast_solver import FastSolver                              # noqa
from run_axis_c import nested_subset                            # noqa
from analyze_elev_sweep import one                              # noqa

SCENE = r"E:\SionnaProjects\xml\Paris1\Paris1_sionna.xml"
OUT = r"E:\SionnaProjects\results\xpr_kx"
FREQ, PROXY = 2e9, 20.0
KXS = [0.1, 0.00415]
F_TX = np.array([1.0, 1j]) / np.sqrt(2.0)


def set_kx(S, kx):
    """就地改所有材质的 xpd_coefficient,并回读确认生效"""
    seen = {}
    for o in S.scene.objects.values():
        m = o.radio_material
        if m.name in seen:
            continue
        m.xpd_coefficient = kx
        seen[m.name] = float(np.array(m.xpd_coefficient).ravel()[0])
    return seen


def lin_pol_r(A):
    """逐路径系数的相干和 -> 到达场的线偏振度 r"""
    H = A.sum(axis=2).astype(np.complex128)          # [2,2]
    e = H @ F_TX
    p1, p2 = abs(e[0]) ** 2, abs(e[1]) ** 2
    tot = p1 + p2
    if tot <= 0:
        return np.nan
    a = (p1 - p2) / (2 * tot)
    b = float(np.real(e[0] * np.conj(e[1]))) / tot
    return float(np.hypot(a, b))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--elev", type=float, default=30.0)
    ap.add_argument("--azim", type=float, default=-154.0)
    a = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    PTS, REG = nested_subset()
    print("点集 %d(与轴 C 同一批),仰角 %.0f°,方位 %.0f°"
          % (len(PTS), a.elev, a.azim), flush=True)

    for kx in KXS:
        fn = os.path.join(OUT, "kx%.5f_el%02.0f.npz" % (kx, a.elev))
        if os.path.exists(fn):
            print("  %s 已存在,跳过" % os.path.basename(fn), flush=True)
            continue
        S = FastSolver(SCENE, freq_hz=FREQ, proxy_km=PROXY,
                       samples=2_000_000, edge_diffraction=True)
        got = set_kx(S, kx)
        print("  设 Kx = %.5f -> 回读 %s(单次事件 XPR = %.2f dB)"
              % (kx, sorted(set(got.values())),
                 10 * np.log10((1 - kx) / kx)), flush=True)
        rows, rr = [], []
        t0 = time.perf_counter()
        for i, (x, y) in enumerate(PTS):
            d = S.solve([x, y, 1.5], a.elev, a.azim)
            g, _, _ = S.lsp(d)
            rows.append(g)
            rr.append(lin_pol_r(d["A"]) if d["A"].shape[2] else np.nan)
            if (i + 1) % 400 == 0:
                e = time.perf_counter() - t0
                print("    %5d/%d  %.1f min(剩约 %.1f min)"
                      % (i + 1, len(PTS), e / 60,
                         e / (i + 1) * (len(PTS) - i - 1) / 60), flush=True)
        ks = sorted({k for r in rows for k in r})
        out = {k: np.array([float(r.get(k, np.nan)) for r in rows])
               for k in ks}
        np.savez_compressed(fn, px=PTS[:, 0], py=PTS[:, 1], region=REG,
                            elev=a.elev, azim=a.azim, kx=kx,
                            r_lin=np.array(rr), **out)
        print("  已保存 %s (%.1f min)"
              % (os.path.basename(fn), (time.perf_counter() - t0) / 60),
              flush=True)
        del S

    # ---------------- 对比 ----------------
    D = {}
    for kx in KXS:
        fn = os.path.join(OUT, "kx%.5f_el%02.0f.npz" % (kx, a.elev))
        if os.path.exists(fn):
            D[kx] = np.load(fn)
    if len(D) < 2:
        print("数据不全,无法对比")
        sys.exit(0)

    k0, k1 = KXS
    A0, A1 = D[k0], D[k1]
    print("\n" + "=" * 92)
    print("内置校验:Kx 的旋转是酉的、不改路径几何 -> 这四个量必须逐点相同")
    print("=" * 92)
    print("%-10s %14s %14s %14s %12s"
          % ("量", "Kx=%.3f" % k0, "Kx=%.5f" % k1, "最大逐点差", "判定"))
    for key, tol in (("cl_db", 1e-3), ("ds_ns", 1e-2), ("asa_deg", 1e-2),
                     ("zsa_deg", 1e-2), ("n_full", 0.5)):
        v0 = np.asarray(A0[key], float)
        v1 = np.asarray(A1[key], float)
        g = np.isfinite(v0) & np.isfinite(v1)
        dmax = float(np.max(np.abs(v0[g] - v1[g]))) if g.any() else np.nan
        print("%-10s %14.4f %14.4f %14.3g %12s"
              % (key, np.nanmean(v0), np.nanmean(v1), dmax,
                 "一致" if dmax <= tol else "⚠️ 不一致"))

    print("\n" + "=" * 92)
    print("XPR 与线偏振度对 Kx 的敏感性(NLOS)")
    print("=" * 92)
    print("%-16s %16s %16s %12s"
          % ("量", "Kx=%.3f" % k0, "Kx=%.5f" % k1, "变化"))
    for nm, key, lg in (("XPR 均值 dB", "xpr_db", False),
                        ("线偏振度 r", "r_lin", False)):
        v0 = np.asarray(A0[key], float)
        v1 = np.asarray(A1[key], float)
        los = np.asarray(A0["mech_los"], float) > 1e-9
        s = (~los) & np.isfinite(v0) & np.isfinite(v1)
        m0, m1 = np.nanmean(v0[s]), np.nanmean(v1[s])
        print("%-16s %16.3f %16.3f %12s"
              % (nm, m0, m1, "%+.3f" % (m1 - m0)))

    print("\n%-16s %16s %16s %12s %s"
          % ("d_corr [m]", "Kx=%.3f" % k0, "Kx=%.5f" % k1, "比值", "判定"))
    for nm, key, lg in (("XPR", "xpr_db", False), ("CL", "cl_db", False),
                        ("lgDS", "ds_ns", True)):
        out = []
        for Aa in (A0, A1):
            x = np.asarray(Aa[key], float)
            if lg:
                x = np.log10(np.maximum(x, 1e-3))
            los = np.asarray(Aa["mech_los"], float) > 1e-9
            s = (~los) & np.isfinite(x)
            P = np.c_[Aa["px"], Aa["py"]][s]
            reg = np.asarray(Aa["region"], int)[s]
            out.append(one(P, reg, x[s])[0])
        rat = out[1] / out[0] if np.isfinite(out[0]) and out[0] > 0 else np.nan
        tag = ("不敏感" if np.isfinite(rat) and 0.8 <= rat <= 1.25
               else "⚠️ 敏感")
        print("%-16s %16s %16s %12s %s"
              % (nm, "%.2f" % out[0] if np.isfinite(out[0]) else "—",
                 "%.2f" % out[1] if np.isfinite(out[1]) else "—",
                 "%.2fx" % rat if np.isfinite(rat) else "—",
                 tag if key == "xpr_db" else "(对照,应不敏感)"))
    print("""
判读:
  * XPR 均值应大幅变化(确认 Kx 起作用);CL/DS/ASA/ZSA 必须逐点相同
  * XPR 的 d_corr 若比值在 0.8-1.25 -> 空间相关结构不由 Kx 决定,
    破口 #4(XPR 的相关距离)**成立**,只需声明绝对值标定于 Kx
  * 若显著偏离 -> XPR 的相关距离也是输入参数的函数,不能作为贡献
""")
