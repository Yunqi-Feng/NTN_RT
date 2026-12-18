# -*- coding: utf-8 -*-
"""
曼哈顿立面材质敏感性检查(2026-12-10)

问题:map_11 场景里没有 FISP/LPC/OSM 材质记录的楼(3119 块,LCZ2a 立面约 82%)按规则默认赋 ITU concrete。
这是假设。本脚本在只把这些'规则默认'立面换成 ITU brick 的场景(xml/Manhattan_map11_defbrick,
manhattan_scene.py --default=brick 建,几何与基线逐三角形数相同)上,重算正式扫描的一部分格子,
与基线 MH(results/manhattan_formal)逐点配对比较。

  格子    种子 42;方位 71°(近沿街)与 206°(参考方位);仰角 10 / 30 / 70°;三区各 1000 点(与正式扫描同一组点)
  求解    与 manhattan_formal_sweep 完全相同(同 one() / cell(),只换场景)
  输出    results/manhattan_material/DB_s42_az*_el*.npz(字段同正式扫描);compare.txt(analyze 子命令)
  依赖    manhattan_formal_sweep(points、one、cell)、manhattan_cenni(求解参数)

用法:
  python -I manhattan_material_test.py run        (约 2.5 h,已有文件跳过)
  python -I manhattan_material_test.py analyze
"""
import os
import sys
import time

import numpy as np

ROOT = r"E:\SionnaProjects"
sys.path.insert(0, ROOT)
sys.stdout.reconfigure(encoding="utf-8")
import manhattan_cenni as MC                               # noqa: E402
import manhattan_formal_sweep as MF                        # noqa: E402

SCENE = os.path.join(ROOT, "xml", "Manhattan_map11_defbrick", "Manhattan_map11_defbrick_sionna.xml")
OUT = os.path.join(ROOT, "results", "manhattan_material")
CELLS = [(42, az, el) for el in (10.0, 30.0, 70.0) for az in (71.0, 206.0)]
VAR = "DB"
REGN = {0: "LCZ1", 1: "LCZ2a", 2: "LCZ2b"}


def fname(seed, az, el):
    return os.path.join(OUT, "%s_s%d_az%03.0f_el%02.0f.npz" % (VAR, seed, az % 360, el))


def solver(seed):
    from fast_solver import FastSolver
    return FastSolver(SCENE, freq_hz=MC.FREQ, proxy_km=MC.PROXY, samples=MC.SAMPLES,
                      edge_diffraction=True, seed=seed, refraction=False)


def run():
    os.makedirs(OUT, exist_ok=True)
    MC.keep_awake()
    P, reg = MF.points()
    todo = [c for c in CELLS if not os.path.exists(fname(*c))]
    print("场景 %s\n共 %d 格,待跑 %d(每格 %d 点)" % (SCENE, len(CELLS), len(todo), len(P)), flush=True)
    S = solver(42) if todo else None
    T0 = time.perf_counter()
    for k, (seed, az, el) in enumerate(todo):
        rows, pdps, apss, dt = MF.cell(S, P, az, el, tag="DB")
        ks = sorted({kk for r in rows for kk in r})
        out = {kk: np.array([float(r.get(kk, np.nan)) for r in rows]) for kk in ks}
        np.savez_compressed(fname(seed, az, el), px=P[:, 0], py=P[:, 1], region=reg, elev=el, azim=az,
                            samples=MC.SAMPLES, seed=seed, scene=VAR, base_scene="Manhattan_map11_defbrick",
                            refraction=False, pdp=np.stack(pdps), aps=np.stack(apss), t_solve=dt, **out)
        e = time.perf_counter() - T0
        print("  已保存 az %03.0f el %02.0f(%.2f s/点);%d/%d,已用 %.1f h,剩约 %.1f h"
              % (az, el, dt.mean(), k + 1, len(todo), e / 3600, e / (k + 1) * (len(todo) - k - 1) / 3600),
              flush=True)
    print("DONE", flush=True)


def analyze():
    lines = []

    def pr(s=""):
        print(s); lines.append(s)

    keys = ["cl_db", "ds_ns", "asa_deg", "zsa_deg", "xpr_db", "k_dual", "k_rr", "mech_diffuse", "mat_wall_concrete", "mat_wall_brick"]
    LOG = {"ds_ns", "asa_deg", "zsa_deg"}     # 这三项比 log10(与 38.811 的 lgDS 等同口径;ds 的 1e-9 在差里抵消)
    pr("立面材质敏感性:规则默认立面 concrete(基线 MH)→ brick(DB),种子 42,同一组点逐点配对")
    pr("每格:LOS 判定翻转;NLOS 点 均值差 DB−MH 与 |Δ| 中位 / p90;方位噪声参照 = 正式扫描同仰角 8 方位均值的极差")
    for el in (10.0, 30.0, 70.0):
        for az in (71.0, 206.0):
            fd, fb = fname(42, az, el), MF.fname(42, az, el)
            if not (os.path.exists(fd) and os.path.exists(fb)):
                pr("  缺 az %03.0f el %02.0f" % (az, el)); continue
            D, B = np.load(fd), np.load(fb)
            assert np.allclose(D["px"], B["px"]) and np.allclose(D["py"], B["py"])
            losD, losB = D["mech_los"] > 1e-9, B["mech_los"] > 1e-9
            pr("\n  仰角 %2.0f° 方位 %3.0f°  LOS 翻转 %d 点" % (el, az, int((losD != losB).sum())))
            for r in (0, 1, 2):
                m = B["region"] == r
                for st, s in (("NLOS", ~losB), ("LOS", losB)):
                    sel = m & s & (losD == losB)
                    if sel.sum() < 30:
                        continue
                    parts = []
                    for k in keys:
                        if k not in B.files or k not in D.files:
                            continue
                        a, b = np.asarray(B[k], float)[sel], np.asarray(D[k], float)[sel]
                        if k in LOG:
                            a, b = np.log10(a), np.log10(b)
                        ok = np.isfinite(a) & np.isfinite(b)
                        if ok.sum() < 30:
                            continue
                        d = b[ok] - a[ok]
                        if k.startswith("mat_"):
                            parts.append("%s %.2f→%.2f" % (k[9:], a[ok].mean(), b[ok].mean()))
                        else:
                            parts.append("%s %+.2f(%.2f/%.2f)" % (k, d.mean(), np.median(np.abs(d)),
                                                                 np.percentile(np.abs(d), 90)))
                    pr("    %-5s %-4s n=%4d  %s" % (REGN[r], st, sel.sum(), "  ".join(parts)))
    with open(os.path.join(OUT, "compare.txt"), "w", encoding="utf-8") as fo:
        fo.write("\n".join(lines) + "\n")


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "analyze"
    {"run": run, "analyze": analyze}[cmd]()
