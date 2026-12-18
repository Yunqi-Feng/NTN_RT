# -*- coding: utf-8 -*-
"""Sionna 的漫散射去极化 vs Cenni ER 模型 —— 方案 §8bis.4 / 开工前必做 #1

源码已给出结构性答案:Sionna 的漫散射 Jones 矩阵是
    [[ sqrt(1-Kx), -sqrt(Kx) ],
     [ sqrt(Kx),    sqrt(1-Kx) ]]
即按 alpha = arcsin(sqrt(Kx)) 的**纯旋转**,与几何无关、确定性、酉。
而 Cenni 的 ER 模型里极化矢量 p_s 由散射几何决定。两者结构不等价。

本脚本用单面墙(内置 simple_reflector)实测确认三点:
  1. 漫散射路径的 2x2 是否为旋转(H^H H 正比于 I -> 保偏振度,不去极化)
  2. 交叉极化比是否与入射角/散射角无关
  3. 是否按 arcsin(sqrt(Kx)) 随 xpd_coefficient 变化

若三点都成立,则 Sionna 在**单次散射事件**上无法产生部分去极化,
方案 §8bis.4 的折中选项"只报镜面机制的 XPR、漫散射作为 limitation"
就是被迫的,而非可选的。


【项目索引】
  所属    8. 极化(Sionna 漫散射的去极化模型)
  论文    limitation:漫散射的去极化是"按 arcsin(sqrt(Kx)) 的刚性旋转",
          与 Kx 一个标量材质常数绑定,不随几何变化
  输入    无(只开漫散射的单面场景)
  输出    只打印
  依赖    sionna.rt
  运行    python diag_diffuse_pol.py
  状态    已完成
"""
import os
os.environ.setdefault("OPTIX_CACHE_MAXSIZE", "0")
os.environ.setdefault("PYTHONIOENCODING", "utf-8")

import sys
import numpy as np
import sionna.rt as rt

sys.stdout.reconfigure(encoding="utf-8")
FREQ = 2e9


def run(kx, inc_deg, sca_deg, R=30.0, samples=2_000_000):
    """Tx 以 inc_deg 入射、Rx 置于 sca_deg 散射方向,只开漫散射"""
    s = rt.load_scene(rt.scene.simple_reflector)
    for o in s.objects.values():
        o.radio_material = rt.RadioMaterial(
            "w_%g" % kx, relative_permittivity=5.0, conductivity=0.01,
            thickness=0.3, scattering_coefficient=1.0, xpd_coefficient=kx)
    s.frequency = FREQ
    for w in ("tx_array", "rx_array"):
        setattr(s, w, rt.PlanarArray(num_rows=1, num_cols=1, pattern="iso",
                                     polarization="VH"))
    ti, ts = np.radians(inc_deg), np.radians(sca_deg)
    # 反射面在 z=0 平面、法向 +z(simple_reflector 的约定)
    # ★ mitsuba.Point3f 不接受 numpy float64,必须转成 Python float
    s.add(rt.Transmitter("tx", [float(R * np.sin(ti)), 0.0,
                                float(R * np.cos(ti))]))
    s.add(rt.Receiver("rx", [float(-R * np.sin(ts)), 0.0,
                             float(R * np.cos(ts))]))
    p = rt.PathSolver()(s, max_depth=1, samples_per_src=samples, los=False,
                        specular_reflection=False, diffraction=False,
                        edge_diffraction=False, refraction=False,
                        diffuse_reflection=True, synthetic_array=True,
                        seed=42)
    a, tau = p.cir(out_type="numpy", normalize_delays=False)
    t = np.atleast_1d(np.squeeze(tau))
    v = t > 0
    if not v.any():
        return None
    A = a[0, :, 0, :, :, 0][:, :, v]          # [2, 2, n_path]
    P = np.sum(np.abs(A) ** 2, axis=(0, 1))
    H = (A * P).sum(-1) / P.sum()             # 功率加权的代表性 2x2
    co = np.abs(A[0, 0]) ** 2 + np.abs(A[1, 1]) ** 2
    cr = np.abs(A[0, 1]) ** 2 + np.abs(A[1, 0]) ** 2
    xpr = 10 * np.log10(co.sum() / max(cr.sum(), 1e-30))
    # 是否为旋转:H^H H 正比于 I ?用非对角/对角的能量比衡量
    G = H.conj().T @ H
    off = abs(G[0, 1]) + abs(G[1, 0])
    dia = abs(G[0, 0]) + abs(G[1, 1])
    # 偏振度检验:送入纯线极化 [1,0],看输出的线偏振度 r
    e = H @ np.array([1.0, 0.0])
    p1, p2 = abs(e[0]) ** 2, abs(e[1]) ** 2
    tt = p1 + p2
    r = np.hypot((p1 - p2) / (2 * tt), np.real(e[0] * np.conj(e[1])) / tt) \
        if tt > 0 else np.nan
    return dict(n=int(v.sum()), xpr=float(xpr), off=float(off / max(dia, 1e-30)),
                r=float(r))


print("单面墙,只开漫散射(max_depth=1, specular/diffraction 全关)")
print("理论:旋转角 alpha = arcsin(sqrt(Kx)),交叉极化比 = Kx/(1-Kx)")
print("\n%-8s %-8s %-8s %8s %10s %10s %10s %10s"
      % ("Kx", "入射°", "散射°", "路径数", "XPR dB", "理论 XPR",
         "非对角比", "输出 r"))
THEO = lambda k: (10 * np.log10((1 - k) / k) if 0 < k < 1 else np.inf)
for kx in (0.1, 0.3):
    for inc, sca in ((30, 30), (30, 60), (60, 30), (60, 60), (75, 20)):
        o = run(kx, inc, sca)
        if o is None:
            print("%-8.1f %-8d %-8d  无漫散射路径" % (kx, inc, sca))
            continue
        print("%-8.1f %-8d %-8d %8d %10.2f %10.2f %10.4f %10.4f"
              % (kx, inc, sca, o["n"], o["xpr"], THEO(kx), o["off"], o["r"]))
print("""
判读:
  * XPR 若在所有几何下都等于 10log10((1-Kx)/Kx) 且**与角度无关**
    -> 去极化是常数标量,不含几何信息
  * "非对角比" 接近 0 -> H^H H 正比于 I -> H 是旋转 -> **保偏振度**
  * "输出 r" 接近 0.5 -> 纯线极化输入仍输出纯线极化 -> 单次事件不去极化
""")
