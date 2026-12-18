# -*- coding: utf-8 -*-
"""散射系数 S 敏感性扫描

为什么现在要做:修正墙厚(0.1 -> 0.5 m)后,穿墙径从 72.6% 掉到 0.1%,
深度 NLOS 下的功率几乎全部来自漫散射(99.9%)。于是 S 从一个边缘参数
变成了**决定全部结论的参数**,而 S=0.3 目前只是个拍脑袋的取值。

Sionna 的约定:S 是**幅度**比例,散射走的功率占比是 S^2,
镜面分量相应乘 sqrt(1-S^2)。所以
    S=0.1 -> 散射功率 1%      S=0.3 -> 9%      S=0.5 -> 25%
S=0 作为参照(纯镜面+绕射),用来量"漫散射到底贡献了多少"。

注意:这里对**所有材质**统一施加同一个 S。真实情况下立面、沥青、
地面的粗糙度不同,定稿时应分别给值;本扫描只回答"结论对 S 有多敏感"。

【项目索引】
  所属    2. 求解器与参数标定(散射系数 S)
  论文    不出图;S = 0.3 的敏感性说明
  输入    xml/Paris1/Paris1_sionna.xml
  输出    只打印
  依赖    sionna.rt
  运行    python sweep_scattering.py
  状态    已完成;全项目仍用统一的 S = 0.3,按材质分别取值尚未做
"""
import os
os.environ["OPTIX_CACHE_MAXSIZE"] = "0"
os.environ["PYTHONIOENCODING"] = "utf-8"

import sys
import numpy as np
from sionna.rt import load_scene, PlanarArray, Transmitter, Receiver, PathSolver

sys.stdout.reconfigure(encoding="utf-8")

SCENE = r"E:\SionnaProjects\xml\Paris1\Paris1_sionna.xml"
ELEV_DEG, AZIM_DEG = 20.0, 13.4
UE_POS = [-380.0, -600.0, 1.5]
PROXY_KM = 20.0
FREQ = 2e9

S_LIST = [0.0, 0.1, 0.2, 0.3, 0.4, 0.5]

SOLVER = dict(max_depth=6, samples_per_src=8_000_000, los=True,
              specular_reflection=True, diffraction=True, refraction=True,
              diffuse_reflection=True, seed=42)

C = 299792458.0
FSPL = 20 * np.log10(4 * np.pi * PROXY_KM * 1e3 * FREQ / C)


def cspread(ang_deg, w):
    """圆角度扩展 sqrt(-2 ln|Σ w e^{jφ}|) [度];w 为功率权重,不受 ±180° 跨越影响"""
    r = np.abs(np.sum(w * np.exp(1j * np.radians(ang_deg))))
    return float(np.degrees(np.sqrt(-2.0 * np.log(max(r, 1e-12)))))


scene = load_scene(SCENE)
scene.frequency = FREQ
scene.tx_array = PlanarArray(num_rows=1, num_cols=1, pattern="iso",
                             polarization="VH")
scene.rx_array = PlanarArray(num_rows=1, num_cols=1, pattern="iso",
                             polarization="VH")

el, az = np.radians(ELEV_DEG), np.radians(AZIM_DEG)
d_m = PROXY_KM * 1e3
SAT = [float(UE_POS[0] + d_m * np.cos(el) * np.cos(az)),
       float(UE_POS[1] + d_m * np.cos(el) * np.sin(az)),
       float(UE_POS[2] + d_m * np.sin(el))]
scene.add(Transmitter("tx", UE_POS, power_dbm=20))
scene.add(Receiver("rx", SAT))

solver = PathSolver()

print("=" * 100)
print("散射系数敏感性  仰角 %.0f°  方位 %.1f°  UE %s  墙厚 0.5 m"
      % (ELEV_DEG, AZIM_DEG, UE_POS))
print("=" * 100)
print("%5s %7s %9s %8s %8s %8s %8s %8s %9s %8s"
      % ("S", "S^2%", "路径数", "CL dB", "DS ns", "ASA °", "ZSA °",
         "K dB", "XPR dB", "散射功率%"))

rows = []
for S in S_LIST:
    for o in scene.objects.values():
        o.radio_material.scattering_coefficient = S

    paths = solver(scene, **SOLVER)
    a, tau = paths.cir(out_type="numpy", normalize_delays=False)
    t = np.atleast_1d(np.squeeze(tau))
    v = t > 0
    pa = a.ndim - 2
    P = np.sum(np.abs(a) ** 2,
               axis=tuple(i for i in range(a.ndim) if i != pa))[v]
    w = P / P.sum()

    tn = t[v] * 1e9
    ex = tn - tn.min()
    ds = float(np.sqrt(np.sum(w * (ex - np.sum(w * ex)) ** 2)))

    phi_t = np.degrees(np.atleast_1d(np.squeeze(paths.phi_t)))[v]
    th_t = np.degrees(np.atleast_1d(np.squeeze(paths.theta_t)))[v]

    it = np.asarray(paths.interactions)
    it = it.reshape(it.shape[0], -1)[:, v]
    diff = (it == 2).any(axis=0)

    A = a[0, :, 0, :, :, 0]
    co = np.abs(A[0, 0]) ** 2 + np.abs(A[1, 1]) ** 2
    cr = np.abs(A[0, 1]) ** 2 + np.abs(A[1, 0]) ** 2

    cl = -10 * np.log10(P.sum()) - FSPL
    kf = 10 * np.log10(P.max() / (P.sum() - P.max()))
    xpr = 10 * np.log10(co.sum() / max(cr.sum(), 1e-30))
    dshare = 100 * P[diff].sum() / P.sum() if diff.sum() else 0.0

    rows.append((S, 100 * S ** 2, int(v.sum()), cl, ds, cspread(phi_t, w),
                 cspread(th_t, w), kf, xpr, dshare))
    print("%5.1f %7.0f %9d %8.2f %8.1f %8.1f %8.1f %8.2f %9.2f %8.1f" % rows[-1])

r = np.array(rows)
base = r[r[:, 0] == 0.3][0]
print("\n相对 S=0.3 的偏差:")
print("%5s %9s %9s %9s %9s" % ("S", "ΔCL dB", "ΔDS ns", "ΔDS %", "ΔASA °"))
for row in rows:
    print("%5.1f %9.2f %9.1f %9.1f %9.1f"
          % (row[0], row[3] - base[3], row[4] - base[4],
             100 * (row[4] - base[4]) / base[4], row[5] - base[5]))

sel = (r[:, 0] >= 0.2) & (r[:, 0] <= 0.5)      # 文献里城区混凝土的常见区间
print("\n文献常见区间 S=0.2~0.5 内的变动幅度:")
print("  CL %.2f dB   DS %.1f ns (%.1f%%)   ASA %.1f°   K %.2f dB"
      % (np.ptp(r[sel, 3]), np.ptp(r[sel, 4]),
         100 * np.ptp(r[sel, 4]) / r[sel, 4].mean(),
         np.ptp(r[sel, 5]), np.ptp(r[sel, 7])))
print("  S=0 (纯镜面/绕射) 相对 S=0.3: CL %+.2f dB, DS %+.1f ns"
      % (r[0, 3] - base[3], r[0, 4] - base[4]))
