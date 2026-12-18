# -*- coding: utf-8 -*-
"""代理距离敏感性验证

问题:代理距离 20 km 下,"DS / ASA 不需要修正"这条还成立吗?
背景:该结论的前提是远场平面波。有限距离下散射体会引入曲率伪时延
          delta ≈ r_perp^2 / (2R)
      r_perp=500 m, R=20 km -> 21 ns;而实测 DS 只有 118 ns,量级不可忽略。
      真实斜距 1392 km 时该误差再降 70 倍,基本为零。

做法:同一 UE、同一仰角/方位角,只改代理距离,看 LSP 怎么变。
      代理距离越大越接近真实情况 -> 若 20 km 的值明显偏离大距离的收敛值,
      说明必须提高代理距离。

float32 时延精度核对(24 位尾数,相对 eps≈6e-8):
      20 km  -> 66.7 us  -> 0.004 ns
      200 km -> 667  us  -> 0.040 ns   均远小于半波长 0.25 ns,安全

【项目索引】
  所属    2. 求解器与参数标定(代理卫星距离)
  论文    不出图;"代理卫星放在 20 km 处" 的依据
  输入    xml/Paris1/Paris1_sionna.xml
  输出    只打印
  依赖    sionna.rt
  运行    python sweep_proxy.py
  上下游  代理距离引起的绝对损耗、时延、Doppler 差异由 slant_range.py 事后修正
  状态    已完成,全项目统一用 20 km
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
FREQ = 2e9
PROXY_LIST_KM = [20.0, 50.0, 100.0, 200.0, 400.0]

SOLVER = dict(max_depth=6, samples_per_src=8_000_000, los=True,
              specular_reflection=True, diffraction=True, refraction=True,
              diffuse_reflection=True, seed=42)

C = 299792458.0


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
scene.add(Transmitter("tx", UE_POS, power_dbm=20))
scene.add(Receiver("rx", [0.0, 0.0, 1e4]))          # 占位,下面逐轮改

solver = PathSolver()
el, az = np.radians(ELEV_DEG), np.radians(AZIM_DEG)

print("=" * 94)
print("代理距离敏感性  仰角 %.0f°  方位 %.1f°  UE %s" % (ELEV_DEG, AZIM_DEG, UE_POS))
print("=" * 94)
print("%9s %9s %10s %9s %9s %9s %11s %10s"
      % ("代理km", "路径数", "CL dB", "DS ns", "ASA °", "ZSA °",
         "平均超量ns", "最大超量ns"))

rows = []
for pk in PROXY_LIST_KM:
    d_m = pk * 1e3
    sat = [float(UE_POS[0] + d_m * np.cos(el) * np.cos(az)),
           float(UE_POS[1] + d_m * np.cos(el) * np.sin(az)),
           float(UE_POS[2] + d_m * np.sin(el))]
    scene.remove("rx")
    scene.add(Receiver("rx", sat))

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
    mean_ex = float(np.sum(w * ex))
    ds = float(np.sqrt(np.sum(w * (ex - mean_ex) ** 2)))

    phi_t = np.degrees(np.atleast_1d(np.squeeze(paths.phi_t)))[v]
    th_t = np.degrees(np.atleast_1d(np.squeeze(paths.theta_t)))[v]

    # CL 用各自代理距离的 FSPL 归一化,才是可比的
    fspl = 20 * np.log10(4 * np.pi * d_m * FREQ / C)
    cl = -10 * np.log10(P.sum()) - fspl

    rows.append((pk, int(v.sum()), cl, ds, cspread(phi_t, w),
                 cspread(th_t, w), mean_ex, ex.max()))
    print("%9.0f %9d %10.2f %9.2f %9.2f %9.2f %11.1f %10.1f" % rows[-1])

r = np.array(rows)
ref = r[-1]          # 最大代理距离 = 最接近真实平面波的参考
print("\n以 %.0f km 为参考(最接近真实 1392 km 的平面波条件):" % ref[0])
print("%9s %10s %10s %10s %10s"
      % ("代理km", "ΔCL dB", "ΔDS ns", "ΔDS %", "ΔASA °"))
for row in rows:
    print("%9.0f %10.2f %10.2f %10.1f %10.2f"
          % (row[0], row[2] - ref[2], row[3] - ref[3],
             100 * (row[3] - ref[3]) / ref[3], row[4] - ref[4]))

print("\n曲率伪时延的解析估计  delta = r_perp^2/(2R):")
print("%12s" % "r_perp(m)", end="")
for pk in PROXY_LIST_KM:
    print("%12s" % ("%.0fkm" % pk), end="")
print()
for rp in (100, 200, 500, 1000):
    print("%12d" % rp, end="")
    for pk in PROXY_LIST_KM:
        print("%12.2f" % (rp ** 2 / (2 * pk * 1e3) / C * 1e9), end="")
    print("  ns")
