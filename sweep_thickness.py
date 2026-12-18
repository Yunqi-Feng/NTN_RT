# -*- coding: utf-8 -*-
"""墙厚敏感性扫描

问题:要不要去找逐栋的墙厚数据库?
回答方式:直接量 —— 把 facade/roof 厚度在合理区间内扫一遍,看 LSP 变多少。
若 DS/ASA/CL 的变化小于场景本身的空间起伏,那找数据库就是白费力气。

运行时覆盖材质厚度,不改 XML。

【项目索引】
  所属    2. 求解器与参数标定(墙厚)
  论文    不出图;立面 0.5 m、屋顶 0.2 m 的依据见 clean_scene_city.py 的 MAT_THICKNESS
  输入    xml/Paris1/Paris1_sionna.xml
  输出    只打印
  依赖    sionna.rt
  运行    python sweep_thickness.py
  状态    已完成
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
PROXY_KM = 20.0
UE_POS = [-380.0, -600.0, 1.5]
FREQ = 2e9

# 扫描区间:0.1 = Sionna 默认(错的);0.35~0.4 = 奥斯曼上层;
# 0.5~0.6 = 奥斯曼底层承重墙;0.8 = 上界
THICKNESS = [0.1, 0.2, 0.35, 0.5, 0.65, 0.8]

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
d = PROXY_KM * 1e3
SAT = [float(UE_POS[0] + d * np.cos(el) * np.cos(az)),
       float(UE_POS[1] + d * np.cos(el) * np.sin(az)),
       float(UE_POS[2] + d * np.sin(el))]
scene.add(Transmitter("tx", UE_POS, power_dbm=20))
scene.add(Receiver("rx", SAT))

solver = PathSolver()

print("=" * 88)
print("墙厚敏感性  仰角 %.0f°  方位 %.1f°  UE %s" % (ELEV_DEG, AZIM_DEG, UE_POS))
print("=" * 88)
print("%8s %9s %11s %10s %9s %9s %10s"
      % ("厚度m", "路径数", "总损耗dB", "CL dB", "DS ns", "ASA °", "穿墙功率%"))

rows = []
for th in THICKNESS:
    for o in scene.objects.values():
        m = o.radio_material
        if m.name in ("facade", "roof"):
            m.thickness = th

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
    asa = cspread(np.degrees(np.atleast_1d(np.squeeze(paths.phi_t)))[v], w)

    it = np.asarray(paths.interactions)
    it = it.reshape(it.shape[0], -1)[:, v]
    refr = (it == 4).any(axis=0)
    loss = -10 * np.log10(P.sum())

    rows.append((th, int(v.sum()), loss, loss - FSPL, ds, asa,
                 100 * P[refr].sum() / P.sum() if refr.sum() else 0.0))
    print("%8.2f %9d %11.1f %10.1f %9.1f %9.1f %10.2f" % rows[-1])

print("\n自由空间参考(%.0f km): %.1f dB;CL 未扣双极化 2x2 的约 +3 dB" % (PROXY_KM, FSPL))

r = np.array(rows)
sel = (r[:, 0] >= 0.35) & (r[:, 0] <= 0.65)      # 奥斯曼合理区间
print("\n在合理区间 0.35~0.65 m 内的变动幅度:")
print("  总损耗 %.2f dB   DS %.1f ns (%.1f%%)   ASA %.1f°"
      % (np.ptp(r[sel, 2]), np.ptp(r[sel, 4]),
         100 * np.ptp(r[sel, 4]) / r[sel, 4].mean(), np.ptp(r[sel, 5])))
print("  对比:0.1 m(默认)相对 0.5 m 的偏差 "
      "总损耗 %.1f dB  DS %.1f ns"
      % (r[0, 2] - r[r[:, 0] == 0.5, 2][0],
         r[0, 4] - r[r[:, 0] == 0.5, 4][0]))
