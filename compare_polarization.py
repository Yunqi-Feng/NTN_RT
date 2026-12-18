# -*- coding: utf-8 -*-
"""
NTN(近垂直下行)场景下的极化方式对比:圆极化 vs 线极化

两组实验:
  A. 各极化组合的增益对比(共极化 / 交叉极化 / 圆转线)
  B. 接收机绕轴旋转扫描 —— 圆极化相对线极化的核心优势:
     线极化在收发极化未对准时会严重失配(极端时完全收不到),
     圆极化则与接收机的旋转姿态无关。卫星/GNSS 因此普遍用 RHCP。
"""
import os, sys
os.environ["OPTIX_CACHE_MAXSIZE"] = "0"
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

from sionna.rt import (load_scene, PlanarArray, Transmitter, Receiver, PathSolver)
import circular_polarization   # 注册圆极化方向图

SCENE = r"E:\SionnaProjects\xml\London_sionna.xml"
OUT   = r"E:\SionnaProjects\results\London_NTN"
os.makedirs(OUT, exist_ok=True)

FREQ = 2e9
TX_POS, RX_POS = [0.0, 0.0, 60.0], [0.0, 0.0, 1.5]   # 近垂直下行链路


def make_array(base, pol, side):
    """圆极化走 *_cp 方向图;接收端必须 side='rx'(坐标系镜像补偿)"""
    if pol.upper() in ("RHCP", "LHCP"):
        return PlanarArray(num_rows=1, num_cols=1, pattern=f"{base}_cp",
                           polarization=pol.upper(), side=side)
    return PlanarArray(num_rows=1, num_cols=1, pattern=base,
                       polarization=pol.upper())


def run(tx_pol, rx_pol, rx_yaw_deg=0.0, max_depth=3, samples=500_000):
    """返回 (LOS径增益dB, 全部路径总增益dB, 有效路径数)"""
    s = load_scene(SCENE)
    s.frequency = FREQ
    s.tx_array = make_array("iso", tx_pol, "tx")
    s.rx_array = make_array("iso", rx_pol, "rx")
    s.add(Transmitter("tx", TX_POS, power_dbm=20))
    # orientation = [yaw, pitch, roll](弧度):绕 z 轴旋转接收机
    # 注意:Point3f 不接受 numpy float64,必须转成 Python float
    s.add(Receiver("rx", RX_POS,
                   orientation=[float(np.radians(rx_yaw_deg)), 0.0, 0.0]))
    p = PathSolver()(s, max_depth=max_depth, samples_per_src=samples,
                     los=True, specular_reflection=True,
                     diffraction=False, refraction=False, seed=42)
    a, tau = p.cir(out_type="numpy", normalize_delays=False)
    pa = a.ndim - 2
    ax = tuple(i for i in range(a.ndim) if i != pa)
    pw = np.sum(np.abs(a) ** 2, axis=ax)
    t = np.atleast_1d(np.squeeze(tau))
    it = np.array(p.interactions)
    it = it.reshape(it.shape[0], -1)
    v = t > 0
    los = (it == 0).all(axis=0) & v
    g_los = 10 * np.log10(pw[los].sum() + 1e-30) if los.any() else float("nan")
    g_tot = 10 * np.log10(pw[v].sum() + 1e-30) if v.any() else float("nan")
    return g_los, g_tot, int(v.sum())


# ============================================================
# A. 各极化组合对比
# ============================================================
print("=" * 72)
print(f"NTN 近垂直下行链路  Tx{TX_POS} -> Rx{RX_POS}  @ {FREQ/1e9:.2f} GHz")
print("=" * 72)
print(f"{'发射 -> 接收':24s}{'LOS增益(dB)':>13}{'总增益(dB)':>12}{'路径数':>8}")
print("-" * 72)
combos = [("V", "V"), ("V", "H"),
          ("RHCP", "RHCP"), ("LHCP", "LHCP"),
          ("RHCP", "LHCP"), ("RHCP", "V")]
base = None
for tp, rp in combos:
    gl, gt, n = run(tp, rp)
    if base is None:
        base = gl
    print(f"{tp + ' -> ' + rp:24s}{gl:>13.2f}{gt:>12.2f}{n:>8d}")
print("=" * 72)

# ============================================================
# B. 接收机旋转扫描:极化失配敏感性
# ============================================================
print()
print("接收机绕 z 轴旋转扫描(检验极化失配敏感性)…")
yaws = np.arange(0, 181, 15)
curves = {}
for tp, rp, tag in [("V", "V", "Linear V->V"),
                    ("RHCP", "RHCP", "Circular RHCP->RHCP")]:
    g = []
    for y in yaws:
        gl, _, _ = run(tp, rp, rx_yaw_deg=float(y))
        g.append(gl)
        print(f"  {tag}  yaw={y:3.0f}°  LOS增益={gl:8.2f} dB")
    curves[tag] = np.array(g)

# ---- 绘图 ----
fig, ax = plt.subplots(figsize=(10, 6))
for tag, g in curves.items():
    ref = np.nanmax(g)
    ax.plot(yaws, g - ref, "o-", lw=2, label=f"{tag} (rel. to own max)")
# 理论对照:线极化失配损耗 = 20log10|cos(yaw)|
with np.errstate(divide="ignore"):
    theory = 20 * np.log10(np.abs(np.cos(np.radians(yaws))))
ax.plot(yaws, theory, "k--", lw=1.2, alpha=0.7,
        label=r"Theory, linear mismatch $20\log_{10}|\cos\,\mathrm{yaw}|$")
ax.set_xlabel("Receiver yaw rotation about z-axis (deg)")
ax.set_ylabel("Change in LOS path gain (dB)")
ax.set_title(f"Polarization mismatch sensitivity — near-vertical NTN link "
             f"@ {FREQ/1e9:.1f} GHz\n"
             "Linear polarization varies strongly with attitude; "
             "circular is invariant")
ax.grid(alpha=0.3)
ax.legend()
ax.set_ylim(bottom=max(-60, np.nanmin([np.nanmin(v - np.nanmax(v))
                                       for v in curves.values()]) - 5))
plt.tight_layout()
out_png = os.path.join(OUT, "polarization_compare.png")
plt.savefig(out_png, dpi=130)
print()
print("已保存:", out_png)

# 导出数据
np.savez(os.path.join(OUT, "polarization_compare.npz"),
         yaws=yaws, **{k.replace("→", "_to_"): v for k, v in curves.items()})
print("已保存:", os.path.join(OUT, "polarization_compare.npz"))
