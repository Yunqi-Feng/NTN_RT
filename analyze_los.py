# -*- coding: utf-8 -*-
"""
传播路径成分分析:判定 LOS/NLOS,并按交互类型拆解多径

关键点:穿墙折射径的时延与几何直线几乎相同,只靠"时延 == 距离/光速"会把它误判成
LOS。必须用 paths.interactions 逐跳交互类型来判定(全为 0 才是真正的直射径)。
"""
import os
import numpy as np

RESULT_DIR = r"E:\SionnaProjects\results\London"
d = np.load(os.path.join(RESULT_DIR, "cir.npz"))

a, tau, valid = d["a"], d["tau"], d["valid"]
freq = float(d["frequency"])
tx_pos = np.asarray(d["tx_pos"]).reshape(-1)
rx_pos = np.asarray(d["rx_pos"]).reshape(-1)
c = 299792458.0

if "interactions" not in d:
    raise SystemExit("cir.npz 里没有 interactions,请先重新运行 rt_simulation.py")
inter = d["interactions"][:, valid]          # [max_depth, num_valid_paths]

path_axis = a.ndim - 2
sum_axes = tuple(i for i in range(a.ndim) if i != path_axis)
power = np.sum(np.abs(a) ** 2, axis=sum_axes)[valid]
tau_ns = np.atleast_1d(np.squeeze(tau))[valid] * 1e9
gain_db = 10 * np.log10(power + 1e-30)
phi_t, phi_r = d["phi_t"][valid], d["phi_r"][valid]
elev_t = 90.0 - d["theta_t"][valid]
elev_r = 90.0 - d["theta_r"][valid]

NAME = {0: "无", 1: "镜面反射", 2: "漫反射", 4: "折射穿墙", 8: "绕射"}

def seq_of(i):
    s = [NAME.get(int(x), str(x)) for x in inter[:, i] if int(x) != 0]
    return " → ".join(s) if s else "无(纯直射 LOS)"

# ---------- 几何参考 ----------
vec = rx_pos - tx_pos
dist = np.linalg.norm(vec)
lam = c / freq
fspl_db = 20 * np.log10(4 * np.pi * dist / lam)

print("=" * 62)
print(f"Tx {tx_pos} → Rx {rx_pos}")
print(f"直线距离 {dist:.2f} m,几何直线时延 {dist/c*1e9:.2f} ns")
print(f"自由空间路径增益(理论上限){-fspl_db:.2f} dB")
print("=" * 62)

# ---------- LOS / NLOS 判定 ----------
pure_los = (inter == 0).all(axis=0)
n_los = int(pure_los.sum())
print(f"【传播条件】{'LOS' if n_los else 'NLOS —— 直射径被建筑遮挡'}"
      f"   (纯直射径 {n_los} 条 / 共 {len(power)} 条)")
if n_los:
    i = int(np.argmax(np.where(pure_los, power, -1)))
    print(f"  LOS 增益 {gain_db[i]:.2f} dB,时延 {tau_ns[i]:.2f} ns")
    print(f"  与自由空间之差 {gain_db[i]+fspl_db:+.2f} dB(含天线/阵列增益)")
else:
    # 找与几何直线同时延的路径(通常是穿墙径),说明为何"看起来像 LOS"
    near = np.where(np.abs(tau_ns - dist/c*1e9) < 1.0)[0]
    if len(near):
        i = near[int(np.argmax(power[near]))]
        print(f"  注意:存在与直线等时延({tau_ns[i]:.2f} ns)的路径,但它是:")
        print(f"        {seq_of(i)}")
        print(f"        增益 {gain_db[i]:.2f} dB,比自由空间低 {-(gain_db[i]+fspl_db):.2f} dB"
              f" → 这就是穿墙损耗")
print("=" * 62)

# ---------- 主导路径 ----------
i = int(np.argmax(power))
print("【主导路径】(接收功率最强)")
print(f"  时延 {tau_ns[i]:.2f} ns(比直线多走 {(tau_ns[i]-dist/c*1e9)*1e-9*c:.1f} m)")
print(f"  增益 {gain_db[i]:.2f} dB")
print(f"  传播机制 {seq_of(i)}")
print(f"  AoD 方位 {phi_t[i]:.2f}° 仰角 {elev_t[i]:.2f}°"
      f" | AoA 方位 {phi_r[i]:.2f}° 仰角 {elev_r[i]:.2f}°")
print("=" * 62)

# ---------- 按传播机制统计 ----------
print("【按传播机制统计】")
kinds = {"纯直射 LOS": pure_los,
         "仅镜面反射": ((inter == 1) | (inter == 0)).all(axis=0) & ~pure_los,
         "含折射穿墙": (inter == 4).any(axis=0),
         "含绕射":     (inter == 8).any(axis=0),
         "含漫反射":   (inter == 2).any(axis=0)}
for k, m in kinds.items():
    if m.sum():
        print(f"  {k:<12} {int(m.sum()):>4} 条   功率占比 "
              f"{100*power[m].sum()/power.sum():>5.1f}%   最强 {gain_db[m].max():.1f} dB")
    else:
        print(f"  {k:<12} {0:>4} 条")
print("=" * 62)

# ---------- 前 10 强 ----------
print("【功率最强的 10 条路径】")
print(f"{'排名':<4}{'时延(ns)':>9}{'增益(dB)':>10}   传播机制")
for r, i in enumerate(np.argsort(power)[::-1][:10], 1):
    print(f"{r:<4}{tau_ns[i]:>9.1f}{gain_db[i]:>10.1f}   {seq_of(i)}")
print("=" * 62)
