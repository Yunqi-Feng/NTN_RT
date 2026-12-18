# -*- coding: utf-8 -*-
"""
功率时延谱 (PDP, Power Delay Profile) 绘图
直接读取 rt_simulation.py 导出的 cir.npz,不需要重跑射线追踪。

PDP 描述"信号功率如何随时延分布",是刻画多径信道最基本的图。
由它可算出 RMS 时延扩展 —— 决定信道相干带宽和 OFDM 循环前缀该设多长。
"""
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")                    # 无窗口后端,直接存图
import matplotlib.pyplot as plt

# 让图里能正常显示中文和负号
plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

RESULT_DIR = r"E:\SionnaProjects\results\Paris1_NTN"
d = np.load(os.path.join(RESULT_DIR, "cir.npz"))

a, tau, valid = d["a"], d["tau"], d["valid"]
freq_hz = float(d["frequency"])

# 每条路径的功率:|a|^2 在除路径轴外的所有轴(天线/时间)上求和
path_axis = a.ndim - 2
sum_axes = tuple(i for i in range(a.ndim) if i != path_axis)
power = np.sum(np.abs(a) ** 2, axis=sum_axes)[valid]
tau_ns = np.atleast_1d(np.squeeze(tau))[valid] * 1e9

order = np.argsort(tau_ns)               # 按时延排序
tau_ns, power = tau_ns[order], power[order]
gain_db = 10 * np.log10(power + 1e-30)

# ---------------- 信道特征量 ----------------
p_norm = power / power.sum()
mean_delay = np.sum(p_norm * tau_ns)                              # 平均时延
rms_ds = np.sqrt(np.sum(p_norm * (tau_ns - mean_delay) ** 2))     # RMS 时延扩展
coherence_bw = 1.0 / (5 * rms_ds * 1e-9) / 1e6                    # 相干带宽(经验式,MHz)

print("=" * 50)
print(f"载波频率      : {freq_hz/1e9:.2f} GHz")
print(f"有效路径数    : {len(tau_ns)}")
print(f"平均时延      : {mean_delay:.1f} ns")
print(f"RMS 时延扩展  : {rms_ds:.1f} ns")
print(f"相干带宽(约) : {coherence_bw:.2f} MHz")
print(f"总接收功率    : {10*np.log10(power.sum()):.1f} dB")
print("=" * 50)

# ---------------- 绘图 ----------------
fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 8))

# 统一的显示基线(比最弱路径再低 10 dB,取整)
floor_db = np.floor((gain_db.min() - 10) / 10) * 10

# (上) 每条多径分量:火柴杆图
ax1.stem(tau_ns, gain_db, bottom=floor_db, basefmt=" ",
         linefmt="C0-", markerfmt="C0o")
ax1.set_ylim(floor_db, gain_db.max() + 10)
ax1.axvline(mean_delay, color="r", ls="--", lw=1,
            label=f"Mean delay {mean_delay:.0f} ns")
ax1.axvspan(mean_delay - rms_ds, mean_delay + rms_ds, color="r", alpha=0.1,
            label=f"$\\pm$RMS delay spread {rms_ds:.0f} ns")
ax1.set_xlabel("Delay (ns)")
ax1.set_ylabel("Path gain (dB)")
ax1.set_title(f"Power Delay Profile — {freq_hz/1e9:.2f} GHz, "
              f"{len(tau_ns)} paths")
ax1.grid(alpha=0.3)
ax1.legend()

# (下) 分 bin 聚合的 PDP(更接近实测仪器看到的形状)
bin_ns = 20.0
bins = np.arange(tau_ns.min(), tau_ns.max() + bin_ns, bin_ns)
binned, _ = np.histogram(tau_ns, bins=bins, weights=power)
centers = (bins[:-1] + bins[1:]) / 2
mask = binned > 0
binned_db = 10 * np.log10(binned[mask] + 1e-30)
# 柱子从基线画到实际功率值(高度 = 值 - 基线)
ax2.bar(centers[mask], binned_db - floor_db, bottom=floor_db,
        width=bin_ns * 0.9, color="C1")
ax2.set_ylim(floor_db, binned_db.max() + 5)
ax2.set_xlabel("Delay (ns)")
ax2.set_ylabel("Power (dB)")
ax2.set_title(f"Binned PDP (bin = {bin_ns:.0f} ns)")
ax2.grid(alpha=0.3)

plt.tight_layout()
out = os.path.join(RESULT_DIR, "pdp.png")
plt.savefig(out, dpi=130)
print("已保存:", out)

# ---------------- 附赠:角度功率谱 ----------------
if "phi_r" in d:
    phi_r = d["phi_r"][valid][order]
    elev_r = 90.0 - d["theta_r"][valid][order]
    fig2, ax = plt.subplots(figsize=(9, 5))
    sc = ax.scatter(phi_r, elev_r, c=gain_db, s=28, cmap="viridis")
    ax.set_xlabel("Azimuth of Arrival (deg)")
    ax.set_ylabel("Elevation of Arrival (deg)")
    ax.set_title("Angular power spectrum (color = path gain in dB)")
    ax.grid(alpha=0.3)
    plt.colorbar(sc, label="Path gain (dB)")
    plt.tight_layout()
    out2 = os.path.join(RESULT_DIR, "angular_spectrum.png")
    plt.savefig(out2, dpi=130)
    print("已保存:", out2)
