# -*- coding: utf-8 -*-
"""轴 B 的快照间隔 Δθ 预试

问题:轴 B 扫仰角,快照间隔取多大?太疏会漏掉 LSP 演化,太密纯粹浪费。
判据:以 θ0 为参考,测 PDP 相关系数随 Δθ 的下降,找降到 1/e 的位置,
      取其 1/4 作为采样步长(每个相关长度内至少 4 点)。

同时报告 DS / ASA / CL 随 Δθ 的变化,作为交叉检验。

在低仰角和中仰角各做一次 —— dθ/dt 与散射体集合的变化速度随仰角不同。
"""
import os
os.environ["OPTIX_CACHE_MAXSIZE"] = "0"
os.environ["PYTHONIOENCODING"] = "utf-8"

import sys
import numpy as np
from sionna.rt import load_scene, PlanarArray, Transmitter, Receiver, PathSolver

sys.stdout.reconfigure(encoding="utf-8")

SCENE = r"E:\SionnaProjects\xml\Paris1\Paris1_sionna.xml"
UE_POS = [-380.0, -600.0, 1.5]
AZIM_DEG, PROXY_KM, FREQ = 13.4, 20.0, 2e9

BASES = [20.0, 45.0]
DTHETA = [0.0, 0.02, 0.05, 0.1, 0.15, 0.2, 0.25, 0.35,
          0.5, 0.75, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, 8.0]
DR_DB = 40.0            # PDP 动态范围:峰值以下 40 dB 截断
                        # 不截断的话空 bin 取 log 变成 -300 dB,
                        # SBR 的轻微非确定性让个别 bin 有/无,这些离群值
                        # 会主导相关系数(实测自己和自己比只给 0.858)
SOLVER = dict(max_depth=4, samples_per_src=2_000_000, los=True,
              specular_reflection=True, diffraction=True, refraction=True,
              diffuse_reflection=True, synthetic_array=True, seed=42)

BIN_NS = 5.0            # PDP bin
MAX_EX_NS = 1500.0      # 超量时延上限
C = 299792458.0
FSPL = 20 * np.log10(4 * np.pi * PROXY_KM * 1e3 * FREQ / C)
EDGES = np.arange(0.0, MAX_EX_NS + BIN_NS, BIN_NS)

scene = load_scene(SCENE)
scene.frequency = FREQ
scene.tx_array = PlanarArray(num_rows=1, num_cols=1, pattern="iso",
                             polarization="VH")
scene.rx_array = PlanarArray(num_rows=1, num_cols=1, pattern="iso",
                             polarization="VH")
scene.add(Transmitter("tx", UE_POS, power_dbm=20))
scene.add(Receiver("rx", [0.0, 0.0, 1e4]))
solver = PathSolver()


def cspread(ang, w):
    r = np.abs(np.sum(w * np.exp(1j * np.radians(ang))))
    return float(np.degrees(np.sqrt(-2.0 * np.log(max(r, 1e-12)))))


def snapshot(el_deg):
    el, az = np.radians(el_deg), np.radians(AZIM_DEG)
    d = PROXY_KM * 1e3
    scene.remove("rx")
    scene.add(Receiver("rx", [float(UE_POS[0] + d * np.cos(el) * np.cos(az)),
                              float(UE_POS[1] + d * np.cos(el) * np.sin(az)),
                              float(UE_POS[2] + d * np.sin(el))]))
    paths = solver(scene, **SOLVER)
    a, tau = paths.cir(out_type="numpy", normalize_delays=False)
    t = np.atleast_1d(np.squeeze(tau))
    v = t > 0
    pa = a.ndim - 2
    P = np.sum(np.abs(a) ** 2,
               axis=tuple(i for i in range(a.ndim) if i != pa))[v]
    w = P / P.sum()
    ex = t[v] * 1e9 - (t[v] * 1e9).min()
    pdp, _ = np.histogram(ex, bins=EDGES, weights=P)
    ds = float(np.sqrt(np.sum(w * (ex - np.sum(w * ex)) ** 2)))
    phi = np.degrees(np.atleast_1d(np.squeeze(paths.phi_t)))[v]
    it = np.asarray(paths.interactions)
    it = it.reshape(it.shape[0], -1)[:, v]
    n_los = int(((it == 0).all(axis=0)).sum())
    return dict(pdp=pdp, n=int(v.sum()), los=n_los,
                cl=-10 * np.log10(P.sum()) - FSPL, ds=ds,
                asa=cspread(phi, w))


def corr(p, q):
    """两条 PDP 的相关系数。

    在对数域算(LSP 本身在对数域建模),但**必须先按动态范围截断** ——
    空 bin 取 log 是 -300 dB,SBR 的轻微非确定性让个别 bin 在两次求解间
    有/无,这些离群值会完全主导相关系数。
    """
    floor = max(p.max(), q.max()) * 10 ** (-DR_DB / 10)
    x = 10 * np.log10(np.maximum(p, floor))
    y = 10 * np.log10(np.maximum(q, floor))
    m = (p > floor) | (q > floor)
    if m.sum() < 3:
        return float("nan")
    x, y = x[m], y[m]
    x = x - x.mean()
    y = y - y.mean()
    den = np.sqrt((x ** 2).sum() * (y ** 2).sum())
    return float((x * y).sum() / den) if den > 0 else 0.0


for base in BASES:
    ref = snapshot(base)
    print("\n" + "=" * 80)
    print("参考仰角 %.0f°   (max_depth=4, samples=2e6, PDP bin %.0f ns)"
          % (base, BIN_NS))
    print("=" * 80)
    print("  参考快照: %s,直射径 %d 条"
          % ("LOS" if ref["los"] else "NLOS", ref["los"]))
    print("%8s %6s %9s %9s %9s %9s %10s"
          % ("Δθ °", "状态", "路径数", "CL dB", "DS ns", "ASA °", "PDP 相关"))
    rs, states = [], []
    for dt in DTHETA:
        s = snapshot(base + dt)
        c = corr(ref["pdp"], s["pdp"])
        rs.append((dt, c))
        states.append(s["los"] > 0)
        print("%8.2f %6s %9d %9.2f %9.1f %9.2f %10.3f"
              % (dt, "LOS" if s["los"] else "NLOS", s["n"], s["cl"],
                 s["ds"], s["asa"], c))

    # 标出状态切换发生在哪个区间
    base_state = ref["los"] > 0
    flips = [(DTHETA[i - 1], DTHETA[i])
             for i in range(1, len(states)) if states[i] != states[i - 1]]
    if base_state != states[0]:
        flips.insert(0, (0.0, DTHETA[0]))
    if flips:
        print("\n  ⚠ LOS/NLOS 状态切换发生在 Δθ ∈ " +
              ", ".join("[%.2f°, %.2f°]" % f for f in flips))
        print("    状态切换会在每个 LSP 上造成台阶,此时 PDP 相关的下降"
              "测的是**状态过程**而非 LSP 残差的去相关。")

    r = np.array(rs)
    thr = 1.0 / np.e
    below = r[r[:, 1] < thr]
    if len(below):
        i = np.argmax(r[:, 1] < thr)
        d0, c0 = r[i - 1]
        d1, c1 = r[i]
        dcorr = d0 + (c0 - thr) / (c0 - c1) * (d1 - d0)
        print("\n  PDP 相关降到 1/e=%.3f 处: Δθ_corr ≈ %.2f°" % (thr, dcorr))
        print("  -> 建议采样步长 Δθ = %.2f° (= Δθ_corr / 4)" % (dcorr / 4))
        print("     10°→65° 共需 %d 个快照" % int(55 / (dcorr / 4) + 1))
    else:
        print("\n  在 Δθ ≤ %.0f° 内相关系数未降到 1/e(最低 %.3f)"
              % (DTHETA[-1], r[:, 1].min()))
        print("  -> 需扩大 Δθ 扫描范围")
