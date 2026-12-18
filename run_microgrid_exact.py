# -*- coding: utf-8 -*-
"""包络 K 因子:逐阵元真实追踪的微网格(synthetic_array=False),206°,10–90°

为什么不用平面波合成:check_microgrid_exact.py 显示平面波近似在 NLOS 和遮挡边界附近错得多
(K 偏差中位 2.1–3.6 dB,底噪 0.2–1.0 dB),所以每个网格点都真实追踪。

设置
  - 场景 S2;发端(UE)装自定义 AntennaArray:7 × 7 水平方阵、边长 2 m(间距 0.333 m ≈ 2.2λ),
    两层高度:UE 1.5 m 与 2.0 m,共 98 个位置;每个位置 V、H 两个端口(iso 方向图)。
    实测端口顺序是"极化主序":天线 0..97 = V,98..195 = H(probe_exact_array.py)。
  - 每源 2e5 射线(正式扫描 2e6 的 1/10;98 源 × 2e6 超出 4 GB 显存),路径缓冲 1e5/源,
    max_depth 4,绕射、边缘绕射、漫散射、折射全开,种子 42。
  - 点集:验证点集每区前 1000 点中的前 334 点(三区共 1002 点)。冒烟实测每点约 1.2 s,全部约 3.3 h。
  - 噪声对照:每个仰角前 20 点 / 区(60 点)用种子 43 再算一遍。
输出(每点)
  kenvh_{VV,RR}   1.5 m 层 49 个样本的 Greenstein K [dB](行人水平移动;LOS 与地面反射的
                  水平波矢相同,两者相对相位在这一层上不变,地面反射算"不变"分量)
  kenv3_{VV,RR}   两层 98 个样本(竖直 0.5 m 让两径相位变化,地面反射算起伏分量)
  vkenv*          半分法方差;layer_{VV,RR} 两层平均功率 [dB]
  kpath_*, ktap_*  中心阵元(偏移 0,0,0)的逐径 K:直射 / 其余、0–11.72 ns / 其余,
                  极化 dual(四项和)、VV、RR;同一次求解,所以三种定义可逐点比较
  los             中心阵元是否有直射径

【项目索引】
  所属    5. LSP 与 38.811 对比(K 因子,包络定义)
  输入    xml/Paris1_bdtopo_s2/、results/formal/S2_s42_az206_el*.npz(点集)
  输出    results/microgrid/mgx_el{10..90}_s{42,43}.npz;日志 results/microgrid/run_exact.log
  依赖    fast_solver(场景与 cfg)、microgrid(K 估计、RR 权重)、analyze_formal_sweep、validation
  运行    python run_microgrid_exact.py               # 全部(已有文件跳过)
          python run_microgrid_exact.py --n 5         # 冒烟(写 _smoke 文件)
  状态    2026-12-01 新建
"""
import os
import sys
import time
import argparse
import ctypes
import numpy as np

sys.stdout.reconfigure(encoding="utf-8")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import validation as V                     # noqa
import analyze_formal_sweep as AF          # noqa
import microgrid as MG                     # noqa
from fast_solver import FastSolver         # noqa
import mitsuba as mi                       # noqa
import drjit as dr                         # noqa
from sionna.rt import PlanarArray, AntennaArray   # noqa

OUT = os.path.join(V.ROOT, "results", "microgrid")
ELS = [10, 20, 30, 40, 50, 60, 70, 80, 90]
N_SIDE, A_GRID, DZ = 7, 2.0, (0.0, 0.5)
SAMP, MAXP = 200_000, 40_000     # 每源路径实测 ≤ 1.9 万(冒烟,10–80°);超过 95% 记截断标志
TAP_NS = 1500.0 / 128
N_PER, N_NOISE = 334, 20


class Exact:
    def __init__(self):
        self.S = FastSolver(V.SCENES["S2"], freq_hz=V.FREQ, proxy_km=V.PROXY, samples=SAMP,
                            edge_diffraction=True, seed=42, clean_every=0)
        self.lam = MG.C0 / V.FREQ
        self.off = MG.offsets(N_SIDE, A_GRID, DZ)
        self.npos = len(self.off)
        self.nl = N_SIDE * N_SIDE
        self.c = int(np.flatnonzero(np.all(np.abs(self.off) < 1e-9, axis=1))[0])   # 中心阵元
        base = PlanarArray(num_rows=1, num_cols=1, pattern="iso", polarization="VH")
        pos = mi.Point3f(*[mi.Float(self.off[:, i] / self.lam) for i in range(3)])
        self.S.scene.tx_array = AntennaArray(base.antenna_pattern, pos)
        self.n = 0

    def solve(self, ue, el, seed):
        S = self.S
        S.scene.transmitters["tx"].position = [float(v) for v in ue]
        S.scene.receivers["rx"].position = S._sat(ue, el, AF.AZ_REF)
        p = S.solver(S.scene, **dict(S.cfg, synthetic_array=False, seed=seed, max_num_paths_per_src=MAXP))
        a, tau = p.cir(out_type="numpy", normalize_delays=False)
        a = a[0, :, 0, :, :, 0]                                   # [rx_pol, tx_ant, path]
        tau = np.asarray(tau)[0, 0, 0]                            # [tx_ant, path]
        # ★ 不读 p.interactions:它触发 _build_paths_components,高仰角时把显存撑爆(冒烟实测
        #   70° 起每点 60–80 s,90° OOM)。直射径改用时延识别:中心阵元的直射径时延 = 代理距离 / c。
        del p
        self.n += 1
        dr.flush_malloc_cache()
        if self.n % 25 == 0:
            dr.flush_kernel_cache()
        npos, c = self.npos, self.c
        nv = (np.abs(a) > 0).any(axis=0).sum(-1)                  # 每个天线的有效路径数
        self.trunc = bool(nv.max() >= 0.95 * MAXP)
        F = a.sum(-1).reshape(2, 2, npos)                         # [rx_pol, tx_pol, pos](极化主序)
        A_c = np.stack([a[:, c], a[:, npos + c]], axis=1)          # [rx_pol, tx_pol, path]
        valid = np.sum(np.abs(A_c) ** 2, axis=(0, 1)) > 0
        t_c = tau[c][valid]
        # 时延等于直射距离的还有穿墙折射径(refraction=True),所以再要求功率等于自由空间值:
        # 双极化四项和 = 2 × (λ / 4πR)²,误差 0.5 dB 以内(穿墙至少衰减几 dB)
        Pd = np.sum(np.abs(A_c[:, :, valid]) ** 2, axis=(0, 1))
        g0 = 2 * (self.lam / (4 * np.pi * S.proxy_m)) ** 2
        los = (np.abs(t_c - S.proxy_m / MG.C0) < 1e-11) & (np.abs(10 * np.log10(Pd / g0)) < 0.5)
        return F, A_c[:, :, valid], t_c, los


def kdb(num, den):
    if den <= 0:
        return 80.0
    return float(np.clip(10 * np.log10(max(num, 1e-300) / den), -60, 80))


def check_ports(X, ue):
    """90° 中心阵元的直射径:V 端口发应几乎全进 rx V,H 端口发应几乎全进 rx H(确认极化主序)。
    只看直射径;相干总场里多径的交叉极化会把比值拉低,不能用来判。"""
    F, A_c, tau, los = X.solve(ue, 90.0, 42)
    assert los.sum() == 1, "直射径识别失败:%d 条" % los.sum()
    L = A_c[:, :, np.flatnonzero(los)[0]]
    db = 10 * np.log10(np.abs(L) ** 2 + 1e-300)
    ok = db[0, 0] - db[1, 0] > 30 and db[1, 1] - db[0, 1] > 30
    print("端口检查(中心阵元直射径,90°):VV %.1f  HV %.1f  VH %.1f  HH %.1f dB  %s"
          % (db[0, 0], db[1, 0], db[0, 1], db[1, 1], "通过" if ok else "失败"), flush=True)
    assert ok, "port order check failed"
    w = MG.rx_weights(A_c[:, :, np.flatnonzero(los)[0]])
    rr = abs(np.einsum("i,ij,j->", w[0], A_c[:, :, np.flatnonzero(los)[0]], w[1])) ** 2
    print("RR 权重 w_rx = %s;直射径 RR / dual = %.3f(应为 0.5)"
          % (np.round(w[0], 3), rr / np.sum(np.abs(A_c[:, :, np.flatnonzero(los)[0]]) ** 2)), flush=True)
    return w


def one(X, ue, el, seed, w):
    F, A_c, tau, los = X.solve(ue, el, seed)
    r = {"trunc": float(X.trunc)}
    if A_c.shape[-1] == 0:
        return r
    G = MG.pol_power(np.moveaxis(F, -1, 0), w)                 # [pos] 功率
    nl = X.nl
    for p in ("VV", "RR"):
        g = G[p]
        r["kenvh_" + p], r["vkenvh_" + p] = MG.k_with_var(g[:nl])
        r["kenv3_" + p], r["vkenv3_" + p] = MG.k_with_var(g)
        r["layer_" + p] = 10 * np.log10(g.reshape(len(DZ), nl).mean(1) + 1e-300)
    r["los"] = float(los.any())
    r["n_paths"] = A_c.shape[-1]
    if los.any():
        w_rx, w_tx = w
        pp = {"dual": np.sum(np.abs(A_c) ** 2, axis=(0, 1)), "VV": np.abs(A_c[0, 0]) ** 2,
              "RR": np.abs(np.einsum("i,ijp,j->p", w_rx, A_c, w_tx)) ** 2}
        tap = (tau - tau.min()) * 1e9 < TAP_NS
        for p, v in pp.items():
            r["kpath_" + p] = kdb(v[los].sum(), v[~los].sum())
            r["ktap_" + p] = kdb(v[tap].sum(), v[~tap].sum())
    return r


def keep_awake():
    try:
        ctypes.windll.kernel32.SetThreadExecutionState(0x80000000 | 0x00000001)
    except Exception:
        pass


def main(n_per):
    keep_awake()
    os.makedirs(OUT, exist_ok=True)
    X = Exact()
    f0 = AF.load("S2", 42, AF.AZ_REF, 10)
    reg = f0["region"]
    idx = np.concatenate([np.flatnonzero(reg == r)[:n_per] for r in (0, 1, 2)])
    UE = np.c_[f0["px"][idx], f0["py"][idx], np.full(len(idx), 1.5)]
    w = check_ports(X, UE[0])
    tag = "_smoke" if n_per < N_PER else ""
    nz = min(N_NOISE, n_per)
    noise_idx = np.concatenate([np.arange(r * n_per, r * n_per + nz) for r in range(3)])
    jobs = [(el, 42, np.arange(len(idx))) for el in ELS] + [(el, 43, noise_idx) for el in ELS]
    total = sum(len(j[2]) for j in jobs)
    done = 0
    t_all = time.time()
    for el, seed, sel in jobs:
        fn = os.path.join(OUT, "mgx_el%02d_s%d%s.npz" % (el, seed, tag))
        if os.path.exists(fn):
            done += len(sel)
            print("跳过 %s" % os.path.basename(fn), flush=True)
            continue
        rows = []
        t0 = time.time()
        for k, j in enumerate(sel):
            ts = time.time()
            r = one(X, UE[j], float(el), seed, w)
            r["t"] = time.time() - ts
            rows.append(r)
            done += 1
            if (k + 1) % 50 == 0 or k + 1 == len(sel):
                el_t = time.time() - t_all
                print("  %2d° s%d  %3d/%d  本格 %.1f min  全部 %d/%d,已用 %.2f h,剩约 %.2f h"
                      % (el, seed, k + 1, len(sel), (time.time() - t0) / 60, done, total, el_t / 3600,
                         el_t / max(done, 1) * (total - done) / 3600), flush=True)
        keys = sorted({k for r in rows for k in r})
        out = {}
        for k in keys:
            shp = next(np.shape(r[k]) for r in rows if k in r)
            out[k] = np.array([r.get(k, np.full(shp, np.nan)) for r in rows], float)
        np.savez(fn, idx=idx[sel], px=UE[sel, 0], py=UE[sel, 1], region=reg[idx[sel]], elev=el,
                 azim=AF.AZ_REF, seed=seed, n_side=N_SIDE, a_grid=A_GRID, dz=np.array(DZ),
                 samples=SAMP, tap_ns=TAP_NS, w_rx=w[0], w_tx=w[1], **out)
        print("已存 %s(%.1f min)" % (os.path.basename(fn), (time.time() - t0) / 60), flush=True)
    print("DONE", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=N_PER)
    a = ap.parse_args()
    main(a.n)
