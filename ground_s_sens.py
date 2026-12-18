# -*- coding: utf-8 -*-
"""地面漫散射系数 S 的敏感性(Cenni et al. 用地面 S 代替车辆),顺带算移动终端的 Doppler 展宽

背景:Cenni, Barbiroli, Degli-Esposti 的卫星-城区 RT 不单独建车,而按车辆占地比例把地面 S 设到
0.5(密集城区,S/C 频段)/ 0.4(城区)/ 0.25(郊区),并认为高仰角的多径主要来自地面散射。
我们的场景所有材质 S = 0.3(默认值,未标定)。这里只改"地面"三种材质的 S:
  asphalt、ground、vegetation_ground;墙、屋顶、水面保持 0.3。
三档:S = 0(地面无漫散射,下限)、0.3(现行)、0.5(Cenni 密集城区值)。
散射方向图用场景默认(与正式扫描一致),Cenni 用的是定向 ER(α_R = 2),这一点不同。

点集与车辆试点相同(validation 点集每区前 200 点,方位 206°),便于与显式车辆的影响对比;
S = 0.3 的 10/30/50° 结果应与 traffic/pilot 的 base 一致(对照)。

移动终端:UE 以 50 km/h 沿最近 SUMO 车道的方向水平运动(方向的正负取 +,Doppler 展宽与正负无关),
代理卫星静止。于是 p.doppler 只含终端运动。Cenni 表 VI 是 3.5 GHz,比较时按 f 缩放(2/3.5)。
代理卫星在 20 km,不能用来算卫星运动造成的 Doppler(离开角张角被放大),所以这里不算。

每点指标(dual = 2x2 四项功率和)
  P_tot [dB]、ds_ns、n_los、n_paths
  kpath_dual、kpath_RR(RHCP 共极化,权重由 90° 直射径定,同 run_rr_azimuths.py)
  fd_rms、fd_mean [Hz](功率加权)、fd_los [Hz](直射径的 Doppler,对照:应 = v·k/λ)

【项目索引】
  所属    5. LSP 与 38.811 对比 / 场景逐步改进 S4(车辆的等效处理),2026-12-02 用户批准开跑
  输入    xml/Paris1_bdtopo_s2/(S2 场景)、results/validation/points.npz、traffic/net/lanes_xy.json + affine.npz
  输出    results/ground_s/gs_S{S×100}_R{区}_el{仰角}.npz;日志 results/ground_s/run.log
  依赖    fast_solver、validation、microgrid、traffic/fcd_to_scene
  运行    python ground_s_sens.py run            # 全部,已有文件跳过
          python ground_s_sens.py bench          # 每区 5 点、30°,三档 S,打印对照
  状态    2026-12-02 新建
"""
import os
import sys
import time
import ctypes
import argparse
import numpy as np

sys.stdout.reconfigure(encoding="utf-8")
ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "traffic"))
import validation as V                     # noqa
import microgrid as MG                     # noqa
from fast_solver import FastSolver, C0     # noqa
import fcd_to_scene as FT                  # noqa
import drjit as dr                         # noqa

OUT = os.path.join(ROOT, "results", "ground_s")
GROUND = ("asphalt", "ground", "vegetation_ground")
S_LIST = [0.0, 0.3, 0.5]
ELS = [10, 30, 50, 70, 90]
N_PTS = 200
V_UE = 50.0 / 3.6
AZ = V.AZ


def keep_awake():
    try:
        ctypes.windll.kernel32.SetThreadExecutionState(0x80000000 | 0x00000001)
    except Exception:
        pass


def street_heading(Q):
    """每个点最近车道段的方向 [rad](场景系,x 东、逆时针);以及到该段的距离 [m]"""
    N = FT.load_net()
    M = np.load(FT.AFF)["M"]
    A, B = [], []
    for xy in N["xy"]:
        s = FT.to_scene(M, np.array(xy))
        A.append(s[:-1]); B.append(s[1:])
    A, B = np.vstack(A), np.vstack(B)
    d = B - A
    L2 = np.maximum((d ** 2).sum(1), 1e-9)
    hd, dist = np.zeros(len(Q)), np.zeros(len(Q))
    for k, q in enumerate(Q):
        u = np.clip(((q - A) * d).sum(1) / L2, 0, 1)
        r = np.hypot(*(A + u[:, None] * d - q).T)
        j = np.argmin(r)
        hd[k], dist[k] = np.arctan2(d[j, 1], d[j, 0]), r[j]
    return hd, dist


class Solver:
    def __init__(self):
        self.S = FastSolver(V.SCENES["S2"], freq_hz=V.FREQ, proxy_km=V.PROXY, samples=V.SAMPLES,
                            edge_diffraction=True, seed=42, clean_every=0)
        self.lam = C0 / V.FREQ
        self.g0 = 2 * (self.lam / (4 * np.pi * self.S.proxy_m)) ** 2
        self.mats = {o.radio_material.name: o.radio_material for o in self.S.scene.objects.values()}
        assert all(g in self.mats for g in GROUND), sorted(self.mats)
        self.n = 0

    def set_ground_s(self, s):
        for g in GROUND:
            self.mats[g].scattering_coefficient = float(s)
        return {k: float(m.scattering_coefficient.numpy()[0]) if hasattr(m.scattering_coefficient, "numpy")
                else float(m.scattering_coefficient) for k, m in self.mats.items()}

    def solve(self, ue, el, vel):
        S = self.S
        tx = S.scene.transmitters["tx"]
        tx.position = [float(v) for v in ue]
        tx.velocity = [float(v) for v in vel]
        S.scene.receivers["rx"].position = S._sat(ue, el, AZ)
        p = S.solver(S.scene, **S.cfg)
        a, tau = p.cir(out_type="numpy", normalize_delays=False)
        fd = np.asarray(p.doppler).reshape(-1)
        del p
        self.n += 1
        dr.flush_malloc_cache()
        if self.n % 200 == 0:
            dr.flush_kernel_cache()
        A = a[0, :, 0, :, :, 0]
        t = np.asarray(tau).reshape(-1, A.shape[-1])[0]
        Pd = np.sum(np.abs(A) ** 2, axis=(0, 1))
        v = (t > 0) & (Pd > 0)
        A, t, fd, Pd = A[:, :, v], t[v], fd[v], Pd[v]
        los = (np.abs(t - S.proxy_m / C0) < 1e-11) & (np.abs(10 * np.log10(Pd / self.g0)) < 0.5)
        return A, t, fd, Pd, los


def kdb(num, den):
    if den <= 0:
        return 80.0
    return float(np.clip(10 * np.log10(max(num, 1e-300) / den), -60, 80))


def metrics(A, t, fd, P, los, w):
    tot = P.sum()
    wt = P / tot
    tm, fm = np.sum(wt * t), np.sum(wt * fd)
    r = dict(P_tot=10 * np.log10(tot), ds_ns=1e9 * np.sqrt(np.sum(wt * (t - tm) ** 2)),
             n_los=float(los.sum()), n_paths=float(len(P)), fd_mean=float(fm),
             fd_rms=float(np.sqrt(np.sum(wt * (fd - fm) ** 2))))
    if los.sum() == 1:
        rr = np.abs(np.einsum("i,ijp,j->p", w[0], A, w[1])) ** 2
        r["kpath_dual"] = kdb(P[los].sum(), P[~los].sum())
        r["kpath_RR"] = kdb(rr[los].sum(), rr[~los].sum())
        r["fd_los"] = float(fd[los][0])
    return r


KEYS = ["P_tot", "ds_ns", "n_los", "n_paths", "kpath_dual", "kpath_RR", "fd_mean", "fd_rms", "fd_los"]


def rr_weights(X, Q, ids):
    X.set_ground_s(0.3)
    A, t, fd, P, los = X.solve([*Q[ids[0]], 1.5], 90.0, [0.0, 0.0, 0.0])
    assert los.sum() == 1, "90° 直射径识别失败"
    L = A[:, :, np.flatnonzero(los)[0]]
    w = MG.rx_weights(L)
    rr = abs(np.einsum("i,ij,j->", w[0], L, w[1])) ** 2 / np.sum(np.abs(L) ** 2)
    assert abs(rr - 0.5) < 0.01, rr
    return w


def fd_expect(el, hd):
    """直射径 Doppler 期望值:UE 速度在卫星方向上的投影 / λ(Sionna 约定:靠近为正)"""
    e, a = np.radians(el), np.radians(AZ)
    k = np.array([np.cos(e) * np.cos(a), np.cos(e) * np.sin(a), np.sin(e)])
    v = V_UE * np.array([np.cos(hd), np.sin(hd), 0.0])
    return float(v @ k) / (C0 / V.FREQ)


def cmd_bench():
    Q, reg = V.load_points()
    X = Solver()
    pts = np.concatenate([np.flatnonzero(reg == r)[:5] for r in range(3)])
    hd, dist = street_heading(Q[pts])
    print("最近车道距离 m:", np.round(dist, 1))
    w = rr_weights(X, Q, pts)
    print("RR 权重", np.round(w[0], 3))
    pb = {r: dict(np.load(os.path.join(ROOT, "traffic", "pilot", "pilot_R%d_base_el30.npz" % (r + 1))))
          for r in range(3)}
    for s in S_LIST:
        print("S =", s, X.set_ground_s(s))
        for k, i in enumerate(pts):
            t0 = time.time()
            r = metrics(*X.solve([*Q[i], 1.5], 30.0, V_UE * np.array([np.cos(hd[k]), np.sin(hd[k]), 0.0])), w)
            ri = int(reg[i]); j = int(np.flatnonzero(pb[ri]["idx"] == i)[0])
            print("  R%d 点 %d  %.2f s  P %.3f(试点基线 %.3f)DS %.1f  K_dual %s K_RR %s  fd_rms %.2f Hz  "
                  "fd_los %s(期望 %.2f)" % (ri + 1, i, time.time() - t0, r["P_tot"], pb[ri]["P_tot"][j], r["ds_ns"],
                                           r.get("kpath_dual"), r.get("kpath_RR"), r["fd_rms"], r.get("fd_los"),
                                           fd_expect(30.0, hd[k])), flush=True)


def cmd_run():
    keep_awake()
    os.makedirs(OUT, exist_ok=True)
    Q, reg = V.load_points()
    X = Solver()
    P = {r: np.flatnonzero(reg == r)[:N_PTS] for r in range(3)}
    HD = {r: street_heading(Q[P[r]]) for r in range(3)}
    w = rr_weights(X, Q, P[0])
    total = len(S_LIST) * 3 * len(ELS) * N_PTS
    done, t_all = 0, time.time()
    for s in S_LIST:
        X.set_ground_s(s)
        for r in range(3):
            for el in ELS:
                fn = os.path.join(OUT, "gs_S%02d_R%d_el%02d.npz" % (round(100 * s), r + 1, el))
                if os.path.exists(fn):
                    done += N_PTS
                    continue
                hd, dist = HD[r]
                rows = []
                for k, i in enumerate(P[r]):
                    vel = V_UE * np.array([np.cos(hd[k]), np.sin(hd[k]), 0.0])
                    rows.append(metrics(*X.solve([*Q[i], 1.5], float(el), vel), w))
                    done += 1
                out = {k: np.array([q.get(k, np.nan) for q in rows], float) for k in KEYS}
                fexp = np.array([fd_expect(el, h) for h in hd])
                np.savez(fn, idx=P[r], S=s, region=r, elev=el, az=AZ, heading=hd, lane_dist=dist, v_ue=V_UE,
                         fd_los_expect=fexp, ground=np.array(GROUND), w_rx=w[0], w_tx=w[1], **out)
                el_t = time.time() - t_all
                ok = np.isfinite(out["fd_los"])
                err = np.abs(out["fd_los"][ok] - fexp[ok]).max() if ok.any() else np.nan
                print("已存 %s  LOS %d  直射径 Doppler 最大偏差 %.3f Hz  已用 %.2f h,剩约 %.2f h"
                      % (os.path.basename(fn), int((out["n_los"] == 1).sum()), err, el_t / 3600,
                         el_t / max(done, 1) * (total - done) / 3600), flush=True)
    print("DONE", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["bench", "run"])
    {"bench": cmd_bench, "run": cmd_run}[ap.parse_args().cmd]()
