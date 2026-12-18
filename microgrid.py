# -*- coding: utf-8 -*-
"""微网格窄带场合成与包络 K 因子(Greenstein 矩估计),供 run_microgrid_k.py 与核对脚本使用

场合成(平面波近似,同 snapshot_pipeline.grid_field,改在 GPU 上算):
    F[n] = Σ_i A_i · exp(+j (2π/λ) k̂_i · l_n)
  A_i 是第 i 条径的 2x2 极化复增益(FastSolver.solve 的 "A",[rx_pol, tx_pol, path]),
  k̂_i 是 UE(Tx)端的离开方向(theta_t / phi_t),l_n 是网格点相对 UE 的偏移。
  符号 +1 与 Sionna 的 exp(−jkd) 约定一致(UE 沿离开方向移动,路径变短,相位增加);
  check_microgrid_exact.py 用逐阵元真实追踪(synthetic_array=False)核对。
  何时准:代理卫星在 20 km,入射是平面波,平面墙的镜面反射仍是平面波,平移网格时严格成立;
  漫散射与绕射相当于近处点源 / 棱边源,近于 2D²/λ(2 m 网格约 53 m)时有相位误差。

极化:
  VV      A[0, 0](两端线极化 V 端口)
  RR      两端右旋圆极化的共极化:y = w_rx^T A w_tx,w_tx = [1, −j]/√2(端口 V、H),
          w_rx = [1, +j·s]/√2,s 由 LOS 径的 A_HH / A_VV 的符号定(rx_weights()),
          使直射径的共极化功率最大。镜面反射在布儒斯特角以上会翻转旋向,所以 RR 会压低
          地面反射 —— 这是 RR 与 VV 的 K 不同的主要原因。

包络 K(Greenstein / Tanghe 2008 式 (8)(9),由功率样本的一、二阶矩):
    γ = Var[P] / E[P]²,  A² = E[P]·√(1 − γ),  2b² = E[P]·(1 − √(1 − γ)),  K = A² / 2b²
  γ ≥ 1(比瑞利还散)时 K 取下限 −30 dB;γ ≈ 0 时取上限 +40 dB。
  方差:奇偶点半分,var(K_dB) ≈ (K_奇 − K_偶)² / 8(同 analyze_dcorr.k_vv_db)。

【项目索引】
  所属    2. 求解器辅助(微网格)
  被调用  run_microgrid_k.py、check_microgrid_exact.py
  依赖    numpy、torch(CUDA,没有 GPU 时退回 CPU)
  状态    2026-12-01 新建
"""
import numpy as np
import torch

C0 = 299_792_458.0
DEV = "cuda" if torch.cuda.is_available() else "cpu"
K_LO, K_HI = -30.0, 40.0


def offsets(n_side=15, a=2.0, dz=(0.0,)):
    """网格偏移 [n, 3]:每层 n_side × n_side、边长 a 的水平方阵,层高偏移 dz(相对 UE)"""
    g = np.linspace(-a / 2, a / 2, n_side)
    gx, gy = np.meshgrid(g, g)
    return np.concatenate([np.c_[gx.ravel(), gy.ravel(), np.full(gx.size, z)] for z in dz])


def kvec(theta_deg, phi_deg):
    th, ph = np.radians(theta_deg), np.radians(phi_deg)
    return np.stack([np.sin(th) * np.cos(ph), np.sin(th) * np.sin(ph), np.cos(th)], axis=1)


def field(A, theta_deg, phi_deg, off, lam, chunk=16_000, sign=+1.0):
    """[n_pt, 2, 2] 复场;对路径分块在 GPU 上累加"""
    k = torch.as_tensor(kvec(theta_deg, phi_deg), dtype=torch.float64, device=DEV)
    L = torch.as_tensor(off, dtype=torch.float64, device=DEV)
    At = torch.as_tensor(np.asarray(A), dtype=torch.complex64, device=DEV)
    F = torch.zeros((len(off), At.shape[0], At.shape[1]), dtype=torch.complex64, device=DEV)
    c = sign * 2 * np.pi / lam
    for s in range(0, k.shape[0], chunk):
        psi = (c * (L @ k[s:s + chunk].T)).to(torch.float32)        # [pt, c]
        F += torch.einsum("np,ijp->nij", torch.exp(1j * psi), At[:, :, s:s + chunk])
    return F.cpu().numpy()


def rx_weights(A_los):
    """由一条 LOS 径的 2x2 增益定 RR 的收发权重(见文件头)"""
    s = np.sign(np.real(A_los[1, 1] / A_los[0, 0]))
    w_tx = np.array([1.0, -1j]) / np.sqrt(2)
    w_rx = np.array([1.0, 1j * s]) / np.sqrt(2)
    return w_rx, w_tx


def pol_power(F, w):
    """F [..., 2, 2] -> dict 功率:VV 与 RR"""
    w_rx, w_tx = w
    rr = np.einsum("i,...ij,j->...", w_rx, F, w_tx)
    return {"VV": np.abs(F[..., 0, 0]) ** 2, "RR": np.abs(rr) ** 2}


def k_moment(p):
    """Greenstein 矩估计 K [dB],p 为功率样本(最后一维)"""
    p = np.asarray(p, float)
    m = p.mean(-1)
    v = p.var(-1)
    with np.errstate(invalid="ignore", divide="ignore"):
        g = v / m ** 2
        s = np.sqrt(np.clip(1 - g, 0, 1))
        k = 10 * np.log10(s / (1 - s))
    k = np.where(g >= 1, K_LO, k)
    return np.clip(np.nan_to_num(k, nan=K_LO, posinf=K_HI), K_LO, K_HI)


def k_with_var(p):
    """(K_dB, 半分法方差)"""
    k = k_moment(p)
    ka, kb = k_moment(p[..., 0::2]), k_moment(p[..., 1::2])
    return k, (ka - kb) ** 2 / 8.0
