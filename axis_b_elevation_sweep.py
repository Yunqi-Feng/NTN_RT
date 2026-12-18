# -*- coding: utf-8 -*-
"""
轴 B:UE 固定、LEO 随仰角移动(方位角固定)

对应 LSP 相关距离方案的「轴 B」—— 38.811 完全空白的一个去相关轴。
目标量:Δθ_corr(让 LSP 去相关所需的仰角变化),进而换算成时间
         T_corr = Δθ_corr / (dθ/dt),与轴 A 的 t_UE = d_corr / v_UE 比较。

几何约定(与本项目其余脚本一致):
  * Tx/Rx 互换 —— UE 是 Transmitter(射线源),卫星是 Receiver。
    原因:卫星作源时场景对它张角仅约 0.1%,射线绝大多数打空。
    互易性已实测:M_下行 = M_上行ᵀ,角度 AoD↔AoA 互换。
  * ★ 代理卫星锚定到**每个 UE 自身**,而非全局原点。
    这样每个 UE 看到的仰角精确等于标称值(散布 = 0)。
    若锚在全局原点、UE 散布 ±500 m,仰角误差达 ±1.43°,
    是 Δθ=0.5° 步长的 3 倍,仰角分辨率将失去意义。
  * 代理距离 20 km 而非真实斜距:float32 的 tau 在 2 ms 上分辨率仅 0.25 ns
    ≈ 半个波长,会摧毁相干叠加。绝对增益/时延由 slant_range.py 事后补回。

每个 UE 单独求解(不批处理):挂了 225 点微网格后,N 个 UE × N 个卫星会产生
N² 对路径数据,显存无法承受。
"""
import os
os.environ["OPTIX_CACHE_MAXSIZE"] = "0"

import time
import numpy as np
import drjit as dr
import mitsuba as mi
from sionna.rt import (load_scene, PlanarArray, AntennaArray, Transmitter,
                       Receiver, PathSolver)
from sionna.rt.antenna_pattern import antenna_pattern_registry
from slant_range import slant_range_km, excess_loss_db

# ============================================================
# 配置
# ============================================================
SCENE_PATH = r"E:\SionnaProjects\xml\Beijing\Beijing_sionna.xml"
OUT_DIR = r"E:\SionnaProjects\results\Beijing_NTN\axis_b"

FREQ_HZ = 3.5e9
AZIMUTH_DEG = 45.0              # ★ 固定方位角
ELEV_START, ELEV_STOP = 10.0, 90.0
DELTA_THETA = 2.0               # 仰角步长;阶段0 标定后再细化到 0.5
PROXY_DIST_KM = 20.0
ALT_KM = 600.0

SCAT_COEFF, XPD_COEFF = 0.3, 0.1

# 微网格(§4.2 narrowband array 近似,用 synthetic_array 实现)
USE_MICROGRID = True
A_GRID = 2.0                    # 微网格边长 (m)
N_SIDE = 15                     # 15x15 = 225 点

UE_HEIGHT = 1.5
UE_POSITIONS = [                # 固定 UE 位置(场景中心区,避开边缘效应)
    [0.0, 0.0, UE_HEIGHT],
    [120.0, -80.0, UE_HEIGHT],
    [-150.0, 90.0, UE_HEIGHT],
]

SOLVER = dict(max_depth=3, samples_per_src=200_000, los=True,
              specular_reflection=True, diffuse_reflection=True,
              diffraction=True, refraction=False, synthetic_array=True)

DS_THRESH_DB = 30.0
C0 = 299792458.0
LAM = C0 / FREQ_HZ
os.makedirs(OUT_DIR, exist_ok=True)


# ============================================================
# 几何
# ============================================================
def sat_from_ue(ue, el_deg, az_deg=AZIMUTH_DEG, dist_m=PROXY_DIST_KM * 1e3):
    """★ 以该 UE 为锚点放置代理卫星 -> 仰角精确等于标称值"""
    el, az = np.radians(el_deg), np.radians(az_deg)
    return [float(ue[0] + dist_m * np.cos(el) * np.cos(az)),
            float(ue[1] + dist_m * np.cos(el) * np.sin(az)),
            float(ue[2] + dist_m * np.sin(el))]


def microgrid_array(pattern="iso", polarization="VH"):
    """水平 15x15 微网格作为合成阵列(单位:波长)"""
    step = A_GRID / (N_SIDE - 1) / LAM
    ii, jj = np.meshgrid(np.arange(N_SIDE), np.arange(N_SIDE), indexing="ij")
    x = ((ii.ravel() - (N_SIDE - 1) / 2) * step).tolist()
    y = ((jj.ravel() - (N_SIDE - 1) / 2) * step).tolist()
    z = [0.0] * (N_SIDE ** 2)
    pos = mi.Point3f(mi.Float(x), mi.Float(y), mi.Float(z))
    return AntennaArray(antenna_pattern_registry.get(pattern)(
        polarization=polarization), pos)


def build_scene():
    s = load_scene(SCENE_PATH)
    s.frequency = FREQ_HZ
    for o in s.objects.values():
        o.radio_material.scattering_coefficient = SCAT_COEFF
        o.radio_material.xpd_coefficient = XPD_COEFF
    # UE 侧(= 仿真发射端)挂微网格;卫星侧单天线
    s.tx_array = (microgrid_array() if USE_MICROGRID else
                  PlanarArray(num_rows=1, num_cols=1, pattern="iso",
                              polarization="VH"))
    s.rx_array = PlanarArray(num_rows=1, num_cols=1, pattern="iso",
                             polarization="VH")
    return s


# ============================================================
# LSP 提取
# ============================================================
def circ_spread(ang_rad, pw):
    if pw.sum() <= 0:
        return np.nan
    mu = np.sum(pw * np.exp(1j * ang_rad)) / pw.sum()
    return np.degrees(np.sqrt(max(-2.0 * np.log(abs(mu) + 1e-30), 0.0)))


def extract_lsp(paths, a, tau):
    """a: [1, rx_ant(2), 1, tx_ant(=225*2 或 2), P, 1]"""
    tau_p = np.asarray(tau).reshape(-1)
    valid = tau_p > 0
    if not valid.any():
        return None
    it = np.asarray(paths.interactions)
    it = it.reshape(it.shape[0], -1)
    th_ue = np.asarray(paths.theta_t).reshape(-1)     # UE 侧 = 下行到达端
    ph_ue = np.asarray(paths.phi_t).reshape(-1)

    A = a[0, :, 0, :, :, 0]                            # [rx_ant, tx_ant, P]
    pw_path = np.sum(np.abs(A) ** 2, axis=(0, 1))      # 逐径总功率 [P]

    # ---- 微网格上的相干叠加 -> K、SF ----
    h = A.sum(axis=2)                                  # 对路径相干求和 [rx_ant, tx_ant]
    if USE_MICROGRID:
        # ★ Sionna 的双极化阵列排列是**极化优先**:[V(全部点), H(全部点)]
        #   (已用 3 位置 x VH 的实验确认:Rx 只收 V 时前半强、后半弱)
        #   按"位置优先"reshape 会同时搞错 K 与 XPR
        h = h.reshape(h.shape[0], 2, N_SIDE ** 2)      # [rx_ant, tx_pol, 点]
        env = np.sqrt(np.sum(np.abs(h) ** 2, axis=(0, 1)))   # [225]
    else:
        env = np.sqrt(np.sum(np.abs(h) ** 2)).reshape(1)
    m1, m2 = np.mean(env ** 2), np.mean(env ** 4)
    t = 2 * m1 ** 2 - m2
    K_mom = (np.sqrt(t) / (m1 - np.sqrt(t))) if (t > 0 and m1 > np.sqrt(t)) \
        else np.inf

    # ---- 机制分类(K 的第二种定义、三段功率比)----
    has = lambda b: (it == b).any(axis=0)
    los_m = (it == 0).all(axis=0) & valid
    spec_m = (~has(2) & ~has(8) & ~has(4) & has(1)) & valid
    inc_m = (has(2) | has(8)) & valid
    p_los, p_spec, p_inc = (pw_path[los_m].sum(), pw_path[spec_m].sum(),
                            pw_path[inc_m].sum())
    tot = pw_path[valid].sum()

    # ---- XPR:共极化 / 交叉极化(在 UE 侧的 V/H 基下)----
    if USE_MICROGRID:
        # 极化优先排列:[rx_ant, tx_pol, 点, 路径];rx_ant 同样是 [V, H]
        M = A.reshape(A.shape[0], 2, N_SIDE ** 2, A.shape[2])
        co = np.abs(M[0, 0]) ** 2 + np.abs(M[1, 1]) ** 2      # V->V, H->H
        cr = np.abs(M[0, 1]) ** 2 + np.abs(M[1, 0]) ** 2      # H->V, V->H
        xpr = 10 * np.log10(co[:, valid].sum() / max(cr[:, valid].sum(), 1e-30))
    else:
        xpr = np.nan

    # ---- DS / ASA / ZSA(门限内)----
    pm_mask = valid & (pw_path > pw_path[valid].max() * 10 ** (-DS_THRESH_DB / 10))
    pm, tm = pw_path[pm_mask], tau_p[pm_mask]
    ds = asa = zsa = np.nan
    if pm.sum() > 0:
        mu = np.sum(pm * tm) / pm.sum()
        ds = np.sqrt(np.sum(pm * (tm - mu) ** 2) / pm.sum()) * 1e9
        asa = circ_spread(ph_ue[pm_mask], pm)
        zsa = circ_spread(th_ue[pm_mask], pm)

    return dict(
        pg_db=10 * np.log10(tot + 1e-30),
        K_mom_db=10 * np.log10(K_mom) if np.isfinite(K_mom) else np.inf,
        K1_db=10 * np.log10(p_los / max(tot - p_los, 1e-30)) if p_los > 0 else -np.inf,
        K2_db=10 * np.log10((p_los + p_spec) / max(p_inc, 1e-30)) if (p_los + p_spec) > 0 else -np.inf,
        xpr_db=xpr, ds_ns=ds, asa_deg=asa, zsa_deg=zsa,
        has_los=bool(p_los > 0), n_paths=int(valid.sum()),
        env_std_over_mean=float(env.std() / max(env.mean(), 1e-30)),
    )


# ============================================================
# 主循环
# ============================================================
if __name__ == "__main__":
    els = np.arange(ELEV_START, ELEV_STOP + 1e-9, DELTA_THETA)
    print("=" * 84)
    print(f"轴 B:UE 固定、LEO 随仰角移动   {FREQ_HZ/1e9:.1f} GHz  "
          f"方位角固定 {AZIMUTH_DEG:.0f}°")
    print(f"  仰角 {ELEV_START:.0f}°~{ELEV_STOP:.0f}°,步长 {DELTA_THETA:.2f}° "
          f"-> {len(els)} 个快照 × {len(UE_POSITIONS)} 个 UE")
    print(f"  代理距离 {PROXY_DIST_KM:.0f} km(卫星锚定到各 UE,仰角散布 = 0)")
    print(f"  微网格 {'开:' + str(N_SIDE) + 'x' + str(N_SIDE) + f'={N_SIDE**2} 点, a={A_GRID} m' if USE_MICROGRID else '关'}")
    print("=" * 84)

    scene = build_scene()
    solver = PathSolver()
    recs = {i: [] for i in range(len(UE_POSITIONS))}
    t_start = time.time()

    for ui, ue in enumerate(UE_POSITIONS):
        for n in list(scene.transmitters.keys()):
            scene.remove(n)
        scene.add(Transmitter(f"ue{ui}", [float(v) for v in ue]))
        for el in els:
            for n in list(scene.receivers.keys()):
                scene.remove(n)
            scene.add(Receiver("sat", sat_from_ue(ue, float(el))))
            p = solver(scene, seed=42, **SOLVER)
            a, tau = p.cir(out_type="numpy", normalize_delays=False)
            dr.sync_thread()
            r = extract_lsp(p, a, tau)
            if r is None:
                continue
            r["elevation_deg"] = float(el)
            r["ue_index"] = ui
            recs[ui].append(r)
        print(f"  UE{ui} {np.round(ue,0)} 完成  "
              f"({len(recs[ui])}/{len(els)} 个仰角,"
              f"累计 {time.time()-t_start:.0f}s)")

    elapsed = time.time() - t_start
    per_solve = elapsed / max(sum(len(v) for v in recs.values()), 1)
    print(f"\n总耗时 {elapsed:.0f}s,单次求解 {per_solve:.2f}s")

    # 保存
    keys = [k for k in recs[0][0] if k != "ue_index"]
    out = {f"ue{ui}_{k}": np.array([r[k] for r in recs[ui]], float)
           for ui in recs for k in keys}
    np.savez_compressed(
        os.path.join(OUT_DIR, f"axis_b_az{AZIMUTH_DEG:.0f}_dth{DELTA_THETA:g}.npz"),
        elevations=els, ue_positions=np.array(UE_POSITIONS),
        azimuth_deg=AZIMUTH_DEG, frequency_hz=FREQ_HZ,
        proxy_dist_km=PROXY_DIST_KM, alt_km=ALT_KM,
        slant_range_km=slant_range_km(els, ALT_KM),
        excess_loss_db=excess_loss_db(els, ALT_KM, PROXY_DIST_KM),
        scattering_coefficient=SCAT_COEFF, xpd_coefficient=XPD_COEFF,
        microgrid=USE_MICROGRID, a_grid=A_GRID, n_side=N_SIDE,
        solver=str(SOLVER), per_solve_s=per_solve,
        swap_note="仿真方向 UE->卫星;真实下行 M_down=M_up^T,角度 AoD<->AoA 互换",
        **out)

    # 概览
    print("\n" + "=" * 84)
    print(f"{'仰角':>6}" + "".join(f"{f'UE{i} K(dB)':>12}{f'UE{i} pg(dB)':>13}"
                                   for i in range(len(UE_POSITIONS))))
    print("-" * 84)
    for j in range(0, len(els), max(1, len(els) // 10)):
        line = f"{els[j]:>6.1f}"
        for ui in recs:
            if j < len(recs[ui]):
                line += f"{recs[ui][j]['K_mom_db']:>12.2f}{recs[ui][j]['pg_db']:>13.1f}"
        print(line)
    print("=" * 84)
    print("已保存:", OUT_DIR)
    print("提示:绝对增益/时延需用 slant_range.py 按仰角补回真实斜距")
