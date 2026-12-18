# -*- coding: utf-8 -*-
"""
LEO-NTN 仰角扫描:北京场景,10°–90°

设计要点(依据《LEO-NTN 非平稳信道与 RT-GBSCM 分工》讨论结论):

 1. 极化无关:两端 iso + VH,逐径导出完整 2×2 极化矩阵 M_l。
    天线方向图/圆极化/UE 姿态/Faraday 旋转全部留到后处理,无需重跑 RT。
    (已验证 LOS 的 M_l = diag(1,−1),与 3GPP 38.901 一致)

 2. 反向仿真:UE 作为源(Tx)、卫星作为目标(Rx)。
    若按物理方向把卫星当源,场景对它张角仅约 0.1%,射线绝大多数打空。
    实测互易性:**M_下行 = M_上行ᵀ**(纯转置,无需 diag(1,−1) 修正),
    角度 AoD↔AoA 互换。本脚本按仿真方向原样导出并打标记。

 3. 代理距离:卫星放在 PROXY_DIST_KM 而非真实轨道高度。
    实测:真实 640 km 时 tau(float32)分辨率仅 ~0.25 ns,在 2 GHz 下是半个
    波长,摧毁相干叠加;20 km 时 ~0.008 ns。公共时延/损耗/Doppler 由 SGP4 解析补回。

 4. 散射系数可扫:三段功率比是最关键输出,完全依赖 scattering_coefficient,
    必须做敏感性分析(默认材质该值为 0,漫散射路径会恒为 0)。

 5. ★ 存储控制:漫散射会产生数十万条极弱路径,全存不可行
    (3 UE 单快照即 24 MB → 100 UE × 500 快照 × 3 个 S 约 700 TB)。
    方案:逐径只保留动态范围 DYNAMIC_RANGE_DB 以内的路径,
    同时**按传播机制分类累加全部路径的功率**并单独存储 —— 三段功率比用的是
    漫散射的功率总和而非每一条,因此该指标仍然精确无损。
"""
import os
os.environ["OPTIX_CACHE_MAXSIZE"] = "0"      # 本机 OptiX 缓存 bug 规避

import time
import numpy as np
import drjit as dr
import mitsuba as mi
from sionna.rt import (load_scene, PlanarArray, Transmitter, Receiver,
                       PathSolver)

# ============================================================
# 配置
# ============================================================
SCENE_PATH = r"E:\SionnaProjects\xml\Beijing\Beijing_sionna.xml"
OUT_DIR    = r"E:\SionnaProjects\results\Beijing_NTN\scan"

FREQ_HZ        = 2e9
ELEVATIONS     = np.arange(10.0, 91.0, 10.0)   # 仰角扫描 10°~90°
AZIMUTH_DEG    = 45.0
PROXY_DIST_KM  = 20.0
REAL_ALT_KM    = 600.0        # 真实轨道高度,仅记录进元数据供后处理补回斜距

SCATTERING_COEFFS = [0.3]        # 正式跑改成 [0.1, 0.3, 0.5] 做敏感性分析
XPD_COEFF         = 0.1

# UE 网格:在建筑区内撒点,自动剔除落在建筑内部的点
UE_HEIGHT     = 1.5
UE_AREA       = (-400.0, 400.0, -400.0, 400.0)   # xmin,xmax,ymin,ymax
UE_GRID_STEP  = 100.0                            # 网格步长(m)
MAX_UE        = 100                               # 上限,直接决定耗时与存储

# 存储控制
DYNAMIC_RANGE_DB = 50.0        # 逐径只保留比该 UE 最强径弱 50 dB 以内的
SAVE_VERTICES    = True        # 交互点坐标(体积大,不需要可关)

# 显存控制:UE 太多会一次性爆显存(4GB 卡上 40 UE × 2M 采样即 OOM),分批跑
UE_BATCH = 4

SOLVER = dict(max_depth=8, samples_per_src=2_000_000,
              los=True, specular_reflection=True,
              diffuse_reflection=True,     # ★ 必开:RT 不可替代的部分
              diffraction=True, refraction=False)

os.makedirs(OUT_DIR, exist_ok=True)
C0 = 299792458.0
# 机制分类位:1=镜面 2=漫散射 4=折射 8=绕射
IT_SPEC, IT_DIFF, IT_REFR, IT_DIFFR = 1, 2, 4, 8


# ============================================================
# UE 网格生成(剔除建筑内部的点)
# ============================================================
def make_ue_grid(scene):
    """在 UE_AREA 内撒网格点,向上打射线剔除落在建筑内部的点"""
    xs = np.arange(UE_AREA[0], UE_AREA[1] + 1e-6, UE_GRID_STEP)
    ys = np.arange(UE_AREA[2], UE_AREA[3] + 1e-6, UE_GRID_STEP)
    cand = [(float(x), float(y)) for x in xs for y in ys]

    ox = mi.Float([c[0] for c in cand])
    oy = mi.Float([c[1] for c in cand])
    oz = mi.Float([UE_HEIGHT] * len(cand))
    ray = mi.Ray3f(o=mi.Point3f(ox, oy, oz),
                   d=mi.Vector3f(0.0, 0.0, 1.0))       # 垂直向上
    si = scene.mi_scene.ray_intersect(ray)
    hit_t = np.array(si.t)
    # 向上很近就撞到东西 -> 点在建筑内部(撞到的是楼板/屋顶内侧)
    outdoor = ~(np.isfinite(hit_t) & (hit_t < 60.0))

    ue = [[c[0], c[1], UE_HEIGHT] for c, ok in zip(cand, outdoor) if ok]
    if len(ue) > MAX_UE:                                # 均匀抽稀
        idx = np.linspace(0, len(ue) - 1, MAX_UE).astype(int)
        ue = [ue[i] for i in idx]
    return ue, len(cand)


def sat_position(el_deg, az_deg, dist_m, origin):
    el, az = np.radians(el_deg), np.radians(az_deg)
    return [float(origin[0] + dist_m * np.cos(el) * np.cos(az)),
            float(origin[1] + dist_m * np.cos(el) * np.sin(az)),
            float(origin[2] + dist_m * np.sin(el))]


def build_scene(scat_coeff):
    scene = load_scene(SCENE_PATH)
    scene.frequency = FREQ_HZ
    for obj in scene.objects.values():          # 默认 0 -> 漫散射恒为 0
        m = obj.radio_material
        m.scattering_coefficient = scat_coeff
        m.xpd_coefficient = XPD_COEFF
    scene.tx_array = PlanarArray(num_rows=1, num_cols=1,
                                 pattern="iso", polarization="VH")
    scene.rx_array = PlanarArray(num_rows=1, num_cols=1,
                                 pattern="iso", polarization="VH")
    return scene


# ============================================================
# 单快照
# ============================================================
def _solve_batch(el_deg, scat_coeff, ue_positions, sat):
    """对一批 UE 求解,返回原始数组(显存受限,故分批)"""
    scene = build_scene(scat_coeff)
    for i, p in enumerate(ue_positions):
        scene.add(Transmitter(f"ue{i}", [float(v) for v in p]))
    scene.add(Receiver("sat", sat))
    paths = PathSolver()(scene, seed=42, **SOLVER)
    # cir() 才真正触发 drjit 求值,计时必须包含它,否则耗时严重低估
    a, tau = paths.cir(out_type="numpy", normalize_delays=False)
    dr.sync_thread()
    return paths, a, tau


def snapshot(el_deg, scat_coeff, ue_positions):
    sat = sat_position(el_deg, AZIMUTH_DEG, PROXY_DIST_KM * 1e3,
                       [0.0, 0.0, UE_HEIGHT])
    t0 = time.time()
    chunks, agg_acc, ue_off = [], None, 0
    for b0 in range(0, len(ue_positions), UE_BATCH):
        batch = ue_positions[b0:b0 + UE_BATCH]
        paths, a, tau = _solve_batch(el_deg, scat_coeff, batch, sat)
        chunks.append(_extract(paths, a, tau, len(batch), ue_off))
        ue_off += len(batch)
    elapsed = time.time() - t0
    return _merge(chunks, el_deg, scat_coeff, ue_positions, sat, elapsed)


def _extract(paths, a, tau, n_ue, ue_off):
    """从一批的求解结果里抽出逐径数据与机制功率聚合"""
    # a: [1, 2, n_ue, 2, P, 1] -> M[ue, path, 2, 2],保留完整极化(勿对天线维求和)
    M_all = np.transpose(a[0, :, :, :, :, 0], (1, 3, 0, 2))
    tau_all = np.asarray(tau).reshape(n_ue, -1)
    it_all = np.asarray(paths.interactions)
    it_all = it_all.reshape(it_all.shape[0], n_ue, -1)          # [D, ue, P]
    ob_all = np.asarray(paths.objects).reshape(it_all.shape)
    th_ue = np.asarray(paths.theta_t).reshape(n_ue, -1)
    ph_ue = np.asarray(paths.phi_t).reshape(n_ue, -1)
    th_sa = np.asarray(paths.theta_r).reshape(n_ue, -1)
    ph_sa = np.asarray(paths.phi_r).reshape(n_ue, -1)
    vt_all = (np.asarray(paths.vertices).reshape(it_all.shape + (3,))
              if SAVE_VERTICES else None)

    pw_all = np.sum(np.abs(M_all) ** 2, axis=(-1, -2))          # [ue, P]
    valid = tau_all > 0

    # ---- 机制分类的功率累加(全部路径参与,不受裁剪影响)----
    has = lambda bit: (it_all == bit).any(axis=0)               # [ue, P]
    pure_los = (it_all == 0).all(axis=0) & valid
    spec_only = (~has(IT_DIFF) & ~has(IT_DIFFR) & ~has(IT_REFR)
                 & has(IT_SPEC) & valid)
    with_diff = has(IT_DIFF) & valid
    with_dfr = has(IT_DIFFR) & valid
    agg = dict(
        p_los=pw_all[pure_los].sum(),
        p_specular=pw_all[spec_only].sum(),
        p_diffuse=pw_all[with_diff].sum(),        # 三段功率比的第三段
        p_diffraction=pw_all[with_dfr].sum(),
        p_total=pw_all[valid].sum(),
        n_los=int(pure_los.sum()), n_specular=int(spec_only.sum()),
        n_diffuse=int(with_diff.sum()), n_diffraction=int(with_dfr.sum()),
        n_valid=int(valid.sum()),
    )
    # 每个 UE 单独的三段功率(GBSCM 要逐 Rx 统计)
    agg["p_los_per_ue"] = np.where(pure_los, pw_all, 0).sum(axis=1)
    agg["p_specular_per_ue"] = np.where(spec_only, pw_all, 0).sum(axis=1)
    agg["p_diffuse_per_ue"] = np.where(with_diff, pw_all, 0).sum(axis=1)
    agg["p_total_per_ue"] = np.where(valid, pw_all, 0).sum(axis=1)

    # ---- 逐径裁剪:阈值按**每个 UE 自己的最强径**取,分批也不受影响 ----
    pw_masked = np.where(valid, pw_all, 0.0)
    pk = pw_masked.max(axis=1, keepdims=True)                    # [ue,1]
    keep = valid & (pw_all > pk * 10 ** (-DYNAMIC_RANGE_DB / 10))
    ui, pi = np.where(keep)
    order = np.lexsort((tau_all[ui, pi], ui))                    # 按 UE、再按时延
    ui, pi = ui[order], pi[order]

    out = dict(
        ue_index=(ui + ue_off).astype(np.int32),                 # 全局 UE 编号
        M=M_all[ui, pi].astype(np.complex64),                    # [N, 2, 2]
        tau=tau_all[ui, pi].astype(np.float64),
        theta_ue=th_ue[ui, pi], phi_ue=ph_ue[ui, pi],
        theta_sat=th_sa[ui, pi], phi_sat=ph_sa[ui, pi],
        interactions=it_all[:, ui, pi].astype(np.uint8),
        objects=ob_all[:, ui, pi].astype(np.int32),
    )
    if SAVE_VERTICES:
        out["vertices"] = vt_all[:, ui, pi].astype(np.float32)
    return out, agg


def _merge(chunks, el_deg, scat_coeff, ue_positions, sat, elapsed):
    """把各批结果拼起来:逐径数组沿路径轴拼接,功率聚合相加"""
    per_path_keys = [k for k in chunks[0][0].keys()]
    merged = {}
    for k in per_path_keys:
        arrs = [c[0][k] for c in chunks]
        ax = 1 if arrs[0].ndim > 1 and k in ("interactions", "objects",
                                             "vertices") else 0
        merged[k] = np.concatenate(arrs, axis=ax)

    scalar_keys = ["p_los", "p_specular", "p_diffuse", "p_diffraction",
                   "p_total", "n_los", "n_specular", "n_diffuse",
                   "n_diffraction", "n_valid"]
    agg = {k: sum(c[1][k] for c in chunks) for k in scalar_keys}
    for k in ["p_los_per_ue", "p_specular_per_ue", "p_diffuse_per_ue",
              "p_total_per_ue"]:
        agg[k] = np.concatenate([c[1][k] for c in chunks])

    merged.update({f"agg_{k}": v for k, v in agg.items()})
    merged.update(dict(
        elevation_deg=el_deg, azimuth_deg=AZIMUTH_DEG, frequency_hz=FREQ_HZ,
        proxy_dist_m=PROXY_DIST_KM * 1e3, real_alt_km=REAL_ALT_KM,
        sat_position=np.array(sat), ue_positions=np.array(ue_positions),
        scattering_coefficient=scat_coeff, xpd_coefficient=XPD_COEFF,
        dynamic_range_db=DYNAMIC_RANGE_DB, ue_batch=UE_BATCH,
        solver_config=str(SOLVER),
        swap_note=("仿真方向 UE->卫星;真实下行 M_down = M_up^T,"
                   "且 theta_ue/phi_ue 与 theta_sat/phi_sat 互换"),
        zenith_singular=bool(el_deg >= 89.0),
        elapsed_s=elapsed,
    ))
    return merged, agg


# ============================================================
# 主循环
# ============================================================
if __name__ == "__main__":
    ue_positions, n_cand = make_ue_grid(build_scene(SCATTERING_COEFFS[0]))
    print("=" * 86)
    print(f"北京场景 LEO-NTN 仰角扫描  {FREQ_HZ/1e9:.1f} GHz  "
          f"代理距离 {PROXY_DIST_KM:.0f} km")
    print(f"UE 网格:候选 {n_cand} 点 -> 室外 {len(ue_positions)} 点"
          f"(步长 {UE_GRID_STEP:.0f} m,上限 {MAX_UE})")
    print(f"逐径裁剪:保留最强径 {DYNAMIC_RANGE_DB:.0f} dB 以内;"
          f"机制功率按全路径精确累加")
    print("=" * 86)
    print(f"{'仰角':>6}{'散射S':>7}{'总径':>9}{'留存':>8}{'LOS':>5}"
          f"{'镜面dB':>9}{'漫散dB':>9}{'绕射dB':>9}{'耗时s':>8}{'MB':>7}")
    print("-" * 86)

    db = lambda p: 10 * np.log10(p + 1e-30)
    for S in SCATTERING_COEFFS:
        for el in ELEVATIONS:
            d, agg = snapshot(float(el), float(S), ue_positions)
            fn = os.path.join(OUT_DIR, f"snap_el{el:04.1f}_S{S:.2f}.npz")
            np.savez_compressed(fn, **d)
            mb = os.path.getsize(fn) / 1e6
            flag = " ⚠天顶" if d["zenith_singular"] else ""
            print(f"{el:>6.1f}{S:>7.2f}{agg['n_valid']:>9d}"
                  f"{len(d['tau']):>8d}{agg['n_los']:>5d}"
                  f"{db(agg['p_specular']):>9.1f}{db(agg['p_diffuse']):>9.1f}"
                  f"{db(agg['p_diffraction']):>9.1f}"
                  f"{d['elapsed_s']:>8.1f}{mb:>7.1f}{flag}")

    print("-" * 86)
    print("已保存到:", OUT_DIR)
