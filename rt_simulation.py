# -*- coding: utf-8 -*-
"""
Sionna RT 射线追踪仿真:伦敦街区场景
- 放置一个基站发射机 (Tx) 和一个接收机 (Rx)
- 计算传播路径(反射/绕射等)
- 渲染射线图 + 导出信道数据

本机注意:驱动 596.08 的 OptiX 缓存有 bug,脚本内已禁用缓存。
坐标系:本场景竖直方向是 Z 轴(地面 Z≈0,最高楼约 106m),坐标写作 [x, y, 高度z]。
        注意:Blender 导出时选不同的 Forward/Up 会改变竖直轴,换场景后务必用 bbox 确认。
"""
import os
os.environ["OPTIX_CACHE_MAXSIZE"] = "0"        # 规避本机 OptiX 缓存崩溃
os.environ["PYTHONIOENCODING"] = "utf-8"

import sys
import numpy as np
import sionna.rt as rt

from sionna.rt import (LambertianPattern, DirectivePattern, BackscatteringPattern,\
                      load_scene, Camera, Transmitter, Receiver, PlanarArray,\
                      PathSolver, RadioMapSolver, cpx_abs, cpx_convert)

# 圆极化支持(自定义模块,与本文件同目录)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import circular_polarization   # noqa: F401  导入即注册 *_cp 方向图

# ============================================================
# 1) 加载场景 + 全局无线电参数
# ============================================================
SCENE_PATH = r"E:\SionnaProjects\xml\Paris1\Paris1_sionna.xml"
OUT_DIR    = r"E:\SionnaProjects\results\Paris1_NTN"
os.makedirs(OUT_DIR, exist_ok=True)

scene = load_scene(SCENE_PATH)
scene.frequency = 2e9        # 载波频率 (Hz)。3.5 GHz 是 5G 常用频段
                               # 频率越高,反射/绕射衰减越大,材质介电参数也随频率变

# ============================================================
# 2) 配置天线阵列(发射端 / 接收端)
# ============================================================
# PlanarArray = 平面天线阵列。这里用最简单的单天线 (1x1)。
#   num_rows/num_cols : 阵元行列数(做 MIMO/波束赋形时才 >1)
#   pattern           : 单元方向图。"tr38901"=3GPP基站扇区天线;"iso"=各向同性;"dipole"=偶极子
#   polarization      : "V"垂直 / "H"水平 / "VH"双极化 / "cross"交叉(以上为线极化)
#                       "RHCP"右旋圆 / "LHCP"左旋圆(由 circular_polarization 模块提供)
#
# ★ 改这两行即可切换极化方式 ★
TX_POL = "VH"      # 发射极化:"V" / "H" / "RHCP" / "LHCP"
RX_POL = "VH"      # 接收极化:同上。圆极化时填物理真实旋向即可

def make_array(pattern_base, pol, side, num_rows=1, num_cols=1):
    """按极化类型构造天线阵列。

    圆极化要走 *_cp 方向图,且**接收端必须传 side="rx"**:
    Sionna 在“到达方向”的局部坐标系里直接使用接收方向图(不做共轭),
    该坐标系相对发射端是镜像的,会翻转圆极化旋向。若两端都写 "RHCP"
    而不加 side="rx",算出来会是正交(零功率)。
    """
    if pol.upper() in ("RHCP", "LHCP"):
        return PlanarArray(num_rows=num_rows, num_cols=num_cols,
                           pattern=f"{pattern_base}_cp",
                           polarization=pol.upper(), side=side)
    return PlanarArray(num_rows=num_rows, num_cols=num_cols,
                       pattern=pattern_base, polarization=pol.upper())

scene.tx_array = make_array("iso", TX_POL, side="tx")
scene.rx_array = make_array("iso", RX_POL, side="rx")

# ============================================================
# 3) 放置 UE 与卫星(按仰角/方位角 + 代理距离)
# ============================================================
# 几何约定:Tx/Rx 互换 —— UE 是射线源(Transmitter),卫星是目标(Receiver)。
#   卫星作源时场景对它张角仅约 0.1%,射线绝大多数打空。
#   互易性已实测:M_下行 = M_上行ᵀ,角度 AoD↔AoA 互换。
#
# ★ 代理距离:卫星放在 PROXY_DIST_KM 而非真实斜距。
#   真实 600 km 轨道斜距 600~1932 km,时延 2~6.4 ms,而 tau 是 float32,
#   在 2 ms 上分辨率仅 0.25 ns ≈ 半个波长 —— 相干叠加失真,K 因子不可信。
#   公共时延/损耗/Doppler 由 slant_range.py 解析补回,零信息损失。
from slant_range import (slant_range_km, excess_loss_db,          # noqa: E402
                         correct_path_gain_db, correct_delay_s, doppler_hz)

ELEV_DEG      = 20.0          # ★ 改这里切换仰角
AZIM_DEG      = 13.4          # ★ 改这里切换方位角
PROXY_DIST_KM = 20.0          # 代理距离
ALT_KM        = 600.0         # 真实轨道高度(仅用于事后换算)

# UE 位置:街道峡谷里的典型点,不是开阔地。
# 场景原点 (0,0) 落在杜乐丽花园草坪上,对城区统计不典型。
# 本点由网格搜索选出:距最近建筑 6.1 m(在街道里),100 m 内墙脚顶点 2380 个
# (全场密度最高),对应巴黎 7 区圣日耳曼一带的奥斯曼街区。
UE_POS = [-380.0, -600.0, 1.5]

_el, _az = np.radians(ELEV_DEG), np.radians(AZIM_DEG)
_d = PROXY_DIST_KM * 1e3
# 卫星锚定到 UE 自身 -> 该 UE 看到的仰角精确等于标称值
SAT_POS = [float(UE_POS[0] + _d * np.cos(_el) * np.cos(_az)),
           float(UE_POS[1] + _d * np.cos(_el) * np.sin(_az)),
           float(UE_POS[2] + _d * np.sin(_el))]

tx = Transmitter(name="tx", position=UE_POS, power_dbm=20)   # UE = 射线源
rx = Receiver(name="rx", position=SAT_POS)                   # 代理卫星
scene.add(tx)
scene.add(rx)
tx.look_at(rx)

print(f"几何: 仰角 {ELEV_DEG:.1f}°, 方位角 {AZIM_DEG:.1f}°")
print(f"  UE   {UE_POS}")
print(f"  代理卫星 {np.round(SAT_POS, 0)}  (距离 {PROXY_DIST_KM:.0f} km)")
print(f"  真实斜距 {slant_range_km(ELEV_DEG, ALT_KM):.0f} km "
      f"(h={ALT_KM:.0f} km) -> 事后需补 {excess_loss_db(ELEV_DEG, ALT_KM, PROXY_DIST_KM):.2f} dB")

# ============================================================
# 4) 配置射线追踪求解器(核心参数)
# ============================================================
solver = PathSolver()
paths = solver(
    scene,
    max_depth=4,               # 每条路径最多经历几次交互(反射/绕射)。越大越准也越慢,城区常用 3~8
    samples_per_src=1_000_000, # 每个源发射的探测光线数。越大越不易漏掉路径,越吃显存/时间
    los=True,                  # 是否计算直射径 (Line-of-Sight)
    specular_reflection=True,  # 镜面反射(墙面反射)——城区主要多径来源,建议开
    diffraction=True,          # 楼角绕射——NLOS(非视距)场景关键,城区建议开
    refraction=True,          # 折射(穿透墙体)——室外传播可关,想算室内覆盖再开
    diffuse_reflection=True, # 漫反射(粗糙表面散射)——更真实但很慢,先关
    seed=42,                   # 随机种子,保证结果可复现
)

# ============================================================
# 5) 打印结果概览
# ============================================================
# a: 复数信道系数, tau: 时延(秒)。normalize_delays=False 保留真实绝对时延
# a 形状 [num_rx, rx_ant, num_tx, tx_ant, num_paths, time];tau 按路径存(不随天线变)
a, tau = paths.cir(out_type="numpy", normalize_delays=False)

# 每条路径的时延(1维,长度=num_paths):把 tau 里长度为1的收发维压掉
tau_p = tau.reshape(-1) if tau.ndim == 1 else np.squeeze(tau)
tau_p = np.atleast_1d(tau_p)
# 每条路径的功率:在“除路径轴外”的所有维度(天线/时间)上对 |a|^2 求和
path_axis = a.ndim - 2
sum_axes = tuple(i for i in range(a.ndim) if i != path_axis)
power_per_path = np.sum(np.abs(a)**2, axis=sum_axes)   # -> [num_paths]

valid = tau_p > 0                        # 有效路径:真实时延为正(-1 表无效占位)
num_paths = int(np.sum(valid))

# ---- 角度信息(每条路径一组) ----
# theta = 天顶角:从 +Z 轴量起,0°=正上方,90°=水平,180°=正下方
# phi   = 方位角:xy 平面内从 +X 轴逆时针量起,范围 -180°~180°
# 下标 t = 发射端(离开角 AoD),r = 接收端(到达角 AoA)
def _deg(x):
    return np.degrees(np.atleast_1d(np.squeeze(np.array(x))))

theta_t = _deg(paths.theta_t)     # 发射天顶角
phi_t   = _deg(paths.phi_t)       # 发射方位角
theta_r = _deg(paths.theta_r)     # 到达天顶角
phi_r   = _deg(paths.phi_r)       # 到达方位角
# 俯仰角(仰角)更直观:elevation = 90 - theta,正值表示朝上
elev_t  = 90.0 - theta_t
elev_r  = 90.0 - theta_r

# ---- 每条路径的逐跳交互类型 ----
# 取值见 sionna.rt.constants.InteractionType:
#   0=无(纯 LOS 直射) 1=镜面反射 2=漫反射 4=折射(穿墙) 8=绕射
# 注意:穿墙折射径的时延与几何直线几乎相同,只靠时延无法与真 LOS 区分,必须看这里
interactions = np.array(paths.interactions)
interactions = interactions.reshape(interactions.shape[0], -1)  # [max_depth, num_paths]
is_pure_los = (interactions == 0).all(axis=0) & valid            # 真正的直射径

freq_hz = float(np.array(scene.frequency).flatten()[0])
print("=" * 55)
print(f"载波频率      : {freq_hz/1e9:.2f} GHz")
print(f"极化方式      : 发 {TX_POL} -> 收 {RX_POL}")
print(f"发射天线数    : {a.shape[3]}   接收天线数: {a.shape[1]}")
print(f"找到有效路径数: {num_paths}")
if num_paths > 0:
    gains_db = 10 * np.log10(power_per_path[valid] + 1e-30)  # 每条径功率增益(全阵列合计)
    delays_ns = tau_p[valid] * 1e9
    total_gain_db = 10*np.log10(np.sum(power_per_path[valid]) + 1e-30)
    print(f"最强路径增益  : {gains_db.max():.1f} dB")
    print(f"路径损耗(总) : {-total_gain_db:.1f} dB")
    print(f"时延范围      : {delays_ns.min():.1f} ~ {delays_ns.max():.1f} ns"
          f"   (超量时延跨度 {delays_ns.max()-delays_ns.min():.1f} ns)")

    # ---- 大尺度参数:必须用功率加权的矩,不能用 max-min ----
    # max-min 只反映最远的那条弱径,对门限极其敏感,不是 3GPP 定义的 DS/AS。
    _p = power_per_path[valid]
    _w = _p / _p.sum()

    # RMS 时延扩展(TR 38.901 的 DS 定义:时延的功率加权二阶中心矩)
    _tau_mean = float(np.sum(_w * delays_ns))
    rms_ds_ns = float(np.sqrt(np.sum(_w * (delays_ns - _tau_mean) ** 2)))
    print(f"RMS 时延扩展  : {rms_ds_ns:.1f} ns"
          f"   (平均超量时延 {_tau_mean - delays_ns.min():.1f} ns)")

    def circular_spread(ang_deg, w):
        """3GPP TR 38.901 Annex A 的角度扩展定义。

        方位角是圆周量,max-min 在路径绕满一圈时恒等于 360°,毫无信息
        (本场景开漫散射后正是如此)。标准定义用一阶圆矩:
            AS = sqrt(-2 ln |sum_n w_n exp(j*phi_n)|)
        它自动处理 ±180° 环绕,且是功率加权的。
        """
        r = np.abs(np.sum(w * np.exp(1j * np.radians(ang_deg))))
        return float(np.degrees(np.sqrt(-2.0 * np.log(max(r, 1e-12)))))

    # ASA/ZSA 取 **UE 侧**:物理下行的接收端是 UE。
    # 卫星侧的展宽约 d/R_proxy,是代理距离的伪影,不可用作 ASD/ZSD。
    asa = circular_spread(phi_t[valid], _w)
    zsa = circular_spread(theta_t[valid], _w)
    print(f"角度扩展 ASA  : {asa:.1f}°  (UE 侧方位,功率加权圆矩)")
    print(f"角度扩展 ZSA  : {zsa:.1f}°  (UE 侧天顶)")
    print(f"  参考:方位 max-min = {phi_t[valid].max()-phi_t[valid].min():.1f}°"
          f" —— 绕满一圈就恒为 360°,勿用")
    print(f"  (卫星侧方位展宽 {phi_r[valid].max()-phi_r[valid].min():.1f}°"
          f" ≈ 代理距离伪影,勿用作 ASD)")

    # ---- 代理距离 -> 真实链路(解析换算)----
    # 只有**绝对**量需要修正;比值类的量代理距离会自动抵消:
    #   不受影响:P_LoS、Clutter loss、K 因子、三段功率比、XPR、σ_SF、
    #             DS(时延中心矩)、ASA/ZSA、以及由它们导出的相关距离
    _dl = excess_loss_db(ELEV_DEG, ALT_KM, PROXY_DIST_KM)
    print("-" * 55)
    print(f"真实链路换算  (h={ALT_KM:.0f} km, 斜距 {slant_range_km(ELEV_DEG, ALT_KM):.0f} km)")
    print(f"  额外自由空间损耗 : {_dl:.2f} dB")
    print(f"  真实路径损耗(总): {-total_gain_db + _dl:.1f} dB"
          f"   (仿真值 {-total_gain_db:.1f} + {_dl:.2f})")
    print(f"  真实 LOS 绝对时延: "
          f"{correct_delay_s(tau_p[valid].min(), ELEV_DEG, ALT_KM, PROXY_DIST_KM)*1e3:.3f} ms")
    print(f"  公共 Doppler     : {doppler_hz(ELEV_DEG, freq_hz, ALT_KM)/1e3:.1f} kHz")
    print(f"  注:超量时延、DS、角度、K 因子等**不需要**修正")

    # 最强路径的角度(最能代表主传播方向)
    k = int(np.argmax(power_per_path[valid]))
    print("-" * 55)
    print("最强路径的角度(按**物理位置**标注,避免与仿真的 Tx/Rx 角色混淆):")
    print(f"  地面 UE 侧  : 方位角 {phi_t[valid][k]:7.2f}°, 仰角 {elev_t[valid][k]:6.2f}°"
          f"  (天顶角 {theta_t[valid][k]:.2f}°)")
    print(f"  卫星侧      : 方位角 {phi_r[valid][k]:7.2f}°, 仰角 {elev_r[valid][k]:6.2f}°"
          f"  (天顶角 {theta_r[valid][k]:.2f}°)")

    # ---- 按机制分解功率(判断漫散射是否主导)----
    _NAME_M = {1: "镜面反射", 2: "漫散射", 4: "折射穿墙", 8: "绕射"}
    inter_all = interactions[:, valid]
    print("机制分解  (条数 / 占总功率):")
    for _b, _nm in _NAME_M.items():
        _m = (inter_all == _b).any(axis=0)
        if _m.sum():
            print(f"  {_nm:<10} {int(_m.sum()):>7} 条   "
                  f"{100 * _p[_m].sum() / _p.sum():5.1f}%")
    n_los = int(np.sum(is_pure_los))
    print(f"传播条件      : {'LOS(存在直射径)' if n_los else 'NLOS(直射被遮挡)'}"
          f"  纯直射径 {n_los} 条")
print("=" * 55)

# ============================================================
# 6) 导出数据
# ============================================================
# (a) 原始信道数据 -> .npz(复数系数 + 时延,供后续处理)
np.savez(os.path.join(OUT_DIR, "cir.npz"),
         a=a, tau=tau, frequency=freq_hz,
         tx_pos=np.array(tx.position), rx_pos=np.array(rx.position),
         # 角度(度):每条路径一组
         theta_t=theta_t, phi_t=phi_t, theta_r=theta_r, phi_r=phi_r,
         valid=valid, interactions=interactions,
         # ---- 代理距离 -> 真实链路所需的全部元数据 ----
         elevation_deg=ELEV_DEG, azimuth_deg=AZIM_DEG,
         proxy_dist_km=PROXY_DIST_KM, alt_km=ALT_KM,
         slant_range_km=slant_range_km(ELEV_DEG, ALT_KM),
         excess_loss_db=excess_loss_db(ELEV_DEG, ALT_KM, PROXY_DIST_KM),
         common_doppler_hz=doppler_hz(ELEV_DEG, freq_hz, ALT_KM),
         correction_note=("绝对增益需减 excess_loss_db;绝对时延需 "
                          "-proxy/c +slant/c。比值类量(K/DS/角度/相关距离)无需修正"))

# (b) 每条路径的增益/时延 -> .csv(可用 Excel 打开)
if num_paths > 0:
    import csv
    with open(os.path.join(OUT_DIR, "paths.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["path_index", "delay_ns", "gain_dB", "amplitude_abs",
                    "AoD_azimuth_deg", "AoD_elevation_deg",
                    "AoA_azimuth_deg", "AoA_elevation_deg", "mechanism"])

        order = np.argsort(delays_ns)          # 按时延从早到晚排序
        amps = np.sqrt(power_per_path[valid])
        inter_v = interactions[:, valid]       # [max_depth, num_valid]
        _NAME = {1: "specular", 2: "diffuse", 4: "refraction", 8: "diffraction"}

        for i, k in enumerate(order):
            seq = [_NAME.get(int(x), str(x)) for x in inter_v[:, k] if int(x) != 0]
            w.writerow([i, f"{delays_ns[k]:.3f}", f"{gains_db[k]:.3f}",
                        f"{amps[k]:.6e}",
                        f"{phi_t[valid][k]:.3f}", f"{elev_t[valid][k]:.3f}",
                        f"{phi_r[valid][k]:.3f}", f"{elev_r[valid][k]:.3f}",
                        "+".join(seq) if seq else "LOS"])
    print(f"已导出: {os.path.join(OUT_DIR, 'paths.csv')}")
print(f"已导出: {os.path.join(OUT_DIR, 'cir.npz')}")

# ============================================================
# 7) 渲染射线图(俯视 + 侧视)
# ============================================================
# ⚠ 渲染代价与**路径数**成正比:Sionna 要为每条路径段生成管状几何,
#   再连同场景三角面一起做路径追踪渲染。开漫散射时动辄数万条路径
#   (实测 NYC 2 GHz:62,871 条路径 ≈ 138,000 根管子),在 4 GB 卡上等于卡死。
#   统计仿真不需要出图,故设阈值保护;要看射线图请用 visualize_rays.py
#   (它关闭漫散射、只留几十条路径,秒出)。
RENDER_MAX_PATHS = 200

if num_paths > RENDER_MAX_PATHS:
    print(f"\n跳过射线渲染:{num_paths} 条路径 > {RENDER_MAX_PATHS} 上限")
    print("  (渲染耗时与路径数成正比,数万条会卡死)")
    print("  要看射线图请运行:  python visualize_rays.py")
else:
    # 相机放在 UE 正上方;高度按场景尺度自适应,避免写死坐标
    ue = np.asarray(tx.position, float).reshape(-1)
    cam = Camera(position=[float(ue[0]), float(ue[1]), float(ue[2]) + 500.0],
                 look_at=[float(ue[0]), float(ue[1]), float(ue[2])])
    scene.render_to_file(camera=cam,
                         filename=os.path.join(OUT_DIR, "paths_topview.png"),
                         paths=paths, resolution=[900, 700], num_samples=128)
    print(f"已导出: {os.path.join(OUT_DIR, 'paths_topview.png')}")

print("\n仿真完成!所有结果在:", OUT_DIR)
