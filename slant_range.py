# -*- coding: utf-8 -*-
"""
斜距修正:把代理距离下的仿真结果换算成真实 LEO 链路值

为什么需要:RT 用固定代理距离(20 km)而非真实斜距,原因是 float32 的 tau
在 2 ms 量级上分辨率只有 0.25 ns ≈ 半个波长,会摧毁相干叠加。代价是绝对
链路预算需要事后补回。

哪些量**不需要**修正(代理距离在定义中自动抵消):
    P_LoS、Clutter loss、K 因子、三段功率比、XPR、σ_SF、
    DS(时延的中心矩)、ASA/ZSA、以及由它们导出的全部相关距离
哪些量**需要**修正:
    绝对路径增益、绝对时延、Doppler

关键点:真实斜距随仰角变化 3.22 倍(10°→90°,h=600 km),
即 10.2 dB —— 它会显著改变"路径增益随仰角"的趋势,
而这一项在仿真结果里是不存在的。

【项目索引】
  所属    2. 求解器与参数标定(代理距离 -> 真实斜距的事后修正,工具模块)
  论文    支撑 "相对量不受代理距离影响、绝对量事后修正" 的说明
  输入    无数据文件;函数输入为仰角
  输出    无;被其他脚本 import
  依赖    numpy
  被调用  axis_b_elevation_sweep.py、rt_simulation.py(均为早期脚本)
  注意    这里用球形地球平均半径 6371 km;leo_orbit.py 用 SGP4 + WGS72,
          实际轨道高度约 593-594 km,两者的斜距略有差别
  状态    可用
"""
import numpy as np

R_E_KM = 6371.0            # 地球平均半径
C0 = 299792458.0
DEFAULT_ALT_KM = 600.0     # 轨道高度
DEFAULT_PROXY_KM = 20.0    # 仿真所用代理距离


def slant_range_km(elev_deg, alt_km=DEFAULT_ALT_KM):
    """UE 到 LEO 卫星的真实斜距 [km]

    d = sqrt((R_E+h)^2 - (R_E cos e)^2) - R_E sin e
    """
    e = np.radians(np.asarray(elev_deg, float))
    return (np.sqrt((R_E_KM + alt_km) ** 2 - (R_E_KM * np.cos(e)) ** 2)
            - R_E_KM * np.sin(e))


def excess_loss_db(elev_deg, alt_km=DEFAULT_ALT_KM, proxy_km=DEFAULT_PROXY_KM):
    """相对代理距离需要**额外补上**的自由空间损耗 [dB](正值)"""
    return 20.0 * np.log10(slant_range_km(elev_deg, alt_km) / proxy_km)


def correct_path_gain_db(pg_db_sim, elev_deg, alt_km=DEFAULT_ALT_KM,
                         proxy_km=DEFAULT_PROXY_KM):
    """仿真路径增益 -> 真实链路路径增益 [dB]"""
    return np.asarray(pg_db_sim, float) - excess_loss_db(elev_deg, alt_km,
                                                         proxy_km)


def correct_delay_s(tau_sim_s, elev_deg, alt_km=DEFAULT_ALT_KM,
                    proxy_km=DEFAULT_PROXY_KM):
    """仿真绝对时延 -> 真实绝对时延 [s](超量时延不受影响,无需修正)"""
    d_real = slant_range_km(elev_deg, alt_km) * 1e3
    return np.asarray(tau_sim_s, float) - proxy_km * 1e3 / C0 + d_real / C0


def doppler_hz(elev_deg, freq_hz, alt_km=DEFAULT_ALT_KM):
    """公共 Doppler 的近似值 [Hz](圆轨道、过天顶理想过境)

    f_d = (v_sat/c)·(R_E/(R_E+h))·cos(elev)·f_c
    注意:该 cos 形式只对过天顶的理想过境严格成立;偏离平面过境须用
    带 cos(gamma) 的形式,严格计算应走 SGP4 并在 ECEF 系下求斜距变化率。
    """
    mu = 3.986004418e14                       # 地球引力常数 [m^3/s^2]
    r = (R_E_KM + alt_km) * 1e3
    v_sat = np.sqrt(mu / r)                   # 圆轨道速度
    return (v_sat / C0) * (R_E_KM * 1e3 / r) * \
        np.cos(np.radians(np.asarray(elev_deg, float))) * freq_hz


if __name__ == "__main__":
    els = np.arange(10, 91, 10.0)
    d = slant_range_km(els)
    dl = excess_loss_db(els)
    print("=" * 72)
    print(f"LEO 斜距修正表  h = {DEFAULT_ALT_KM:.0f} km, "
          f"代理距离 = {DEFAULT_PROXY_KM:.0f} km")
    print("=" * 72)
    print(f"{'仰角':>5}{'斜距km':>10}{'时延ms':>10}{'需补损耗dB':>12}"
          f"{'Doppler@2GHz':>14}{'Doppler@3.5GHz':>16}")
    print("-" * 72)
    for i, e in enumerate(els):
        print(f"{e:>5.0f}{d[i]:>10.0f}{d[i]*1e3/C0*1e3:>10.3f}{dl[i]:>12.2f}"
              f"{doppler_hz(e, 2e9)/1e3:>12.1f} kHz"
              f"{doppler_hz(e, 3.5e9)/1e3:>14.1f} kHz")
    print("-" * 72)
    print(f"10°→90° 斜距比 {d[0]/d[-1]:.2f}，额外损耗差 {dl[0]-dl[-1]:.1f} dB")
    print("\n不受影响的量:P_LoS、Clutter loss、K、三段功率比、XPR、"
          "σ_SF、DS、ASA/ZSA、全部相关距离")
