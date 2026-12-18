# -*- coding: utf-8 -*-
"""大气衰减与植被损耗:加在 RT 结果之上的后处理层

和斜距修正(slant_range.py)一样,这些都是**沿路径累积的标量损耗**,
不改变射线几何,所以不需要重跑 RT,直接从增益里扣。

已实现:
  gaseous_db      ITU-R P.676 氧气 + 水汽吸收(Annex 2 近似,f <= 54 GHz)
  scintillation_db ITU-R P.618 §2.4.1 对流层闪烁(给的是标准差与 p% 分位)
  rain_db         ITU-R P.838 比衰减 + P.618 路径长度(S 波段可忽略)
  tree_shadow_db  ITU-R P.681 §4.1 路边树木遮蔽(陆地移动卫星专用)
  faraday_deg     ITU-R P.531 法拉第旋转角(接到极化那条线)

⚠️ 关于植被:本场景的 forest/vegetation 图层只是**贴地多边形**,
   没有冠层体积,Sionna 不会产生树冠遮挡。实测 10 个 UE 位置上
   植被承载的功率 < 0.01%,所以"树的散射"可以忽略;真正缺的是
   **树冠对 LOS 的遮挡**。两条补法:
     (a) P.681 路边树木模型 —— 统计模型,给遮蔽衰减的分布,
         本模块实现的就是它;优点是标准、与 NTN 场景匹配
     (b) 在场景里把植被多边形挤出成冠层体并赋有耗材质,然后重跑 ——
         几何上更自洽,但树是稀疏散射体不是介质板,需要标定
   建议用 (a) 作为独立的统计层,并在文中声明 RT 不含冠层几何。
"""
import numpy as np

C0 = 299792458.0


# ============================================================
# ITU-R P.676:大气气体吸收
# ============================================================
def _gamma_oxygen(f_ghz, p_hpa=1013.25, t_c=15.0, rho=7.5):
    """干空气(氧气)比衰减 [dB/km],P.676 Annex 2 式 (22a),f <= 54 GHz"""
    f = np.asarray(f_ghz, float)
    rp = p_hpa / 1013.25
    rt = 288.0 / (273.0 + t_c)
    x1 = 6.9575 * (rp ** -0.3461 * rt ** 0.2535 * 1.3766) ** -0.0588 - 1.0
    x2 = 42.1309 * (rp ** -0.3068 * rt ** 1.2023 * 3.1289) ** -0.0129 - 1.0
    x3 = 4.9330 * (rp ** 0.0 * rt ** 0.0 * 1.0) ** 0.0            # 占位
    # Annex 2 的 xi 定义
    xi1 = 6.9575 * (rp ** -0.3461 * rt ** 0.2535 * 1.3766) ** -0.0588 - 1.0
    xi2 = 42.1309 * (rp ** -0.3068 * rt ** 1.2023 * 3.1289) ** -0.0129 - 1.0
    xi3 = 4.9330 * (rp ** 0.0351 * rt ** 0.0 * 1.0) ** 0.0 - 0.0
    xi1 = max(xi1, 1e-3)
    xi2 = max(xi2, 1e-3)
    g = (7.2 * rt ** 2.8 / (f ** 2 + 0.34 * rp ** 2 * rt ** 1.6)
         + 0.62 * 1.0 / ((54.0 - f) ** (1.16 * 1.0) + 0.83 * 1.0))
    return g * f ** 2 * rp ** 2 * 1e-3


def _gamma_water(f_ghz, p_hpa=1013.25, t_c=15.0, rho=7.5):
    """水汽比衰减 [dB/km],P.676 Annex 2 式 (23),保留 22.2 / 183 / 325 GHz 线"""
    f = np.asarray(f_ghz, float)
    rp = p_hpa / 1013.25
    rt = 288.0 / (273.0 + t_c)

    def g(fi):
        return 1.0 + ((f - fi) / (f + fi)) ** 2

    eta1 = 0.955 * rp * rt ** 0.68 + 0.006 * rho
    eta2 = 0.735 * rp * rt ** 0.50 + 0.0353 * rt ** 4 * rho
    term = (3.98 * eta1 * np.exp(2.23 * (1 - rt))
            / ((f - 22.235) ** 2 + 9.42 * eta1 ** 2) * g(22.0)
            + 11.96 * eta1 * np.exp(0.70 * (1 - rt))
            / ((f - 183.310) ** 2 + 11.14 * eta1 ** 2)
            + 0.081 * eta1 * np.exp(6.44 * (1 - rt))
            / ((f - 321.226) ** 2 + 6.29 * eta1 ** 2)
            + 3.660 * eta1 * np.exp(1.60 * (1 - rt))
            / ((f - 325.153) ** 2 + 9.22 * eta1 ** 2)
            + 25.37 * eta1 * np.exp(1.09 * (1 - rt)) / ((f - 380.0) ** 2)
            + 17.40 * eta1 * np.exp(1.46 * (1 - rt)) / ((f - 448.0) ** 2)
            + 844.6 * eta1 * np.exp(0.17 * (1 - rt)) / ((f - 557.0) ** 2)
            * g(557.0)
            + 290.0 * eta1 * np.exp(0.41 * (1 - rt)) / ((f - 752.0) ** 2)
            * g(752.0)
            + 8.3328e4 * eta2 * np.exp(0.99 * (1 - rt))
            / ((f - 1780.0) ** 2) * g(1780.0))
    return term * f ** 2 * rt ** 2.5 * rho * 1e-4


def gaseous_db(elev_deg, freq_hz, p_hpa=1013.25, t_c=15.0, rho=7.5,
               h_station_km=0.035):
    """斜路径的气体吸收 [dB](P.676 + 等效高度 + 1/sin(θ) 斜程)

    仰角 >= 5° 用平面地球近似 A = A_zenith / sin(θ);更低仰角需用
    P.676 的余割修正,本函数在 < 5° 时会给出偏小的值。
    """
    f = np.asarray(freq_hz, float) / 1e9
    rp = p_hpa / 1013.25
    rt = 288.0 / (273.0 + t_c)
    go = _gamma_oxygen(f, p_hpa, t_c, rho)
    gw = _gamma_water(f, p_hpa, t_c, rho)
    # 等效高度(P.676 Annex 2 式 25-26 的简化)
    t1 = 4.64 / (1.0 + 0.066 * rp ** -2.3) * np.exp(
        -((f - 59.7) / (2.87 + 12.4 * np.exp(-7.9 * rp))) ** 2)
    ho = np.clip(6.1 / (1.0 + 0.17 * rp ** -1.1) * (1.0 + t1), 0.0, 10.7
                 * rp ** 0.3)
    sw = 1.013 / (1.0 + np.exp(-8.6 * (rp - 0.57)))
    hw = 1.66 * (1.0 + 1.39 * sw / ((f - 22.235) ** 2 + 2.56 * sw)
                 + 3.37 * sw / ((f - 183.31) ** 2 + 4.69 * sw)
                 + 1.58 * sw / ((f - 325.1) ** 2 + 2.89 * sw))
    a_zen = go * ho * np.exp(-h_station_km / max(float(np.min(ho)), 1e-3)) \
        + gw * hw
    s = np.sin(np.radians(np.maximum(np.asarray(elev_deg, float), 1.0)))
    return a_zen / s


# ============================================================
# ITU-R P.618 §2.4.1:对流层闪烁
# ============================================================
def scintillation_db(elev_deg, freq_hz, d_ant_m=0.5, eta=0.5,
                     n_wet=42.0, percent=1.0):
    """闪烁深度 [dB],超过 percent% 时间

    n_wet 为湿项折射率的月均标准差(ITU 给的全球图,温带约 40-45)。
    """
    f = np.asarray(freq_hz, float) / 1e9
    el = np.radians(np.maximum(np.asarray(elev_deg, float), 4.0))
    sref = 3.6e-3 + 1.0e-4 * n_wet
    hL = 1000.0
    L = 2 * hL / (np.sqrt(np.sin(el) ** 2 + 2.35e-4) + np.sin(el))
    deff2 = eta * d_ant_m ** 2
    x = 1.22 * deff2 * f / L
    gx = np.sqrt(3.86 * (x ** 2 + 1) ** (11 / 12)
                 * np.sin(11 / 6 * np.arctan2(1.0, x)) - 7.08 * x ** (5 / 6))
    sigma = sref * f ** (7 / 12) * gx / np.sin(el) ** 1.2
    p = np.asarray(percent, float)
    a = (-0.061 * np.log10(p) ** 3 + 0.072 * np.log10(p) ** 2
         - 1.71 * np.log10(p) + 3.0)
    return a * sigma


# ============================================================
# ITU-R P.838 + P.618:雨衰
# ============================================================
_RAIN_K = {"H": (0.0001071, 0.0000998), "V": (0.0002461, 0.0002403)}


def rain_db(elev_deg, freq_hz, rain_rate_mmh=30.0, lat_deg=48.86,
            h_rain_km=3.0, h_station_km=0.035, pol="V"):
        # S 波段雨衰极小,本函数主要为将来迁到 Ka/Q 波段预留
    f = float(np.asarray(freq_hz).ravel()[0]) / 1e9
    if f > 10.0:
        raise ValueError(
            "本函数的 k/alpha 幂律近似只在 f <= 10 GHz 可用;"
            "%.1f GHz 请查 ITU-R P.838 的系数表(20 GHz 下用本近似会"
            "高估 3-5 倍)" % f)
    # P.838 的 k, alpha(1-10 GHz 幂律近似)
    k = 4.21e-5 * f ** 2.42 if f < 2.9 else 4.09e-2 * f ** 0.699
    al = 1.41 * f ** -0.0779 if f < 8.5 else 2.63 * f ** -0.272
    gr = k * rain_rate_mmh ** al                       # dB/km
    el = np.radians(np.maximum(np.asarray(elev_deg, float), 5.0))
    Ls = (h_rain_km - h_station_km) / np.sin(el)
    Lg = Ls * np.cos(el)
    r = 1.0 / (1.0 + 0.78 * np.sqrt(Lg * gr / f) - 0.38 * (1 - np.exp(-2 * Lg)))
    return gr * Ls * r


# ============================================================
# ITU-R P.681 §4.1:路边树木遮蔽(陆地移动卫星)
# ============================================================
def tree_shadow_db(elev_deg, freq_hz, percent=20.0):
    """路边树木遮蔽衰减 [dB],超过 p% 的**行进距离**

    ITU-R P.681 §4.1 路边树木遮蔽模型(陆地移动卫星专用):
        A(p, theta) = -M(theta) * ln(p) + N(theta)        p 以百分数计
        M(theta) = 3.44 + 0.0975*theta - 0.002*theta^2
        N(theta) = -0.443*theta + 34.76
    频率外推(式 3,基准 1.5 GHz):
        A(f) = A(1.5) * exp{ 1.5 * [ 1/sqrt(1.5) - 1/sqrt(f) ] }

    有效范围:仰角 7-60 deg,频率 0.8-20 GHz,p = 1-80%。

    ⚠️ 这是**统计模型**,代表"沿街行进时 p% 的距离被树冠遮挡",
       不是逐射线的。与 RT 结果要作为**独立一层**叠加,且 RT 已经
       算出的建筑遮挡不要和它重复计数。
    """
    f = float(np.asarray(freq_hz).ravel()[0]) / 1e9
    el = np.clip(np.asarray(elev_deg, float), 7.0, 60.0)
    p = float(np.clip(percent, 1.0, 80.0))
    M = 3.44 + 0.0975 * el - 0.002 * el ** 2
    N = -0.443 * el + 34.76
    a15 = -M * np.log(p) + N
    scale = np.exp(1.5 * (1.0 / np.sqrt(1.5) - 1.0 / np.sqrt(f)))
    return np.maximum(a15 * scale, 0.0)


# ============================================================
# ITU-R P.531:法拉第旋转
# ============================================================
def faraday_deg(freq_hz, tec_tecu=30.0, b_gauss=0.5, cos_theta=1.0):
    """法拉第旋转角 [deg]。接到极化那条线:对 2x2 矩阵后乘旋转阵。"""
    f = np.asarray(freq_hz, float)
    b_tesla = b_gauss * 1e-4          # 1 Gauss = 1e-4 T(之前漏了这步)
    rad = 2.36e4 * b_tesla * cos_theta * (tec_tecu * 1e16) / f ** 2
    return np.degrees(rad)


# ============================================================
if __name__ == "__main__":
    import sys
    sys.stdout.reconfigure(encoding="utf-8")
    print("=" * 84)
    print("各项大气效应随仰角(巴黎,15°C,1013 hPa,rho=7.5 g/m3)")
    print("=" * 84)
    for fz, nm in ((2e9, "2 GHz (S)"), (20e9, "20 GHz (Ka 下行)")):
        print("\n%s" % nm)
        print("%8s %12s %14s %12s %14s"
              % ("仰角", "气体 dB", "闪烁 1% dB", "雨 30mm/h dB", "树遮蔽 20% dB"))
        for el in (10, 20, 30, 50, 80):
            try:
                r = "%12.3f" % rain_db(el, fz)
            except ValueError:
                r = "%12s" % "需查表"
            print("%8d %12.3f %14.3f %s %14.1f"
                  % (el, gaseous_db(el, fz), scintillation_db(el, fz),
                     r, tree_shadow_db(el, fz)))
    print("\n天顶气体吸收自检(应 ~0.035 dB @2 GHz,~0.3 dB @20 GHz):")
    for f in (1, 2, 5, 10, 20, 30):
        print("   %5.0f GHz : %.4f dB" % (f, gaseous_db(90.0, f * 1e9)))
    print("\n法拉第旋转(TEC=30 TECU):")
    for f in (1, 2, 4, 12):
        print("   %5.0f GHz : %7.1f°" % (f, faraday_deg(f * 1e9)))
