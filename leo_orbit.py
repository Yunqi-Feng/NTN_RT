# -*- coding: utf-8 -*-
"""轴 B 的轨道几何引擎:用 sgp4init 自构造过境巴黎的 LEO

为什么自构造而非用真实 TLE:
  * 仰角覆盖完全可控 —— 可以精确命中想要的 θ_max
  * 可复现 —— 不依赖某个历元的根数,也不受 Starlink 频繁机动影响
  * 真实卫星更适合"展示实际场景表现",自构造更适合参数扫描

★ 轴 B 必须用**近天顶过境**,采样到 80° 截止 —— 这与早期判断相反。

  轴 B 的定义是"固定方位角、只变仰角",判据就是扫仰角时方位角跟着
  变了多少。实测(10°→65° 采样区间内的方位角总变化):

      θ_max = 90°  ->  0.7°     ← 几乎恒定
      θ_max = 85°  ->  8.6°
      θ_max = 80°  ->  20.0°
      θ_max = 70°  ->  46.6°    ← 两轴完全混在一起

  原因:星下点轨迹正好经过 UE 时,卫星沿**过天顶的大圆**运动,整个
  上升支方位角保持不变,180° 翻转全部集中在天顶那一瞬。偏置轨道则
  在天空中划一道弧,方位角持续改变。

  天顶附近的方位角奇异(88°-90° 内方位角扫过 180°)确实存在,但
  **采样在 80° 截止就完全避开了**,不需要为它牺牲整条轨道的纯度。

  轴 C(固定仰角、变方位角)不需要真实轨道 —— 代理卫星本来就是
  几何参数,直接合成扫方位角即可。只有轴 B 需要轨道,因为要 v_sat。

⚠️ 方位角有三套约定,混用会让轴 C 的全部结论错位:
     罗盘 / skyfield altaz : 正北起,顺时针
     ENU / 场景 x-y        : 正东(+x)起,逆时针
     Sionna phi_t/phi_r    : +x 起,逆时针,范围 -180~180
   转换见 compass_to_scene()。

本模块输出的每个快照字典可直接喂给 snapshot_pipeline.Snapshotter。


【项目索引】
  所属    3. 轨道与 Doppler(轴 B 的轨道几何引擎)
  论文    fig01_pass_elevation、fig02_pass_rate、fig03_pass_slant 的过境几何;
          Doppler 一节的轨道参数(名义 600 km、倾角 53°、WGS72、SGP4)
  输入    无数据文件
  输出    函数返回值;直接运行时打印 7 项自检
  依赖    sgp4、skyfield
  被调用  run_axis_b_v2.py、dump_paths_b.py、scene_audit/earth_rot.py
  要点    * 过境时刻 t_pass 可任取:RAAN 由该时刻的 GMST 反推,过境相对地面的
            几何与日期无关;历元设为 t_pass,SGP4 外推误差最小
          * axis_b_pass() 实测 θ_max = 89.99°;10° -> 80° 上升支方位漂移 0.81°,
            共 281 个快照,历时 251.9 s
          * SGP4 把 n 当作 Kozai 平均运动,实际高度约 593-594 km,不是 600 km
          * state_at() 的速度是相对**自转地面**的,因此 LOS Doppler 比 38.811
            (忽略地球自转)低约 4%,见 scene_audit/earth_rot.py
  状态    在用
"""
import sys
import numpy as np
from sgp4.api import Satrec, WGS72
from skyfield.api import load, EarthSatellite, wgs84

# ---- 场景与 UE ----
# Paris1 场景原点对应 48.8636 N, 2.3239 E(由 verify_scene 的地理溯源给出)
SCENE_ORIGIN_LAT, SCENE_ORIGIN_LON = 48.8636, 2.3239
UE_SCENE_XY = (-380.0, -600.0)          # UE 在场景 ENU 中的位置
UE_ALT_M = 35.0                         # 巴黎平均海拔

# ---- 轨道 ----
ALT_KM = 600.0
INC_DEG = 53.0
MU, RE_WGS72 = 398600.8, 6378.135       # WGS72 [km^3/s^2, km]
C0 = 299792458.0

ts = load.timescale()


def scene_xy_to_latlon(x, y):
    """场景 ENU 偏移 -> 大地坐标(小范围平面近似,2 km 内误差 < 1 m)"""
    dlat = y / 111320.0
    dlon = x / (111320.0 * np.cos(np.radians(SCENE_ORIGIN_LAT)))
    return SCENE_ORIGIN_LAT + dlat, SCENE_ORIGIN_LON + dlon


UE_LAT, UE_LON = scene_xy_to_latlon(*UE_SCENE_XY)
SITE = wgs84.latlon(UE_LAT, UE_LON, elevation_m=UE_ALT_M)


def compass_to_scene(az_compass_deg):
    """罗盘方位角(北起顺时针) -> 场景方位角(+x=东起逆时针, -180~180)"""
    return (90.0 - np.asarray(az_compass_deg, float) + 180.0) % 360.0 - 180.0


def make_satellite(t_pass, alt_km=ALT_KM, inc_deg=INC_DEG,
                   raan_offset_deg=0.0, ascending=True):
    """构造一颗在 t_pass 时刻经过 UE 上空附近的 LEO

    两个关键角度:
      平近点角  圆轨道 sin φ = sin i · sin u  ->  u = arcsin(sin φ / sin i)
      升交点赤经 令卫星赤经等于 UE 在该时刻的赤经:
                Ω = GMST + λ - atan2(cos i · sin u, cos u)
    raan_offset_deg 让星下点轨迹偏离 UE,用来控制 θ_max。
    """
    inc = np.radians(inc_deg)
    lat, lon = np.radians(UE_LAT), np.radians(UE_LON)
    n = np.sqrt(MU / (RE_WGS72 + alt_km) ** 3) * 60.0      # rad/min
    u = np.arcsin(np.sin(lat) / np.sin(inc))
    if not ascending:
        u = np.pi - u
    raan = (np.radians(t_pass.gmst * 15.0) + lon
            - np.arctan2(np.cos(inc) * np.sin(u), np.cos(u))
            + np.radians(raan_offset_deg)) % (2 * np.pi)

    s = Satrec()
    s.sgp4init(WGS72, 'i', 99999, t_pass.ut1 - 2433281.5,
               0.0, 0.0, 0.0, 1e-4, 0.0, inc, u, n, raan)
    return EarthSatellite.from_satrec(s, ts)


def pass_max_elev(sat, t_center, half_window_days=0.02, el_min=10.0):
    """返回该过境的最大仰角与最高点时刻;找不到返回 (None, None)"""
    t, ev = sat.find_events(SITE, t_center - half_window_days,
                            t_center + half_window_days,
                            altitude_degrees=el_min)
    best = (None, None)
    for ti, e in zip(t, ev):
        if e == 1:                                    # 最高点
            el = (sat - SITE).at(ti).altaz()[0].degrees
            if best[0] is None or el > best[0]:
                best = (float(el), ti)
    return best


def find_pass(target_max_elev, t_pass, ascending=True,
              offs=None, verbose=True):
    """数值扫描 raan 偏移,命中目标 θ_max"""
    if offs is None:
        offs = np.concatenate([np.arange(0.0, 15.01, 0.5),
                               -np.arange(0.5, 15.01, 0.5)])
    rows = []
    for off in offs:
        sat = make_satellite(t_pass, raan_offset_deg=float(off),
                             ascending=ascending)
        el, ti = pass_max_elev(sat, t_pass)
        if el is not None:
            rows.append((abs(el - target_max_elev), float(off), el, ti))
    if not rows:
        raise RuntimeError("未找到任何过境,扩大 raan 扫描范围或窗口")
    rows.sort()
    _, off, el, ti = rows[0]
    if verbose:
        print("  raan 偏移 %+.2f° -> θ_max = %.2f°(目标 %.0f°),最高点 %s"
              % (off, el, target_max_elev, ti.utc_strftime("%Y-%m-%d %H:%M:%S")))
    return make_satellite(t_pass, raan_offset_deg=off,
                          ascending=ascending), el, ti


def state_at(sat, t):
    """返回该时刻的几何量,全部在 **UE 的 ENU 系**里"""
    diff = (sat - SITE).at(t)
    alt, az, dist = diff.altaz()
    # ENU 方向:skyfield 的 altaz 是罗盘约定
    el_r, az_c = np.radians(alt.degrees), np.radians(az.degrees)
    # 卫星相对 UE 的 ENU 位置
    r_enu = dist.m * np.array([np.cos(el_r) * np.sin(az_c),     # East
                               np.cos(el_r) * np.cos(az_c),     # North
                               np.sin(el_r)])                   # Up
    # 速度:对 ENU 位置做中心差分(避开 skyfield 各版本速度 API 差异)
    dt = 0.5                                                     # s
    def _enu(tt):
        d = (sat - SITE).at(tt)
        a2, z2, r2 = d.altaz()
        e2, c2 = np.radians(a2.degrees), np.radians(z2.degrees)
        return r2.m * np.array([np.cos(e2) * np.sin(c2),
                                np.cos(e2) * np.cos(c2),
                                np.sin(e2)])
    v_enu = (_enu(ts.tt_jd(t.tt + dt / 86400.0))
             - _enu(ts.tt_jd(t.tt - dt / 86400.0))) / (2 * dt)
    return dict(elev_deg=float(alt.degrees),
                azim_compass_deg=float(az.degrees),
                azim_scene_deg=float(compass_to_scene(az.degrees)),
                slant_m=float(dist.m), r_enu=r_enu, v_enu=v_enu)


def axis_b_pass(t_pass=None, ascending=True, verbose=True):
    """轴 B 的标准过境:近天顶,方位角在 10°-80° 区间内漂移 < 1°"""
    if t_pass is None:
        t_pass = ts.utc(2026, 10, 12, 12, 0, 0)
    return find_pass(90.0, t_pass, ascending=ascending,
                     offs=np.arange(-2.0, 2.01, 0.25), verbose=verbose)


def sample_pass(sat, t_peak, el_min=10.0, el_max=80.0, d_theta=0.25,
                freq_hz=2e9, branch="rising"):
    """按等仰角步进采样一次过境

    branch: "rising" 取上升支,"setting" 取下降支。两支的方位角不同 ——
            轴 B 应只用一支,否则仰角与方位角混在一起。
    """
    lam = C0 / freq_hz
    # 先在时间上粗扫,建立 t <-> elev 的单调映射
    span = 900.0                                   # ±15 min
    tt = ts.tt_jd(t_peak.tt + np.linspace(-span, span, 4001) / 86400.0)
    el = (sat - SITE).at(tt).altaz()[0].degrees
    i_pk = int(np.argmax(el))
    sl = slice(0, i_pk + 1) if branch == "rising" else slice(i_pk, None)
    e_br, t_br = el[sl], tt.tt[sl]
    if branch != "rising":
        e_br, t_br = e_br[::-1], t_br[::-1]        # 变成递增
    order = np.argsort(e_br)
    e_br, t_br = e_br[order], t_br[order]

    targets = np.arange(el_min, min(el_max, e_br.max()) + 1e-9, d_theta)
    t_s = np.interp(targets, e_br, t_br)

    out = []
    prev = None
    for tgt, tj in zip(targets, t_s):
        t = ts.tt_jd(float(tj))
        st = state_at(sat, t)
        rhat = st["r_enu"] / np.linalg.norm(st["r_enu"])
        rdot = float(rhat @ st["v_enu"])           # 距离变化率 [m/s]
        fd = -rdot / lam * 1.0                     # 远离为负频移
        st.update(t=t, t_utc=t.utc_strftime("%Y-%m-%d %H:%M:%S.%f")[:-3],
                  elev_target_deg=float(tgt), fd_los_hz=fd,
                  range_rate_mps=rdot)
        if prev is not None:
            dt = (t.tt - prev["t"].tt) * 86400.0
            st["dfd_dt_hz_s"] = (fd - prev["fd_los_hz"]) / dt
            st["dtheta_dt_deg_s"] = (st["elev_deg"] - prev["elev_deg"]) / dt
            st["dphi_dt_deg_s"] = (
                ((st["azim_scene_deg"] - prev["azim_scene_deg"] + 180) % 360
                 - 180) / dt)
        else:
            st["dfd_dt_hz_s"] = np.nan
            st["dtheta_dt_deg_s"] = np.nan
            st["dphi_dt_deg_s"] = np.nan
        out.append(st)
        prev = st
    return out


# ================================================================
if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    FREQ = 2e9

    print("=" * 88)
    print("UE: 场景 (%.0f, %.0f) m -> %.5f°N, %.5f°E, 海拔 %.0f m"
          % (*UE_SCENE_XY, UE_LAT, UE_LON, UE_ALT_M))
    print("轨道: h=%.0f km, i=%.0f°, 偏心率 1e-4" % (ALT_KM, INC_DEG))
    print("=" * 88)

    # ---- 方位角约定自检 ----
    print("\n[1] 方位角约定转换自检(罗盘 -> 场景)")
    for c, want in ((0, 90), (90, 0), (180, -90), (270, 180), (45, 45)):
        got = float(compass_to_scene(c))
        ok = abs(((got - want + 180) % 360) - 180) < 1e-9
        print("    罗盘 %3d°(%s) -> 场景 %+7.1f°   期望 %+5.1f  %s"
              % (c, {0: "正北", 90: "正东", 180: "正南",
                     270: "正西", 45: "东北"}[c], got, want,
                 "✅" if ok else "❌"))

    t_pass = ts.utc(2026, 10, 12, 12, 0, 0)

    print("\n[2] 轴 B 主过境:近天顶")
    sat_b, el_max_b, t_pk_b = axis_b_pass(t_pass)

    print("\n[3] 对照:偏置过境(θ_max ≈ 70°)")
    sat_o, el_max_o, t_pk_o = find_pass(70.0, t_pass, ascending=True)

    print("\n[4] 方位角纯度对比 —— 轴 B 的判据是:扫仰角时方位角别跟着变")
    for nm, s, tp in (("近天顶 %.1f°" % el_max_b, sat_b, t_pk_b),
                      ("偏置   %.1f°" % el_max_o, sat_o, t_pk_o)):
        sm = sample_pass(s, tp, el_min=10.0, el_max=65.0, d_theta=0.5,
                         freq_hz=FREQ)
        az = np.degrees(np.unwrap(np.radians(
            [x["azim_scene_deg"] for x in sm])))
        print("    %-14s 10°→65° 方位角 %7.1f° → %7.1f°,总变化 %5.1f°  %s"
              % (nm, az[0], az[-1], az.max() - az.min(),
                 "✅ 可用作轴 B" if az.max() - az.min() < 2
                 else "❌ 两轴混在一起"))

    print("\n[5] 轴 B 采样表(Δθ = 0.25°,10°→80°,仅上升支)")
    snaps = sample_pass(sat_b, t_pk_b, el_min=10.0, el_max=80.0,
                        d_theta=0.25, freq_hz=FREQ)
    print("    共 %d 个快照,时间跨度 %.1f s"
          % (len(snaps),
             (snaps[-1]["t"].tt - snaps[0]["t"].tt) * 86400.0))
    print("\n%9s %9s %11s %10s %11s %11s %10s %10s"
          % ("仰角°", "方位场景°", "斜距km", "超量损耗dB", "f_D kHz",
             "df/dt Hz/s", "dθ/dt°/s", "dφ/dt°/s"))
    proxy_m = 20e3
    for s in snaps[::20]:
        print("%9.2f %9.2f %11.1f %10.2f %11.2f %11.1f %10.3f %10.3f"
              % (s["elev_deg"], s["azim_scene_deg"], s["slant_m"] / 1e3,
                 20 * np.log10(s["slant_m"] / proxy_m),
                 s["fd_los_hz"] / 1e3, s["dfd_dt_hz_s"],
                 s["dtheta_dt_deg_s"], s["dphi_dt_deg_s"]))

    print("\n[6] 与 3GPP TR 38.811 §5.3.4.4 对标 (LEO 600 km @ 2 GHz)")
    fd = np.array([s["fd_los_hz"] for s in snaps])
    rt = np.array([s["dfd_dt_hz_s"] for s in snaps[1:]])
    print("    |f_D| 最大      : %.1f kHz   标准给 ±48 kHz" % (np.abs(fd).max() / 1e3))
    print("    |df_D/dt| 最大  : %.0f Hz/s  标准给 −544 Hz/s(天顶过境)"
          % np.abs(rt).max())
    print("    注:标准值对应天顶过境;本过境 θ_max=%.0f°,rate 应略小" % el_max_b)

    print("\n[7] 自检:ENU 速度推出的 Doppler vs 斜距数值导数")
    bad = 0.0
    for s in snaps[::40]:
        t0 = s["t"]
        d = 0.5
        r1 = (sat_b - SITE).at(ts.tt_jd(t0.tt - d / 86400.0)).altaz()[2].m
        r2 = (sat_b - SITE).at(ts.tt_jd(t0.tt + d / 86400.0)).altaz()[2].m
        rdot_num = (r2 - r1) / (2 * d)
        err = abs(rdot_num - s["range_rate_mps"])
        bad = max(bad, err)
    print("    距离变化率最大偏差 %.4f m/s -> Doppler 偏差 %.3f Hz  %s"
          % (bad, bad / (C0 / FREQ), "✅ 通过" if bad < 0.1 else "❌ 需查"))
