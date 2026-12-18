# -*- coding: utf-8 -*-
"""
为 Sionna RT 增加圆极化(RHCP / LHCP)支持

背景:Sionna 内置的 polarization 只有 ['V','H','VH','cross'],它们都是
**线极化**——register_polarization() 只接受"倾斜角",本质是把垂直极化方向图
在空间里旋转一个角度,无法产生圆极化。

圆极化的本质是两个正交分量之间相差 90° **相位**:
    RHCP: (C_θ, C_φ) = (1, -j)/√2 · Ṽ(θ,φ)
    LHCP: (C_θ, C_φ) = (1, +j)/√2 · Ṽ(θ,φ)
其中 Ṽ 是基础的垂直极化方向图(iso / dipole / tr38901 ...)。
功率守恒:|C_θ|² + |C_φ|² = |Ṽ|²,所以增益与原方向图一致。

⚠ 重要:接收端要加 side="rx"
Sionna 在"到达方向"的局部坐标系里直接使用接收方向图,**不做共轭**,而该坐标系
相对发射端是镜像的(φ̂ 反向)。镜像会把圆极化的旋向翻转——这正是"从背面看圆极化
会变成反旋"的物理体现。因此若两端都写 "RHCP",算出来反而是正交(零功率)。
加上 side="rx" 后模块会自动吸收这个坐标约定,让你在两端都填**物理真实旋向**。

用法:
    import circular_polarization          # 导入即完成注册

    # 一条共极化的 RHCP → RHCP 链路(如 GPS:卫星右旋发,接收机右旋收)
    scene.tx_array = PlanarArray(num_rows=1, num_cols=1,
                                 pattern="tr38901_cp", polarization="RHCP")
    scene.rx_array = PlanarArray(num_rows=1, num_cols=1,
                                 pattern="iso_cp", polarization="RHCP", side="rx")

可用 pattern 名: iso_cp, dipole_cp, hw_dipole_cp, tr38901_cp
可用 polarization: "RHCP"(右旋) / "LHCP"(左旋) / "RL"(双端口,右旋+左旋)
可用 side       : "tx"(默认,发射端) / "rx"(接收端)


【项目索引】
  所属    8. 极化(给 Sionna RT 增加圆极化天线方向图,工具模块)
  论文    圆极化与 CP -> LP 失配一节的实现基础
  输入    无
  输出    注册后可在 PlanarArray(pattern=..., polarization="RHCP"/"LHCP"/"RL") 中使用
  依赖    sionna.rt(AntennaPattern 与方向图注册接口)
  被调用  compare_polarization.py、rt_simulation.py
  注意    Sionna 没有内置圆极化。接收端必须用 side="rx":RHCP 在发射和接收两端的
          复数组合是共轭关系,接收端若按发射端构造,同旋向反而会正交
  状态    可用
"""
import math
import drjit as dr
import mitsuba as mi

from sionna.rt.antenna_pattern import (
    AntennaPattern, register_antenna_pattern,
    v_iso_pattern, v_dipole_pattern, v_hw_dipole_pattern, v_tr38901_pattern,
)

# 旋向符号:C_φ = h·j·C_θ。h=-1 → 右旋(RHCP),h=+1 → 左旋(LHCP)
_HANDEDNESS = {"RHCP": -1.0, "LHCP": +1.0}
_INV_SQRT2 = 1.0 / math.sqrt(2.0)


class CircularAntennaPattern(AntennaPattern):
    """把垂直极化方向图转换成圆极化方向图

    :param v_pattern: 基础垂直极化方向图函数 f(theta, phi) -> mi.Complex2f
    :param polarization: "RHCP" / "LHCP" / "RL"(双端口)
    :param side: "tx"(发射端)或 "rx"(接收端)。接收端坐标系镜像会翻转旋向,
        填 "rx" 可自动补偿,使两端都能按物理真实旋向填写。
    """

    def __init__(self, *, v_pattern, polarization: str = "RHCP",
                 side: str = "tx"):
        super().__init__()
        pol = str(polarization).upper()
        if pol == "RL":                       # 双极化:两个端口分别右旋、左旋
            signs = [_HANDEDNESS["RHCP"], _HANDEDNESS["LHCP"]]
        elif pol in _HANDEDNESS:
            signs = [_HANDEDNESS[pol]]
        else:
            raise ValueError(
                f"未知的圆极化类型 '{polarization}',可选:RHCP / LHCP / RL")

        side = str(side).lower()
        if side not in ("tx", "rx"):
            raise ValueError(f"side 必须是 'tx' 或 'rx',收到 '{side}'")
        mirror = -1.0 if side == "rx" else 1.0   # 接收端坐标系镜像补偿
        signs = [h * mirror for h in signs]

        patterns = []
        for h in signs:
            def make_closure(h):
                def f(theta, phi):
                    c = v_pattern(theta, phi)            # 基础方向图(复幅度)
                    j = mi.Complex2f(0.0, 1.0)
                    c_theta = c * _INV_SQRT2             # θ 分量
                    c_phi = c * j * (h * _INV_SQRT2)     # φ 分量,相位差 ±90°
                    return c_theta, c_phi
                return f
            patterns.append(make_closure(h))
        self.patterns = patterns


def _make_factory(v_pattern):
    """生成一个注册用的工厂函数"""
    def factory(*, polarization: str = "RHCP", side: str = "tx", **kwargs):
        return CircularAntennaPattern(v_pattern=v_pattern,
                                      polarization=polarization, side=side)
    return factory


# ---- 注册圆极化版本的各种方向图 ----
register_antenna_pattern("iso_cp",       _make_factory(v_iso_pattern))
register_antenna_pattern("dipole_cp",    _make_factory(v_dipole_pattern))
register_antenna_pattern("hw_dipole_cp", _make_factory(v_hw_dipole_pattern))
register_antenna_pattern("tr38901_cp",   _make_factory(v_tr38901_pattern))
