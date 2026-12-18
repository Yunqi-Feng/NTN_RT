# LEO 轨道、过境与 Ning / Yang 文章讨论要点

> 涉及文献：
> - Ning et al., *Ray-Tracing Channel Modeling for LEO Satellite-to-Ground Communication Systems*, ICCC 2024
> - Yang et al., *A Novel Dynamic Ray-Tracing Channel Model for 6G LEO Satellite-to-Ground Communication Systems*, IEEE TWC 2026

---

## 1. Ning 文章：真实轨道、卫星选择与传输窗口

### 原文那句话的含义
"Doppler 和 RMS DS 基于真实卫星位置和轨迹在传输时间窗口内的不同时刻计算"指的是：卫星位置不是人为设定的静态仰角快照，而是用真实卫星（STARLINK-4105）的 TLE 经 SGP4 外推得到每个时刻的位置和速度，在它经过 Manhattan 上空的整个可见时段内逐时刻做射线追踪。"realistic" 是相对于 Cenni 那种固定仰角（10°、20°……）的静态设置而言。

### 卫星和轨道怎么选
- 文章**没有说明**选择 STARLINK-4105 的理由，只用 STARLINK-5240 检验稳健性；从结果看选的是一次最大仰角 67.51° 的过境。
- 自行选择的流程：确定 UE 位置 → 下载目标星座 TLE/OMM → SGP4 外推若干天找出所有过境 → **按最大仰角挑选过境**（例如接近天顶、中等、低仰角各一次）。
- 关键：一次过境能覆盖的仰角范围由它的最大仰角决定。

### 传输窗口 t_du 由什么决定
t_du 是卫星位于最低仰角门限以上的持续时间，由三类量共同决定：
1. 轨道本身：轨道半径 r、角速度 ω_s、倾角 i；
2. UE 相对星下点轨迹的位置（决定最大仰角 θ_max）；
3. 最低仰角门限 θ_min。

文中式 (9)(10) 来自 Ali 等人 1998 年的圆轨道近似：

$$t_{du}\approx\frac{2}{\omega_s-\omega_E\cos i}\cos^{-1}\frac{\cos\gamma(t_{min})}{\cos\gamma(t_0)}$$

- **文中未写明 θ_min**。用其参数（ω_s = 0.066 rad/min、i = 31°、θ_max = 67.51°、t_du = 12.76 min）反推，θ_min ≈ **0°**，即地平线到地平线。这解释了图 7 两端接收功率降到约 −160 dBm：极低仰角几乎完全被建筑遮挡。
- 实际操作可不用该近似式：直接在 SGP4 输出的仰角序列中找超过门限的时间段（`skyfield` 的 `find_events`），对非圆轨道同样准确。

---

## 2. SGP4

- 全称 Simplified General Perturbations 4，是与 TLE 配套的标准轨道外推算法。
- **输入**：TLE/OMM 中的历元、倾角、升交点赤经、偏心率、近地点幅角、平近点角、平均运动、阻力项 B*。
- **计算**：解开普勒方程，处理长周期和短周期摄动，主要是地球扁率（J2–J4）和大气阻力。
- **输出**：TEME 坐标系下的位置和速度，再转换到 ECI 或 ECEF。
- **Ning 文中的小错误**：称 SGP4 考虑日月引力。实际上日月摄动属于深空版本 SDP4（周期 ≥ 225 min），LEO 使用的 SGP4 不含此项。
- **精度**：历元附近约 1 km，之后每天增加约 1–3 km；对信道仿真足够。

---

## 3. Ning 图 3：轨道与 UE 位置的关系

图 3 是 STARLINK-4105 在 **ECI（惯性系）** 中一整圈的三维轨迹，图中未标出 UE。需结合图 1、图 5 理解：

- **UE 只能看到一小段弧**：轨道周期 2π/0.066 ≈ 95 min，Manhattan 可见的只有约 12.76 min，这段弧即传输窗口。
- **最大仰角由 UE 与星下点轨迹的距离决定**：由式 (9) 反算，θ_max = 67.51° 对应地心角约 1.85°，即 UE 距星下点轨迹约 **200 km**；若轨迹正好经过 UE，最大仰角为 90°。
- **UE 在惯性系中也在运动**：轨道平面在 ECI 中近似固定，地球在下面转动，星下点轨迹每圈西移约 24°。所以 Manhattan 只在部分圈次形成过境，且每次最大仰角不同。

---

## 4. Yang 文章：各个坐标变换的用途

整条变换链的目的是把卫星和 UE 放进 RT 场景所使用的同一个局部笛卡尔坐标系：

| 步骤 | 公式 | 作用 |
|---|---|---|
| LLA → ECEF | 式 (1)–(4) | 经纬高是大地坐标，不能直接算距离和角度；转为地心地固笛卡尔坐标，需考虑椭球扁率 |
| ECEF → ENU | 式 (5) | 以 UE 为原点建立东-北-天局部坐标系，RT 场景（Manhattan 建筑模型）定义于此 |
| ENU 中计算几何量 | 式 (6)–(8) | 求卫星-UE 距离 D_e、方位角、仰角，决定 VTP 朝向（垂直于卫星方向）即平行射线入射方向 |

**与 Ning 的区别**：Ning 走 TEME → ECI（岁差、章动）→ 局部坐标，惯性系中 UE 随地球转动需额外处理；Yang 直接在 ECEF 计算，地球自转已含在坐标系中，更简洁。这与"Doppler 应在地固系中计算"的结论一致。

**阅读时值得注意的三点**：
1. 式 (7) 用 tan⁻¹(y/x) 计算方位角，这是 ENU 中从东向起逆时针的角度，不是罗盘方位角（正北起顺时针）；且应使用 atan2 以避免象限歧义。
2. 式 (20) 时延取 (H_S − H_T + D_G,i)/c，用的是**垂直高度差**而非斜距，仅在天顶方向成立（仰角 15° 时真实斜距约 1700 km 以上）。对 DS 无影响（各径共同偏差），但**绝对时延**有误。
3. Doppler 未使用 ECEF 中的速度矢量，而是用式 (23) 的圆轨道解析近似。

---

## 5. Yang 图 9：轨道是否全部仿真

**没有。** 图 9 只是可视化，显示 STARLINK-4105 多个圈次的完整轨迹（地球自转导致每圈位置不同）。实际参与 RT 计算的只有**对 Manhattan 可见的一次过境**（图 14 时间轴约 0–800 s，图 13 约 2–10 min）。

**仿真步骤**（综合正文与表 III、表 IV）：
1. 从 CelesTrak 获取 STARLINK-4105 和 5240 的轨道参数并外推；
2. 找出在 Manhattan 上空的可见时段；
3. 将该段轨迹离散为 **76 个发射点**（约 800 s 窗口，步长约 10 s）；
4. 每个时刻经 LLA → ECEF → ENU 求卫星方向，在 H_T = 7 km 处设置垂直于该方向的 VTP，从均匀分布的源点发射平行射线；
5. 射线追踪最多 3 阶反射 + 1 阶绕射；
6. 预处理加速：根据仰角所在的"角度弹跳范围"判断路径出现和消失时刻，在路径集合不变时段内用解析外推代替重新追踪（表 IV：最多节省约 73% 时间）。

**与代理距离方案的对照**：VTP 与代理距离方案出发点相同，都是为了在近地区域得到平行入射、避免远距离发射造成射线浪费。区别是 VTP 是平面波源，代理距离仍是点源（拉近后接受轻微波前弯曲）。Sionna 没有内置平面波源，代理距离是最接近的做法；距离可参考 Yang 的 7 km，并用收敛测试确定。

---

## 6. 基本概念

### 星下点与星下点轨迹
- **星下点**：卫星与地心连线和地球表面的交点，即卫星正下方的地面点；在此处看卫星仰角为 90°。
- **星下点轨迹（ground track）**：星下点在地面划出的曲线。
  - 呈蛇形起伏，纬度摆动范围由轨道倾角决定（倾角 31° 时只在南北纬 31° 之间）；
  - 每圈向西平移约 24°（约 95 min 周期内地球转过的角度）。

### 过境（pass）
- 卫星从 UE 的地平线（或最低仰角门限）以上升起，到再次落到门限以下的完整过程；持续时间即传输窗口 t_du。
- **最大仰角取决于 UE 离星下点轨迹多远**：
  - 正好经过 UE：最大仰角 90°，过境最长（550 km、0° 门限约 12–13 min）；
  - 距离越远，最大仰角越低、过境越短；
  - 超出可见圈半径（550 km、10° 门限约 1600 km 量级）则该圈看不到卫星。
- 挑选过境本质上就是挑选需要覆盖的仰角范围。

---

## 7. 轨道数据来源

| 来源 | 特点 | 用途 |
|---|---|---|
| **CelesTrak**（celestrak.org） | 免费、无需注册；按星座分组；另有运营商星历提供的 Supplemental GP（如 Starlink），精度更高 | 首选，Ning 和 Yang 均使用 |
| **Space-Track.org** | 美国太空军官方目录，免费注册；可查**历史根数** | 复现过去日期的过境 |
| **Heavens-Above、N2YO** | 可视化过境时间和最大仰角 | 快速挑选过境，正式计算仍用上两者数据 |

### 2026 年格式变化
- 5 位目录号已于 2026-07-11 用完，新编目对象使用 6 位编号（100000 以上），**无法以 TLE 格式获取**；旧 TLE 格式只保留编号低于 70000 的对象。新发射的 Starlink 卫星属于这种情况。
- 应改用 **OMM 格式**（XML / KVN / JSON / CSV），CelesTrak 自 2020 年起已提供。
- CelesTrak 查询默认格式自 2026-05-09 起变为 CSV，脚本中应显式写 `FORMAT=csv` 或 `FORMAT=tle`。
- 遵守 CelesTrak 使用政策：下载一次存本地，不要在仿真循环中反复请求。

### 读取示例（skyfield + OMM）
```python
import csv
from skyfield.api import load, EarthSatellite

ts = load.timescale()
url = "https://celestrak.org/NORAD/elements/gp.php?GROUP=starlink&FORMAT=csv"
load.download(url, filename="starlink.csv")
with load.open("starlink.csv", mode="r") as f:
    sats = [EarthSatellite.from_omm(ts, row) for row in csv.DictReader(f)]
```

### 研究中的两点建议
1. 可以不用真实卫星，用 `sgp4init` 自定义轨道，使仰角覆盖完全可控（见第 9 节）。
2. 若使用真实卫星，论文中写明目录号、根数历元和数据来源，否则无法复现。

---

## 8. 根数的历元，以及如何挑选过境巴黎的卫星

### 历元（epoch）
- 轨道根数由观测数据拟合得到，对应一个参考时刻，即历元；可理解为"该时刻轨道的快照"，SGP4 由此向前或向后外推。
- 位置：TLE 第一行第 19–32 列（年份 + 年积日小数，如 `26281.50000000` = 2026 年第 281 天 12:00 UTC）；OMM 中为 `EPOCH` 字段（ISO 格式）。
- 离历元越远误差越大（LEO 每天约 1–3 km）；Starlink 等卫星**频繁机动**，机动后旧根数失效。
- 原则：仿真时刻距历元最好不超过一两天；仿真过去日期应从 Space-Track 取当时的历史根数。

### 挑选过境巴黎、仰角覆盖广的卫星
- **原理**：找最大仰角接近 90° 的过境，此时仰角从门限升到天顶再降回门限，覆盖最完整。
- **先按倾角筛选**：巴黎纬度 48.86°N，星下点最高纬度等于倾角，故**倾角须大于约 49°**。Ning 的 31° 倾角卫星永远到不了巴黎上空；Starlink 53°、70°、约 97° 壳层可以。倾角略大于目标纬度（如 53°）时，该纬度附近星下点轨迹较密，高仰角过境更频繁。

```python
from skyfield.api import wgs84

paris = wgs84.latlon(48.8566, 2.3522, elevation_m=35)
t0 = ts.now(); t1 = t0 + 1.0
passes = []
for sat in sats:
    if abs(t0 - sat.epoch) > 2: continue              # 历元超过 2 天跳过
    if sat.model.inclo * 57.2958 < 45: continue       # 倾角太小跳过
    t, ev = sat.find_events(paris, t0, t1, altitude_degrees=10.0)
    for ti, e in zip(t, ev):
        if e == 1:                                    # 过境最高点
            el = (sat - paris).at(ti).altaz()[0].degrees
            passes.append((el, sat.name, ti.utc_iso()))
for p in sorted(passes, reverse=True)[:10]: print(p)
```

### 挑选时的注意点
1. **高仰角段停留时间短**：天顶附近角速度最快，按固定时间步长采样会使高仰角快照很少，应**按仰角步长取快照**。
2. **一次过境只对应一条方位角路径**：方位角相对街道走向是独立变量（Cenni）；巴黎街网有放射状大道和规则街区，应再挑升轨、降轨及不同倾角壳层的几次过境。
3. **自定义轨道更简洁**：若目标是几何可控的参数扫描，用 `sgp4init` 构造过顶轨道更合适；真实卫星更适合展示实际场景表现。

---

## 9. 用 sgp4init 构造过顶巴黎的轨道

### 参数含义

| 参数 | 含义 | 本例取值 |
|---|---|---|
| `whichconst` | 引力常数模型 | `WGS72` |
| `opsmode` | 运行模式 | `'i'`（改进模式） |
| `satnum` | 卫星编号 | 任取，如 99999 |
| `epoch` | 历元，自 1949-12-31 0h UT 起的天数 | 希望过顶的时刻 |
| `bstar`、`ndot`、`nddot` | 阻力项、平均运动变化率 | 0（不考虑衰减） |
| `ecco` | 偏心率 | 1e-4（近圆，避免 0 的奇异） |
| `argpo` | 近地点幅角 | 0 |
| `inclo` | 倾角 | 53° |
| `mo` | 平近点角 | 由巴黎纬度反推 |
| `no_kozai` | 平均运动（rad/min） | 由轨道高度计算 |
| `nodeo` | 升交点赤经 | 由巴黎经度和历元反推 |

### 两个关键角度
1. **平近点角**：圆轨道满足 sin φ = sin i · sin u，令卫星在历元时处于巴黎纬度：
   $$u = \arcsin\frac{\sin\varphi}{\sin i}$$
   53° 倾角时 u ≈ 70.6°；argpo = 0 时令 mo = u（升轨）；mo = π − u 为降轨。
2. **升交点赤经**：令卫星赤经等于巴黎在历元时的赤经（GMST + 经度）：
   $$\Omega = \text{GMST}(t) + \lambda - \operatorname{atan2}(\cos i\,\sin u,\ \cos u)$$
   TEME 与地固系之间正是通过 GMST 旋转联系，因此构造自洽。

### 代码
```python
import numpy as np
from sgp4.api import Satrec, WGS72
from skyfield.api import load, EarthSatellite, wgs84

ts = load.timescale()
mu, Re = 398600.8, 6378.135                     # WGS72 常数 [km^3/s^2, km]
h, inc = 550.0, np.radians(53.0)
lat, lon = np.radians(48.8566), np.radians(2.3522)
t_pass = ts.utc(2026, 10, 10, 12, 0, 0)         # 希望过顶的时刻

n = np.sqrt(mu / (Re + h)**3) * 60              # 平均运动 [rad/min]
u = np.arcsin(np.sin(lat) / np.sin(inc))        # 升轨；降轨改为 np.pi - u
raan = (np.radians(t_pass.gmst * 15) + lon
        - np.arctan2(np.cos(inc) * np.sin(u), np.cos(u))) % (2 * np.pi)

sat = Satrec()
sat.sgp4init(WGS72, 'i', 99999, t_pass.ut1 - 2433281.5,
             0.0, 0.0, 0.0, 1e-4, 0.0, inc, u, n, raan)
leo = EarthSatellite.from_satrec(sat, ts)

paris = wgs84.latlon(48.8566, 2.3522, elevation_m=35)
t, ev = leo.find_events(paris, t_pass - 0.02, t_pass + 0.02, altitude_degrees=10)
for ti, e in zip(t, ev):
    print(ti.utc_iso(), ['升起', '最高点', '降落'][e],
          round((leo - paris).at(ti).altaz()[0].degrees, 2))
```

运行后"最高点"仰角应接近 90°，得到一次约 10 分钟、仰角 10° → 90° → 10° 的过境。

### 为什么不是正好 90°
- 48.8566° 是**大地纬度**，推导用的是**地心纬度**，相差约 0.19°（地面约 20 km）；
- 开普勒平均运动与 SGP4 内部的 Kozai 平均运动略有差别，轨道高度偏差几 km；
- SGP4 在历元时刻也计入短周期摄动。

最大仰角通常为 88°–89°，对信道建模无关紧要。需要更精确时，对 `raan` 做小范围数值扫描；用 `wgs84.height_of(leo.at(t))` 检查实际高度。

### 构造指定最大仰角的过境
错开升交点赤经，使星下点轨迹偏离巴黎。550 km 轨道所需偏移（γ = arccos((R/r)·cos θ_max) − θ_max）：

| 目标最大仰角 | 地心角 | 地面偏移 |
|---|---|---|
| 90° | 0° | 0 km |
| 60° | 约 2.6° | 约 290 km |
| 30° | 约 7.1° | 约 790 km |

实际操作：让 `raan` 加上小量 Δ（0°–15° 扫描），每个 Δ 用 `find_events` 求最大仰角，取最接近目标值者，无需换算 Ω 的解析偏移。
