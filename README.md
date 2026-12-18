# 巴黎密集城区 LEO-NTN 信道表征(Sionna RT)

EuCAP 2027 论文项目。用 Sionna RT 2.1 对巴黎 8 区(Paris1 场景,lat 48.855–48.873,lon 2.310–2.338)做 2 GHz 下行 LEO-NTN 射线追踪,与 3GPP TR 38.811(dense urban,S 波段)以及 TR 38.901 对比。

研究的量:
- LOS 概率
- 大尺度参数(LSP):DS、ASA、ZSA、SF / CL、XPR
- LSP 的空间相关距离
- 卫星过境时的 Doppler 和稳态时间
- 簇数
- 圆极化到线极化的失配

## 从哪里开始看

| 想了解 | 看这里 |
|---|---|
| 每个脚本做什么、输入输出、状态 | [SCRIPTS_INDEX.md](SCRIPTS_INDEX.md);每个脚本文件头也有【项目索引】 |
| 结论、哪些可信、哪些已撤回 | [paper_draft_notes.md](paper_draft_notes.md) |
| 每张图、每个数字由哪个脚本产生 | [provenance.md](provenance.md) |
| 仿真踩过的坑与解决方法 | [PITFALLS.md](PITFALLS.md) |
| 物理量定义与标准出处(带页码) | [definitions_and_references.md](definitions_and_references.md) |
| 研究方案与设计理由 | [整体研究方案_相关距离-Doppler-极化.md](整体研究方案_相关距离-Doppler-极化.md)、[LSP_decorrelation_distance_仿真方案.md](LSP_decorrelation_distance_仿真方案.md) |
| 专题说明 | `Doppler_研究要点.md`、`3GPP_TR38901_Correlation_Distance_Estimation.md`、`Unrealistically_Small_LSP_Correlation_Distances_Sionna_RT.md` |
| 讨论记录 | `discussion_20261124.md` 等 |

## 运行环境

- Python:`D:\Anaconda\envs\sionna\python.exe`(conda 环境 `sionna`,Sionna RT 2.1.0)。命令行里直接打 `python` 会调到 Windows 应用商店的占位程序,不要用。
- **必须设置 `OPTIX_CACHE_MAXSIZE=0`。** 本机驱动 596.08 的 OptiX 缓存有 bug,不设会崩溃。大部分脚本已在开头自动设置。
- GPU:RTX 3050 Laptop,4 GB 显存。高仰角、2e6 采样时显存已经偏紧。
- Blender:`E:\Blender\blender.exe`,加 Blosm 插件,用于从 OSM 生成场景。`dump_blosm.py` 和两个 `blender_*.py` 要在 Blender 里运行。

## 目录结构

| 目录 | 内容 |
|---|---|
| 根目录 `*.py` | 主流程与分析脚本(见 SCRIPTS_INDEX.md) |
| `xml/` | Sionna 场景:`Paris1/`(论文用)、`Paris1_bdtopo/`(S1:BD TOPO 重建建筑,`bdtopo_buildings.py`)、`Paris1_bdtopo_s2/`(S2:S1 + LiDAR 屋顶,`bdtopo_roofs_lidar.py`)、`Paris/`、`NYC/`、`Beijing/`、`_rough/`(立面粗糙度测试) |
| `osm/` | 源 OSM 数据;`map_10.osm` 对应 Paris1 |
| `results/` | 仿真结果(约 0.9 GB),见下表 |
| `scene_audit/` | 场景精度审计:OSM 高度来源、Blosm 默认值、与 BD TOPO 对比;以及地球自转核查 |
| `vegetation/` | 树木数据获取与植被预评估 |
| `bdtopo/` | IGN BD TOPO 建筑(Paris1 范围,4,233 栋) |
| `trees/` | 巴黎官方树木清单(Paris1 范围,6,389 棵) |
| `lidar/` | IGN LiDAR HD:`mnh/` 9 块 0.5 m MNH(覆盖 Paris1,`scene_audit/lidar_fetch_mnh.py`)、瓦片元数据、插值填补区掩膜 |
| `_backup_before_comments_20261120/` | 2026-11-20 加注释前的脚本备份,确认无误后可删 |
| `_poltest/` | 极化验证的临时场景 |

`results/` 里的主要结果:

| 子目录 | 来源 | 内容 |
|---|---|---|
| `elev_sweep/` | `run_elev_sweep.py` | 仰角扫描:2 区 x 1500 点 x 8 个仰角 |
| `axis_b2/` | `run_axis_b_v2.py` | 轴 B:15 个 UE x 281 个快照的过境 |
| `axis_c/` | `run_axis_c.py` | 轴 C:4 个方位 x 4 个仰角 |
| `axis_a2d/` | `run_axis_a_2d.py` | 轴 A 二维全网格(诊断用) |
| `horizon/` | `horizon_los.py`、`bdtopo_compare.py` | 几何 LOS 与 BD TOPO 对比 |
| `bdtopo_scene/` | `bdtopo_buildings.py` | BD TOPO 重建场景的逐栋高度与来源、UE 室内外复核 |
| `street_width/` | `scene_audit/street_width.py` | 街宽、验证点峡谷宽、假想 mansard 的 LOS 翻转上界 |
| `lidar_mnh/` | `scene_audit/lidar_mnh_check.py` | LiDAR MNH 试读:对齐、禁拍区、屋顶剖面 |
| `lidar_roof_los/` | `scene_audit/lidar_roof_los.py` | 实测屋顶对 LOS 的影响(二维地平线,固定点集) |
| `validation/` | `validation.py` | 场景版本(S0、S1…)在固定点集上的验证仿真与对比报告 |
| `path_dump/` | `dump_paths_b.py`、`compare_clustering.py` | 逐路径数据与三种聚类算法对比 |
| `vegetation/` | `vegetation/` 下的脚本 | 树冠遮挡评估 |
| `figures/` | `make_figures.py` | 出图缓存 `_cache.npz` |
| `axis_a/`、`axis_b/` | 早期版本 | 一维轨迹、未开绕射的轴 B;部分图和 UE 位置仍引用 |

## 主流程

```
1. 场景    Blender + Blosm 导出 -> clean_scene_city.py Paris1 -> verify_scene.py
2. 仿真    run_elev_sweep.py   固定方位,8 个仰角 x 3000 个位置   (LSP、LOS 概率、相关距离)
           run_axis_b_v2.py    固定 UE,沿真实过境 281 个仰角      (Doppler、稳态时间、簇)
           run_axis_c.py       固定仰角,4 个方位                  (方位依赖)
           horizon_los.py      纯几何 LOS,1° 分辨率               (LOS 概率曲面)
3. 分析    analyze_elev_sweep.py / report_dcorr_final.py / analyze_axis_b_v2.py /
           analyze_axis_c.py / compare_vs_38811.py ...
4. 出图    make_figures.py(计算并缓存) -> gen_matlab.py(生成 MATLAB 脚本)
           -> E:\OneDrive - UGent\my papers\NTN_EuCAP_2027\scripts\fig01-fig28.m
```

固定设置:
- 2 GHz,UE 高 1.5 m。
- 互易设置:UE 作发射机,代理卫星作接收机,放在 20 km 处。所以 `theta_t` / `phi_t` 是下行到达角。
- `max_depth` 4,采样 2e6,`diffraction` 与 `edge_diffraction` 都开。
- 6 类 ITU 材质,散射系数 S = 0.3,交叉极化系数 Kx = 0.1,立面 0.5 m 厚。
- 轨道:名义高度 600 km(SGP4 实际约 593–594 km),倾角 53°,近天顶过境。

## 规模

- 进入论文的数据:3,014 个 UE 位置,约 107,100 次求解。
- 两个测量区各 400 x 400 m,相距 1,306 m。
- 单次求解约 0.25–0.4 s,其中约 0.25 s 是固定开销。一轮仰角扫描(24,000 次)约 2 小时。

## 已知问题(细节见 SCRIPTS_INDEX.md 末尾)

1. `fast_solver.py` 的材质查表 bug 已修,但修复前存盘的 `mat_asphalt` 全部无效(约 99%,真实约 5%)。fig21_material 的沥青曲线不可用。
2. `scene_audit/city_plos.py` 的四城市 LOS 概率有 bug,不可引用。
3. CL 绝对值比 38.811 低 13–17 dB,只报趋势,不报绝对值。
4. 簇数对聚类算法敏感(三种算法差约 146%),只作方法学讨论。
5. 场景几何:39% 的建筑高度是 Blosm 默认值,mansard 屋顶缺失,材质是 6 类通用 ITU 材质,没有树木和车辆。与 BD TOPO 的对比见 `scene_audit/bdtopo_compare.py`。
6. 两个测量区都是窄街密排街坊;树密、街宽的区域 10° 时 LOS 概率可达 43%(现有两区只有 7–9%),代表性有待补充。
