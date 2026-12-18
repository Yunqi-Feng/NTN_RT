# 脚本索引(按已完成工作分组)

更新:2026-11-20。每个脚本的文件头都有一段【项目索引】,写明所属、输入、输出、依赖、运行方式和状态;这里是汇总。

运行环境:`D:\Anaconda\envs\sionna\python.exe`。需设置 `OPTIX_CACHE_MAXSIZE=0`。

状态标记:✅ 在用或已完成;⏳ 部分完成;🕘 已过时(被取代);❌ 有已知问题,结果不可引用。

## 数据流总览

```
Blender + Blosm 导出 ──> clean_scene_city.py ──> verify_scene.py
                                │
      ┌─────────────────────────┼──────────────────────────┐
      ▼                         ▼                          ▼
 run_elev_sweep.py        run_axis_b_v2.py            run_axis_c.py
 (8 仰角 x 3000 点)        (15 UE x 281 快照)           (4 方位 x 4 仰角)
  FastSolver               Snapshotter + leo_orbit      FastSolver
      │                    + cluster_tracking               │
      ▼                         ▼                          ▼
 analyze_elev_sweep.py    analyze_axis_b_v2.py        analyze_axis_c.py
 horizon_los.py (几何)     dump_paths_b.py ──> compare_clustering.py
      └─────────────┬───────────┘
                    ▼
     make_figures.py(计算 + 缓存)──> gen_matlab.py ──> fig01-fig29 .m
     run_formal_sweep.py ──> analyze_formal_sweep.py ──> formal_figdata.py ──> make_figures / gen_matlab(fig09、fig12–21、fig26、fig27、fig29)
     analyze_k_factor_formal.py + run_rr_azimuths.py ──> analyze_rr_azimuths.py ──> formal_figdata.py(kf_*)──> fig29_kfactor;论文草稿 paper_drafts/kfactor_subsection.tex
```

## 1. 场景构建与核查

| 脚本 | 作用 | 输出 | 状态 |
|---|---|---|---|
| `blender_fix_meshes.py` | 在 Blender 里修退化面、重复顶点、坏法线 | 修改 .blend | ✅ |
| `blender_find_bad_meshes.py` | 在 Blender 里找出并删除导致 "invalid normals" 的物体 | 修改 .blend | ✅ |
| `clean_scene_city.py` | Blosm 导出的 XML -> Sionna 可用场景:实例转网格、材质映射、墙厚、S/Kx、解共面 | `xml/{城市}/{城市}_sionna.xml` | ✅ |
| `clean_scene.py` | 上面那个的早期 NYC 版(没有墙厚) | `xml/NYC/NYC_sionna.xml` | 🕘 |
| `verify_scene.py` | 8 项自动核查:文件、竖直轴、杂物、地理溯源、材质、散射系数、地面覆盖 | 打印 + 俯视渲染图 | ✅ |
| `pick_ue_positions.py` | 为轴 B 选街道峡谷 UE(离楼 6-12 m、室外、互相间隔 220 m) | `ue_positions.txt` | ✅ |
| `diag_density.py` | 比较候选测量区的室外率,避开河道与公园 | 打印 | ✅ |
| `diag_street_orient.py` | 墙面走向直方图 -> 主导街道方向(选轴 C 方位用) | 打印 | ✅ |
| `plot_ue_map.py` | 场景俯视图 + UE 位置 | `results/ue_map.png` | 🕘 只画了早期一维轨迹 |
| `bdtopo_buildings.py` | 用 BD TOPO 轮廓 + 高度重建全部建筑(平顶,相邻楼只生成高差那段墙),非建筑图层沿用 Paris1;附配准检查和 UE 室内外复核 | `xml/Paris1_bdtopo/`、`results/bdtopo_scene/buildings.npz`、`ue_recheck.npz` | ✅ 2026-11-25 新建;尚未用于正式扫描 |
| `bdtopo_roofs_lidar.py` | S2 场景:复制 S1,加檐口以上的 LiDAR 屋顶网格(Δ = MNH 3x3 中值 − h,离立面 2 m 内、爱丽舍宫禁拍区内为 0;1.125 m 网格 + 向量化 RTIN,容差 0.25 m,无裂缝自检)。`--dry --tol --edge --med` 可只统计三角形数 | `xml/Paris1_bdtopo_s2/`、`results/bdtopo_scene/s2_roofs.npz` | ✅ 2026-11-25 生成并过 verify_scene;RT 单次求解 0.36 s(与 S1 相同) |
| `manhattan_scene.py` | 曼哈顿下城场景(osm/osm/map_3.osm,1.19 × 1.28 km):不经 Blosm,直接从 OSM 拉伸 building:part(含 min_height)与 building,相邻 / 叠放块只生成不重合的墙;立面按楼赋材质(2026-12-10 加 --default=brick:规则默认立面改 brick,材质敏感性用):FISP > LPC > OSM 标签 > 规则(≥ 100 m 玻璃,其余混凝土),映射表在脚本头;道路中线条带、植被地被、3 km 地面 | `xml/Manhattan/`、`results/manhattan_scene/{parts.npz,build_log.txt}`、`nyc_data/facade_records.json`(FISP/LPC 查询缓存) | ✅ 2026-12-07:1730 块,墙面积 brick 40% / glass 34% / concrete 22% / metal 4%(铸铁楼:临街墙 metal 4.6 万 m²,侧墙 / 后墙 brick 5.3 万 m²,临街 = 外侧 15 m 内有车行道中线);材质来源 FISP 515、LPC 500、OSM 192、规则 523 块;verify_scene 通过。2026-12-08 加参数 `[osm 场景名]`、FISP/LPC 增量缓存(每批写盘,可断点续查)、多 BIN 取第一个、building=construction 不建(假设);map_11(Blosm 下载,SoHo/唐人街 1985 × 1962 m)→ `xml/Manhattan_map11/`:6143 块,墙 brick 45% / concrete 41% / glass 12% / metal 2%,默认混凝土 3119 块(51%,多为 FISP 不覆盖的 6 层以下矮楼);verify 通过 |
| `scene_audit/manhattan_smoke.py` | 曼哈顿场景冒烟测试:8 个室外 UE × 10/30/60°,耗时与 LSP 量级 | 打印 | ✅ 2026-12-07:0.49 s/次;仅确认能跑;2026-12-08 加场景名参数,Manhattan_map11:0.43 s/次,CL 中位 24.4 / 3.4 / −1.7 dB |
| `manhattan_points.py` | 曼哈顿正式扫描固定点集。2026-12-08 改为按 LCZ 定区（`REGIONS`）：R1 LCZ 1 紧凑高层 (-498,-431)，R2 LCZ 2a (202,-181)，R3 LCZ 2b (-198,519)。2 m 母网格，室外、离墙 ≥ 2 m、不在车道，每区 1500 点（正式扫描用前 1000）；没有离树干规则。`scan` 子命令只作形态参考 | `results/manhattan_formal/{points.npz, points.txt, points_map.png}`；旧的形态法点集改名 `points_morph_superseded_20261208.*` | ✅ 2026-12-08 LCZ 点集已生成（固定） |
| `scene_audit/manhattan_roof_check.py` | 曼哈顿逐楼块屋顶检查（在代表点竖直向下打射线，命中高度对比块高） | `results/manhattan_formal/roof_check.txt` | ✅ 2026-12-08 6143 块全部有屋顶；R1 里的空白是联邦广场、Foley 广场一带的真实开阔地 |
| `scene_audit/region_morphology.py` | 巴黎 S2 与曼哈顿正式扫描区域的同口径形态对比（5 m 楼顶高度图：覆盖率、楼高均值 / 中位 / p90 / 最大、≥30 m 与 ≥60 m 面积占比、σ_h） | `results/manhattan_formal/region_morphology.txt` | ✅ 2026-12-08 |
| `scene_audit/region_plos.py` | 巴黎 S2 与曼哈顿各区的几何 LOS 概率（8 方位 × 10–80°，纯射线）、水平开阔度、天空可见度，每区前 1000 点 | `results/manhattan_formal/region_plos.txt` | ✅ 2026-12-08 曼哈顿 R2 的 LOS 概率 ≈ R1，R3 ≈ 巴黎 R2 |
| `scene_audit/lcz_classify.py` | 按 Stewart & Oke 2012 局地气候区（LCZ，Table 2/3）给巴黎 S2 与曼哈顿中心区 400 × 400 m 滑窗分类：SVF、街谷高宽比、建筑 / 不透水 / 透水比例、粗糙元高度，按与 Table 3 范围的偏离选最匹配的 LCZ | `results/lcz/{lcz_classify.txt, lcz_windows.npz}` | ✅ 2026-12-08 巴黎 R1、R2 = LCZ 2，R3 ≈ LCZ 5；曼哈顿中心区只有 LCZ 1 和 2，现 CI、LR 都属 LCZ 2 |
| `manhattan_formal_sweep.py` | 曼哈顿正式扫描（仿 run_formal_sweep.py）：map_11，关透射，无树，8 方位 × 10–80° + 90°，每区（LCZ 1 / 2a / 2b）1000 点，噪声为 206° 方位种子 43；另存 n_los、K_dual / K_RR / K_RV | `results/manhattan_formal/MH_s*_az*_el*.npz`、`bench.txt`、`stage1.log` | 🟡 2026-12-08 bench：回归核对最大 1.2e-4 dB，0.41–0.56 s/点；2026-12-09 第 1 阶段完成（10/30/50/70°，36 格，13.5 h，无报错）；116° 10° 一格 3000 点全无 LOS（无 k_* 字段，分析里记 NaN）；第 2 阶段 2026-12-10 完成（37 格，14.2 h，无报错）；全仰角分析 results/manhattan_formal/analysis.txt |
| `scene_audit/manhattan_street_axes.py` | 曼哈顿三个 LCZ 区 300 m 内车行道的主走向（段长加权方向直方图，角度约定同 analyze_formal_sweep 的 dir_sums） | `results/manhattan_formal/street_axes.txt` | ✅ 2026-12-09 LCZ1 146°/58°，LCZ2a 66°/154°，LCZ2b 57°/144°；正式分析取 57°/146° |
| `scene_audit/nyc_lidar_tree_check.py` | 纽约 2017 LiDAR 与公园局树点核对(.venv_lidar 运行):每片地面点 → 1 m 地面高,树干 2 m 内未分类点离地 p95 作树顶;Krüger 级数自带经纬度 → UTM 18N(帝国大厦核对 7 m 内) | `results/nyc_lidar/tree_check.{txt,npz}` | ✅ 2026-12-10:现存树 7354 棵全在 16 片内,91.9% 探测到 ≥ 3 m 树冠,p95 高中位 10.4 m(p10 4.8、p90 20.1),胸径 ≥ 8 英寸探测率 ≥ 98.6%、高随胸径单调升;0–4 英寸探测 75%、高 9.0 m(疑混入邻近物或 2017 后新栽) |
| `manhattan_material_test.py` | 曼哈顿立面材质敏感性:无记录楼的'规则默认'立面 concrete → brick(场景 xml/Manhattan_map11_defbrick,由 `manhattan_scene.py map_11.osm Manhattan_map11_defbrick --default=brick` 建,墙三角形总数与基线相同 78384,只有 3119 个默认块换材质),种子 42,方位 71/206°,仰角 10/30/70°,3000 点,与正式扫描 MH 逐点配对;`analyze` 子命令写 compare.txt | `results/manhattan_material/{DB_s42_az*_el*.npz,run.log,compare.txt}` | ✅ 2026-12-10 6 格完成,结果 results/manhattan_material/compare.txt:LCZ2a NLOS CL +0.9–1.0 dB(10–30°)、+0.2(70°),DS/ASA/K 基本不变 |
| `two_city_figdata.py` | 两城合成数据:巴黎 S2(+ S3M2 树冠对照)与曼哈顿 MH,按组(巴黎 R1+R2 / R3,曼哈顿 LCZ1 / 2a / 2b)× 仰角 10–90° 整理 P_LOS、CL/lgDS/lgASA/lgZSA 均值与 σ、NLOS 漫散射占比、d_corr(各城 dcorr_pooled 的有效 1/e 与 CI)、K(曼哈顿 n_los = 1 点;巴黎 R1+R2 路径级)与 38.811 参考 | `results/two_city/{figdata.npz,summary.txt}` | ✅ 2026-12-10 |
| `make_two_city_figs.py` | 两城对比总览 PNG(6 面板:P_LOS、NLOS CL 均值、NLOS CL σ、NLOS lgDS、NLOS CL d_corr 带 CI、LOS K_dual),审阅用;论文版另用 MATLAB | `results/two_city/two_city_overview.png` | ✅ 2026-12-10 |
| `manhattan_cenni.py` | 曼哈顿 map_11 中心区按 Cenni et al. 2026 设定做对照,累积阶梯 BASE → NOREF(关透射)→ MAT(εr 5、σ 0.01、厚 10 m ≈ 半空间)→ SCAT(墙 S 0.4、地面 0.5)→ CENNI(DirectivePattern α_R 2),噪声 = BASE s43;1500 点(离边界 ≥ 300 m、室外、不在车道),6 方位轮流,10/30/50/70/90°;指标 CL、DS、角扩展、K_dual / K_RR / K_RV(卫星 RHCP、UE V) | `results/manhattan_cenni/{points.npz, 配置_s种子_el仰角.npz, compare.txt}` | ✅ 2026-12-08 全量跑完(30 个文件,约 6.5 h);BASE 的透射是空壳楼假象,改以 NOREF(关透射)为曼哈顿基线,compare.txt 里的 '总*' 行为修正后对照 |
| `scene_audit/glass_transmission_check.py` | 逐栋楼核查曼哈顿 BASE 的透射泄漏：对关透射后 CL 涨幅大的 NLOS 点用 BASE 带交互点重解，追踪主透射径的交互序列、超额损耗、楼内线段（是否在楼内、楼内是否有其他面），并按楼汇总 | `results/manhattan_cenni/glass_check.{txt,npz,log}` | ✅ 2026-12-08 证实楼是空壳：尾部点的功率 92–99% 来自穿楼透射，主要穿过 ≥100 m、按高度规则判为玻璃的塔楼 |
| `scene_audit/edge_check.py` | 边缘效应几何检查:视线在场景内未被挡、出建筑外包矩形时仍低于 H_out(场内楼高 p50/p90/p99)的'可能假 LOS'比例,8 方位 × 10–80° | `results/edge_check/{paris,manhattan}.{txt,npz}` | ✅ 2026-12-07:巴黎正式点集全部 0%;曼哈顿全场 10° 有 20–27%(LOS 才 27%),离边界 ≥ 300 m 的中心区 p90 下 10° 2.7%(LOS 3.3%),p99 下 10–30° 3–8%;2026-12-08 manhattan_map11:中心区(≥ 300 m,1310 点)p50/p90 下全部 0%,p99(180 m)下 10° 4.3%(LOS 9.3%)、20° 2.7%、≥ 30° 0%;H_out 取自场内,西南方向场外是世贸 / 金融区,更高 |
| `scene_audit/edge_check_real.py` | 边缘效应直接检查:用大范围 OSM(约 5 × 5 km,`manhattan_scene.py <osm> Manhattan_big --nomat --origin=40.719515,-73.999531` 建的纯几何场景)的真实场外建筑,数 map_11 场景里'场内未挡、场外真楼挡住'的假 LOS,8 方位 × 10–80°,分中心区 / 全部 | `results/edge_check/manhattan_map11_real.{txt,npz}` | ✅ 2026-12-08:B = map_12.osm(Blosm,40.6947–40.7421,−74.0300…−73.9799,东边比计划少约 850 m)18542 块、最高 541 m;中心区(≥ 300 m)假 LOS 10° 0.10%(最大 0.31%,方位 206/251 指向世贸)、20–40° ≤ 0.04%、≥ 50° 0,对照 LOS 9.3–93.8%;全部点 10° 2.9%。164 个'B 里在楼内'的点和 1–4% 的'场内不一致'都在 A 外包矩形边缘 0–89 m 的条带(map_11 只含跨 bbox 的楼,bbox 外整栋缺),中心区不一致 ≤ 0.12%。结论:中心区 10–80° 都可用,edge_check 的 p99 假设(10° 4.3%)偏悲观 |
| `scene_audit/scatter_dcorr_scheme1.py` | 散射模型敏感性(基线 / D4S02 / D3S04,validation 4500 点,单方位)的相关距离用方案 1 重算 | `results/validation/scatter_dcorr_scheme1.{txt,npz}` | ✅ 2026-12-07:定义良好的格变化多为 ±5–30%,多数小于 bootstrap CI 宽度;单副本噪声常为 0(网格量化),2×噪声判据在此不可用 |
| `scene_audit/osm_material_coverage.py` | OSM 立面材质标签覆盖率(按块数、足迹、立面面积) | 打印 | ✅ 2026-12-06 |
| `scene_audit/nyc_material_sources.py` | 按 BIN 查 FISP(xubg-57si)与 LPC(gpmc-yuvp)对曼哈顿楼的立面材质覆盖率(按高度分档) | 打印 | ✅ 2026-12-06:≥ 100 m 的楼只有 59% 有任一来源 |
| `scene_audit/s2_edge_diag.py` | S2 高仰角绕射上升的诊断:S1 / S2 / S2flat(同一网格压平到檐口 + 1 cm,只有边无体积)/ S2tol1(RTIN 容差 1 m,`bdtopo_roofs_lidar.py --tol 1.0 --tag _tol1`),50/70° 各 300 NLOS + 150 LOS 点 | `results/validation/s2_edge_diag.{npz,txt}`、`xml/Paris1_bdtopo_s2flat/`、`xml/Paris1_bdtopo_s2_tol1/` | ✅ 2026-11-25:S2flat 与 S1 一致(CL 差 0.01 dB),S2tol1 与 S2 一致 → 变化来自屋顶体积,不是网格假边或小折面 |

## 1b. 场景逐步改进的验证(2026-11-25 起)

| 脚本 | 作用 | 输出 | 状态 |
|---|---|---|---|
| `validation.py` | 固定验证框架:`points` 生成固定点集(R1、R2 + 树密区 R3,各 1500 点;所有版本都室外、不在机动车道、离树干 >= 2 m);`run 版本 --seed` 跑 10/30/50/70°;`compare A B --noise C [--noise-base D]` 逐点配对差、LOS 概率、机制占比、相关距离,并与噪声基准比(> 2 倍噪声记 ★) | `results/validation/` | ✅ S0、S1、S2(种子 42)与 S0 种子 43 已跑;compare_S1_vs_S0、compare_S2_vs_S1 已出。注意 A 不是噪声场景时必须给 `--noise-base S0_s42`(2026-11-25 修) |
| `scatter_sweep.py` | 漫散射敏感性(只改 facade + roof):基线 S2 = S 0.3 Lambertian;配置 L02、L04(Lambertian)、D4S03、D4S02、D3S04(单瓣定向 α_R 4/3,Degli-Esposti 2007 拟合值)、B4S04(带背散射);`screen` 每区 500 点子集,`full TAG` 全 4500 点;`summary` 按区、LOS/NLOS 给 ΔCL/DS/ASA/ZSA/XPR、机制占比与噪声对照 | `results/validation/S2sc*_s42_el*.npz`、`scatter_sweep_summary.txt`、`scatter_screen.log` | ✅ 2026-11-26 第一阶段(筛选,6 配置 + D4S02 种子 43)跑完;2026-11-27 第二阶段全点集 D4S02、D3S04 跑完(各约 2 h),`compare_S2sc{D4S02,D3S04}_s42_vs_S2_s42.txt`;2026-11-27 补跑 D4S02 种子 43 全点集,两份 compare 已改用定向噪声(S2scD4S02_s43 vs s42)重出,旧版(S0 噪声)存为 *_noiseS0.txt;`full` 加了 --seed |
| `dcorr_aniso_nugget.py` | 相关距离补充分析(不跑 RT):点对按方向分沿方位角轴 / 垂直两扇区(±30°)估 d_corr + 块 bootstrap 比值 CI;块金 = ACF 前 3 个 bin 外推(只在 dc >= 20 m 时可用)+ 换种子的蒙特卡洛占比 f_seed;`synth` 在真实点坐标上验证回收 | `results/validation/dcorr_aniso_nugget.txt` | ✅ 2026-11-27;扇区法回收真比 3 时约 1.9–2.4;全程拟合 a·exp(−d/s) 的块金偏低 0.1–0.3,已弃用;`synth_c` / `axisc`:轴 C 的 8 个方位(S0)上按方位轴与街道轴(66°/156°)分扇区,输出 `dcorr_aniso_axisc.txt`(10° NLOS CL 方位比中位 1.88,8 个方位中 5 个显著 > 1,且跟着方位走、不跟街网走) |
| `scene_audit/dcorr_estimator_bias.py` | 相关距离估计器自身偏差:真实点位与真实 LOS/NLOS 子集上生成已知 d 的指数场(可加块金),走正式估计器(每区平面去趋势、2 m 箱、门限 300、1/e 穿越、8 方位合并)反推;另拆分去趋势方式 | `results/formal/dcorr_estimator_bias.txt` | ✅ 2026-12-05:真值 3 m → 3.6–3.7(+20%,[2,4) 箱实际平均距离 2.39 m);10 m → 9.6;25 m → 18;50 m → 28(平面去趋势为主,只减均值时 37,已知均值 48);10° LOS 成片支撑:10 → 7、25 → 10;块金 0.1 再缩约 10% |
| `dcorr_model.py` | 相关距离新估计器:在同一点集、同一每区平面去趋势、同一分箱上精确算指数 + 块金模型的期望 ACF,加权最小二乘拟合 d 与块金 f;被 analyze_formal_sweep 调用 | — | ✅ 2026-12-05:合成场回收 ±10%(旧 1/e 穿越 −30~−80%);真实数据上块金很大(LOS 0.5–0.8),单指数不够:短于 2–3 m 的一层 + 十几到上百 m 的一层;有效 1/e = d·(1+ln(1−f));figdata 尚未重建(旧版备份 `results/formal/*_cross_20261205.*`) ;2026-12-05/06 方案 1 已接入正式流程:报有效 1/e = d·(1+ln(1−f)),f ≥ 0.63 记为 "<2.4 m";旧 1/e 穿越保留为 dc_cross |
| `dcorr_two_scale.py` | 相关距离方案 2:双尺度拟合 ρ=(1−f)[w e^(−h/d1)+(1−w)e^(−h/d2)]+fδ,模板同 dcorr_model;每格 block bootstrap 200 次归类(双尺度 / 短分量低于网格 / 单尺度 / 不定),只在双尺度时报 d1;命令 run / synth / fig;读 analyze_formal_sweep 写出的 dcorr_cells.pkl。与方案 1(dc_ 键)完全分开 | `results/formal/dcorr_two_scale.{txt,npz}`、`dcorr_two_scale_synth.txt`、`results/figures/formal/fig31_dcorr_two_scale.png` | ✅ 2026-12-06:合成验证:真双尺度 d1 4–7 m 能分出,d1=1 m 正确判为低于网格,单指数场的 s 会被高估;真实数据 R1+R2 S2 183 格中 双尺度 39、低于网格 30、单尺度 5、不定 106(多数格不可辨识),长尺度 d2 多为 20–120 m 且 CI 常到 400 m 上限 |
| `scene_audit/street_width.py` | 街宽测量(纯二维,用 S1 轮廓与高度):OSM 机动车道路每 5 m 向两侧打射线得立面到立面街宽;验证点的局地峡谷宽、卫星方位到第一面立面距离;假想 mansard(+5 m、退进 2.5 m,所有楼)下的 LOS 翻转上界。平顶二维 LOS 与 RT S1 10° 逐点一致 100% | `results/street_width/` | ✅ 2026-11-25;路口处样点沿横街测,会偏宽 |
| `scene_audit/lidar_mnh_check.py` | 单块 LiDAR HD MNH(0649-6864,0.5 m)试读:Lambert-93 反算对齐、禁拍区检查、逐楼屋顶高 − BD TOPO 檐口高、屋顶高随到立面距离的剖面(测 mansard 加高与退进) | `results/lidar_mnh/` | ✅ 2026-11-25;只分析了 0649-6864 一块(约一半在 Paris1 内);9 块已全部下载 |
| `scene_audit/lidar_fetch_mnh.py` | `fetch`:按 Paris1 范围查 LiDAR HD 元数据并下载 9 块 MNH(核对 GeoTIFF 角点);`mosaic`:拼 3 x 3 km 总览,用拉普拉斯 ≈ 0 自动找插值填补区并存掩膜 | `lidar/mnh/`、`lidar/tiles_paris1.json`、`lidar/mnh_interp_mask.npz`、`results/lidar_mnh/mosaic.png` | ✅ 2026-11-25;Paris1 内的禁拍区只有爱丽舍宫,自动掩膜只抓到其中的平面部分,S2 需手工多边形 |
| `scene_audit/lidar_roof_los.py` | 用 9 块 MNH 重算屋顶对 LOS 的影响(取代 street_width 的假想 mansard):固定点集沿卫星方位的栅格地平线,情形 S1 / +屋顶 max(h,MNH) / LiDAR MNH / LiDAR 但轮廓边 1 m 用 h;爱丽舍宫禁拍区用 h。栅格 S1 与 RT S1 一致 99.4–100% | `results/lidar_roof_los/` | ✅ 2026-11-25;LiDAR 的"新增 LOS"几乎全来自轮廓边 1 m 内,0.5 m 栅格下不可信 |
| `scene_audit/s2_los_check.py` | S2 几何 LOS 核对:RT S1 的 LOS 点中被新屋顶网格挡住的比例(精确射线-三角求交),与栅格估算对照 | `results/lidar_roof_los/s2_los_check.txt` | ✅ 2026-11-25;S2 失去 LOS 略少于"边 1 m = h"估算,符合 2 m 立面带 |

场景版本:S0 = 原 OSM 场景;S1 = BD TOPO 楼高(`bdtopo_buildings.py`);S2 = S1 + LiDAR 檐口以上屋顶(`bdtopo_roofs_lidar.py`,新增约 86 万三角形,RT 已跑完 2026-11-25)。计划:S3 植被,S4 交通;S4 上再逐项关闭做归因。点集与论文仰角扫描不同,S0 的数字不会与论文逐一相等。

## 2. 求解器与参数标定

| 脚本 | 作用 | 状态 |
|---|---|---|
| `snapshot_pipeline.py` | 单快照求解 + 在线聚合(含微网格);轴 A 二维与轴 B 用 | ✅ |
| `fast_solver.py` | 批量 LSP 扫描用的轻量求解器;仰角扫描与轴 C 用;`solve(..., vertices=True)` 另给路径交互点(2026-11-26 加,树冠后处理用);`refraction=` 开关(2026-12-08 加,默认 True,曼哈顿传 False) | ✅ 材质查表 bug 已修(回归测试 `test_mat_lut.py`);修复前存盘的 mat_asphalt 仍不可用 |
| `bench_solver.py` / `bench_solver2.py` | 定 max_depth 与 samples;稳态计时 | ✅ |
| `bench_fast.py` / `bench_clean.py` | 找慢和显存泄漏的原因 -> 写进 FastSolver | ✅ |
| `sweep_proxy.py` | 代理卫星距离敏感性 -> 统一用 20 km | ✅ |
| `slant_range.py` | 代理距离 -> 真实斜距的修正函数(工具模块) | ✅ |
| `sweep_thickness.py` / `sweep_scattering.py` / `sweep_xpd.py` | 墙厚、散射系数 S、交叉极化系数 Kx 的敏感性 | ✅ |
| `stage0_preflight.py` | 北京场景阶段的预飞 | 🕘 |

## 3. 轨道、Doppler、稳态时间(轴 B)

| 脚本 | 作用 | 输出 | 状态 |
|---|---|---|---|
| `leo_orbit.py` | 用 SGP4 构造近天顶过境;按等仰角采样 | 函数 | ✅ |
| `run_axis_b_v2.py` | 15 个 UE x 281 快照的正式扫描(开绕射、在线聚类、Doppler) | `results/axis_b2/b2_ue*_{coarse,fine}.npz` | ✅ |
| `analyze_axis_b_v2.py` | Doppler、稳态时间、簇生灭的数字 | 打印 | ✅ |
| `analyze_stationary_time.py` | 早期稳态时间(v1 数据);其 `acf_1e()` 仍被 gen_matlab 使用 | 打印 | 🕘 |
| `scene_audit/earth_rot.py` | 证明 LOS Doppler 比 38.811 低 4% 来自地球自转 | 打印 | ✅ |
| `scene_audit/doppler_fit.py` | 检验"过境没正过天顶"假设(已否定,且 a_d 有单位错误) | 打印 | ❌ |

## 4. LOS 概率

| 脚本 | 作用 | 输出 | 状态 |
|---|---|---|---|
| `horizon_los.py` | 纯几何 LOS 引擎(地平线仰角);与 RT 一致 99.6% | `results/horizon/horizon.npz`、`los_surface.npz` | ✅ |
| `run_axis_c.py` | 轴 C:4 方位 x 4 仰角 | `results/axis_c/c_az*_el*.npz` | ✅ |
| `analyze_axis_c.py` | 方位依赖与置信区间 | 打印 | ✅ |
| `analyze_los_runlength.py` | LOS 状态保持距离 κ 随仰角;否证 κ ∝ tanθ | 打印 | ✅ |
| `analyze_kappa_azimuth.py` | κ 的方位依赖 | 打印 | ✅ |

## 5. LSP 与 38.811 对比

| 脚本 | 作用 | 输出 | 状态 |
|---|---|---|---|
| `run_formal_sweep.py` | 正式重跑(方案 `plan_formal_sweep.md`):S2 + 在线树冠后处理(S2 / S3M1 / S3M2 一次求解三版本),固定点集每区前 1000 点 x 8 方位(26..341°,206° = −154°)x 10-80° + 90°,206° 种子 43 噪声对照;`reuse` / `bench` / `run --stage 1/2` / `status` | `results/formal/` | ⏳ 2026-11-29 写好;206° 的 10/30/50/70° 已从验证集切片复用;第 1 阶段(10/30/50/70°)2026-11-30 跑完,16.1 h;第 2 阶段(全量)2026-12-01 跑完,19.5 h;全部 73 格齐全 |
| `analyze_formal_sweep.py` | 正式扫描分析:P_LOS(逐方位、方位平均 + 块 bootstrap CI、180° 对端差)、LSP 均值/σ(S2/S3M1/S3M2 对 38.811)、机制与材质占比、种子噪声、d_corr(逐方位、8 方位合并 ACF、方向性 + 合成对照);自动识别已齐全的仰角 | `results/formal/analysis.txt`、`dcorr_pooled.npz` | ✅ 2026-12-01 全部仰角(10–80° × 8 方位 + 90°)已出 ;2026-12-06 d_corr 改为方案 1(dcorr_model 期望 ACF 拟合,有效 1/e + 块金 f),另写 dcorr_cells.pkl 给方案 2;第 6 节方向性仍用 1/e 穿越 ;2026-12-09 加 `--city manhattan`(configure():results/manhattan_formal、版本 MH、组 LCZ1/LCZ2a/LCZ2b/LCZ2a+b、街道 57°/146°、曼哈顿材质列、第 3b 节 K 因子;第 6 节与 180° 对端差按 DIR_GROUPS 循环);巴黎默认输出不变(逐方位值核对一致) |
| `formal_figdata.py` | 把正式扫描整理成出图数据(P_LOS、LSP 均值、机制/材质、合并 d_corr 与 CI、206° 单方位、方向比与合成对照;路径级 K:双极化 8 方位 kf_dual_*、RHCP 与 VV 8 方位 kf_rr_* / kf_vv_*(来自 k_rr_az.npz;2026-12-02 替换原 206° 的 kf_rr206_*));make_figures 与 gen_matlab 都只读它 | `results/formal/figdata.npz` | ✅ 2026-12-02(只换 K 项,其余 140 项逐项未变) ;2026-12-06 dc_ 改为方案 1 有效 1/e,新增 nug_*(块金 f)、dcx_*(旧穿越)、dc_res |
| `horizon_s2.py` | S2 网格(墙 + 平屋顶 + LiDAR 屋顶)上的几何地平线 LOS,正式扫描点集,720 方位;逐点校验 65 个 RT 格子;8 方位 vs 720 方位;出 fig10 曲面 | `results/horizon_s2/`(horizon.npz、los_surface.npz、report.txt) | ✅ 2026-12-01:逐点一致中位 99.90%、最低 99.10%;8 方位平均与 720 方位平均差 ≤ 0.5 pp(R1+R2) |
| `analyze_k_factor_formal.py` | K 因子两种定义(路径级 直射/其余;首个 11.7 ns 时延格/其余)对 38.811,R1+R2 与 R3、S2/S3M1/S3M2,块 bootstrap CI、方位极差、种子差,合并 d_corr | `results/formal/k_factor.txt`、`k_factor.npz`、`results/figures/formal/k_factor.png` | ✅ 2026-12-01:路径级约 4.8 dB、时延格约 13 dB,均不随仰角变;38.811(6.5–9.3)落在两者之间 |
| `microgrid.py` | 微网格平面波场合成(GPU)、RR 圆极化权重、Greenstein 包络 K | 工具模块 | ⚠️ 2026-12-01:平面波近似未通过逐阵元核对,见 check_microgrid_exact |
| `check_microgrid_exact.py` | 平面波合成 vs 逐阵元真实追踪(synthetic_array=False,7×7 / 2 m,每源 2e5 射线),漫散射开 / 关 | `results/microgrid/exact_check.txt` | ✅ 2026-12-01:NMSE 中位 0.35(底噪 0.057)/ 关漫散射 0.18(底噪 0.008);包络 K 偏差中位 3.6 / 2.1 dB(底噪 1.0 / 0.2);LOS 40–70° 多数好,NLOS 与近处遮挡边界处差 |
| `run_microgrid_k.py` | 微网格包络 K 子集运行(平面波版) | `results/microgrid/` | ⛔ 写好未运行:平面波近似未通过核对,由 run_microgrid_exact.py 替代 |
| `run_microgrid_exact.py` | 包络 K:逐阵元真实追踪(synthetic_array=False)的水平 7×7 / 2 m 两层(1.5、2.0 m)网格,VV 与 RHCP;中心阵元同时给路径级、时延格 K;206°、10–90°、每区 334 点,种子 43 对照 | `results/microgrid/mgx_el*_s{42,43}.npz` | ✅ 2026-12-01 完成(3.12 h,9558 次求解,无截断);中心阵元 K_path 与正式扫描逐点差中位 ≤ 0.16 dB(20° 以上),LOS 判定 100% 一致 |
| `analyze_microgrid_k.py` | 三种 K 定义同点比较对 38.811(中位、四分位、下限比例、单点噪声、种子噪声、与正式扫描一致性) | `results/microgrid/k_envelope.txt`、`results/figures/formal/k_envelope.png` | ✅ 2026-12-01:LOS 50° 同点各定义中位 4.3(路径 dual)… 18 dB(时延格 VV);RHCP 路径级 3.6→12.8 dB 随仰角升;包络 K 随仰角跳动;NLOS 包络 K 与瑞利对照一致 |
| `run_rr_azimuths.py` | 路径级 K 的极化版本(dual、VV、RHCP;另有 11.7 ns 时延格版),8 方位,R1+R2 的 LOS 点(正式扫描判定),S2,2e6 射线,单阵元只读 a/tau | `results/rr_az/rr_az{az}_el{el}.npz`;日志 `results/rr_az/run.log` | ✅ 2026-12-02 完成,75 604 次求解,7.83 h,65 格全部识别到直射径 |
| `analyze_rr_azimuths.py` | 汇总 run_rr_azimuths:dual/VV/RR 的路径级与时延格 K,8 方位合并均值、块 bootstrap CI、σ、方位极差、各方位 RR 均值;对照:dual 对正式扫描逐点(99.8% 相同)、206° RR 对 2e5 微网格、同点 RR − dual | `results/rr_az/k_rr_az.txt`、`k_rr_az.npz` | ✅ 2026-12-02 |
| `scene_audit/k_env_diag.py` | 包络 K 诊断:1.5 / 2.0 m 层平均功率对 直射+地面(中等干燥地)两径相干和;Greenstein 估计量 49 / 98 独立样本对照 | `results/microgrid/k_env_diag.txt` | ✅ 2026-12-01:VV 两径预测与实测层功率 10–70° 差 ≤ 1.5 dB;瑞利真值下估计中位 −4.1 / −5.4 dB、38–40% 落下限;K≥5 dB 时四分位宽 ≤ 2 dB |
| `scene_audit/probe_exact_array.py` | 探测自定义 AntennaArray + synthetic_array=False 的端口顺序(极化主序)、形状、耗时 | 打印 | ✅ 2026-12-01 |
| `run_elev_sweep.py` | 主扫描:2 区 x 1500 点 x 8 仰角 | `results/elev_sweep/dcorr_el*.npz` | ✅(mat_asphalt 字段不可用) |
| `ref_38811.py` | 38.811 参考值,逐条带页码(工具模块) | 函数 | ✅ |
| `lsp_table_sweep.py` | 整理成 38.811 表格格式 | 打印 | ✅ |
| `compare_vs_38811.py` | 逐仰角、逐量对比 | 打印 | ✅ |
| `analyze_crosscorr.py` | LSP 互相关矩阵 | 打印 | ✅ |
| `analyze_cluster_params.py` | 簇内扩展 c_DS / c_ASA / c_ZSA | 打印 | ✅ |
| `diag_cl_population.py` / `diag_cl_threshold.py` / `recheck_edge_cl.py` | CL 比 38.811 低 13-17 dB 的原因排查 | 打印 | ✅ |

## 6. 相关距离

| 脚本 | 作用 | 状态 |
|---|---|---|
| `analyze_elev_sweep.py` | 正式估计器(平面去趋势、2 m 分箱、1/e 穿越、8 块 bootstrap、可信性闸门)| ✅ |
| `audit_dcorr_bins.py` | 闸门规则的审计 | ✅ |
| `report_dcorr_final.py` | 方位平均 + 回收率修正后的最终数值 | ✅ |
| `run_axis_a_2d.py` / `analyze_axis_a2d.py` | 轴 A 二维版(200 x 200 m 全网格),用于诊断 | ✅ |
| `validate_estimator.py` | 一维轨迹估计器偏短的证据 | ✅ |
| `validate_geometry_2d.py` / `validate_subsample.py` / `validate_span.py` | 二维估计器在真实几何上的回收率;定下 400 x 400 m、1500 点 | ✅ |
| `diag_detrend_order.py` / `diag_detrend_window.py` / `diag_window_synth.py` | 去趋势阶数与窗口的诊断 | ✅ |
| `analyze_twoscale.py` | 双尺度判别 | 🕘 结论已被下一个撤回 |
| `diag_twoscale_control.py` | 对照实验:单尺度场也被判"双成分" -> 场按单尺度处理 | ✅ |

## 7. 簇数

| 脚本 | 作用 | 输出 | 状态 |
|---|---|---|---|
| `cluster_tracking.py` | 本文的 leader 聚类 + 跨快照跟踪(工具模块) | 函数 | ✅ |
| `dump_paths_b.py` | 重跑一个 UE 并把逐路径数据落盘 | `results/path_dump/paths_ue*.npz` | ⏳ UE 0-4 |
| `compare_clustering.py` | leader / DBSCAN / KPowerMeans 三算法对比 | `clustering_compare_ue*.npz` | ⏳ UE 0-4 |
| `run_clustering_batch.py` | 批处理 + 跨 UE 汇总 | `algo_summary.npz` | ⏳ 5/15 UE |

## 8. 极化

| 脚本 | 作用 | 状态 |
|---|---|---|
| `circular_polarization.py` | 给 Sionna 加圆极化方向图;接收端必须 `side="rx"` | ✅ |
| `pretest_polarization.py` | 单面墙 Fresnel / Brewster 角验证极化约定 | ✅ |
| `diag_diffuse_pol.py` | Sionna 漫散射去极化 = 按 arcsin√Kx 的刚性旋转 | ✅ |
| `diag_xpr_kx.py` | XPR 及其相关距离对 Kx 的敏感性 | ✅ |
| `analyze_cp_lp_mismatch.py` | RHCP -> 线极化终端的失配分布(v1 数据) | ⏳ NLOS 待用带绕射数据复核 |

## 9. 场景精度审计(`scene_audit/`,2026-11-20 从对话记录恢复)

| 脚本 | 作用 | 状态 |
|---|---|---|
| `osm_audit.py` | OSM 高度标签覆盖率(13.7% height / 47.3% levels / 39.3% 无)、屋顶形状、材质、地面 | ✅ |
| `paris1_heights.py` | 上面那个的早期版("60% 有标签"出自这里,不能说成 verified) | 🕘 |
| `dump_blosm.py` | 在 Blender 里读出 Blosm 默认值(4/5/6 层,3 m 层高,平顶) | ✅ |
| `realized_heights.py` | 每栋楼在场景网格里被建成了多高 | ✅ |
| `height_sens.py` | 高度 ±15%、±4 m 对 LOS 概率的影响 | ✅ |
| `fetch_bdtopo.py` / `explore_bdtopo.py` | 下载 BD TOPO 并摸底(hauteur 是檐口高) | ✅ / ⏳ 后半段因字段全空会报错 |
| `bdtopo_compare.py` | 场景高度 vs BD TOPO;用 BD TOPO 高度 + 地形重算 LOS 概率 | ✅ |
| `morphology.py` | 四城市形态参数 | ⏳ 只能做相对比较 |
| `city_plos.py` | 四城市 LOS 概率 | ❌ 有 bug(Paris1 给出 78.3%,应为 7.8%) |
| `bdtopo_ue_diag.py` | 原场景判为室外、却落在 BD TOPO 轮廓内的 UE:深度、建筑类别、两区对照图 | ✅ 2026-11-25 |
| `bdtopo_smoke.py` | 新旧场景单点求解对比(耗时、路径数、LSP 量级) | ✅ 2026-11-25 |
| `axisc_symmetry.py` | 轴 C(S0)方位 az 与 az + 180° 的 P_LOS、NLOS CL/lgDS/lgASA 比较,块 bootstrap 区间;给正式重跑定方位数 | ✅ 2026-11-29:10° 时 P_LOS 不对称(21° 0.7% vs 201° 6.8%,66° 14.5% vs 246° 22.8%),30° 以上在区间内 → 需 8 个方位覆盖 360° |
| `pair_budget.py` | 正式重跑的布点预算:固定点集 1500 vs 1000 点/区的 d_corr 前几个 bin 点对数(全部 / 10° LOS / 70° NLOS);论文旧点集车道上 vs 车道外的 P_LOS | ✅ 2026-11-29:旧点集 25.9% 在机动车道上;去掉后 P_LOS 在 20–60° 高 3–6.5 pp(S0,−154°) |
| `k_sampling_check.py` | K 因子(mech_los/(1−mech_los),LOS 点,R1+R2)的均值/σ 与三种不确定度:空间块 bootstrap、方位、种子 | ✅ 2026-12-01:空间 95% 半宽 30° 以上 ≤ 0.22 dB,20° 0.65,10° 2.0 dB;方位 ≤ 1.2、种子 ≤ 0.05 dB;K 均值约 4.8 dB 平,38.811 6.5–9.3 |
| `refraction_share_check.py` | CL 偏低诊断清单 §2.1 核对:正式扫描 NLOS 点(R1+R2,8 方位)的透射功率占比,及去掉 / 扣除透射后的 NLOS CL | ✅ 2026-12-02:透射占比均值 1.2–1.7%,> 0.5 的点 0.3–0.6%;扣除全部透射功率 NLOS CL 只升 ≤ 0.1 dB ⇒ 透射泄漏不是 CL 偏低的原因 |
| `empty_scene_check.py` | CL 偏低诊断清单 §1 空场景自检:无物体 / 平地 S=0 / 平地 S=0.3,同 FastSolver + lsp() + 3.01,对 Fresnel 理论值 | ✅ 2026-12-02,`empty_scene_check.txt`:无物体 CL = 0.000(归一化含 +3.01 正确);平地 S=0 与 Fresnel 差 ≤ 0.001 dB(10° −1.56,50–90° −0.57 至 −0.60);S=0.3 漫散射占 0.6–4%;UE 正好在测试平面两三角形接缝上方时 30–31° 丢镜面反射(与种子无关,测试几何的边界情形) |

注:`bdtopo_compare.py` 的对照情形 1(BD TOPO 轮廓 + 原场景高度)本应与原场景一致,实际差 0.5-3.8 个百分点;单换高度的影响只有 0.6-2.7 个百分点。50° 处"相对 38.811 反向"主要来自轮廓差异,不是高度。

## 10. 植被(`vegetation/`)

| 脚本 | 作用 | 状态 |
|---|---|---|
| `osm_trees_roads.py` | OSM 里树和道路的覆盖情况 | ✅ |
| `tree_inventory_probe.py` | 下载前探查巴黎官方树木清单 | ✅ |
| `fetch_trees.py` | 下载官方清单(6,389 棵,有高度,没有冠幅) | ✅ |
| `ue_under_canopy.py` | 哪些 UE 在树冠下(OSM 树) | ✅ |
| `foliage_preassess.py` | 对建筑 LOS 的射线有多少穿过树冠;选出树密区 (-200, +500) | ✅ |
| `tree_crowns.py` | S3 第 1 步:LiDAR MNH(落叶期,5x5 闭运算)量孤立树冠半径(2,582 棵),按树种组拟合冠半径-胸围异速关系;每棵树一个椭球(LiDAR 树顶、假设冠底 max(3.5, 0.35H)) | ✅ 2026-11-26;输出 `results/trees/crowns.{npz,txt,png}` |
| `tree_los.py` | S3 第 2 步:S2 的 LOS 点卫星射线穿过树冠的长度,M1 椭球(含冠半径 x0.7/x1.4、冠底 ±1.5 m)与 M2 LiDAR 栅格两种模型;按 0.3/0.55/1.0 dB/m 换算 | ✅ 2026-11-26;输出 `results/trees/tree_los.{txt,npz}` |
| `tree_atten.py` | S3 第 3 步(方案 A):S2 的 RT 路径逐段算穿冠长度(GPU),Weissberger 衰减后处理;M1 / M1 r×0.7 / r×1.4 / M2 有叶 + M1、M2 落叶(×0.74,假设);输出与 validation 同格式的 S3* 版本 | ✅ 2026-11-26 全量跑完(S3*_s42,约 4 h);汇总 `results/trees/tree_atten_summary.txt`;compare 文件 `compare_S3M{1,2}_s42_vs_S2_s42.txt` |

## 11. 交通(`traffic/`,S4 试点,2026-12-02 起)

SUMO 装在独立 venv `.venv_sumo/`(eclipse-sumo 1.28.0,pip,158 MB;用户 2026-12-02 批准),不碰 sionna 环境。
SUMO 端脚本用 `.venv_sumo/Scripts/python.exe` 跑,其余用 sionna 环境。

| 脚本 | 作用 | 状态 |
|---|---|---|
| `sumo_pipeline.py` | SUMO 端:`net` 从 map_10.osm 建路网(只留机动车边,猜红绿灯,保留 OSM id),导出车道折线与路口 `net/lanes_xy.json`;`demand` randomTrips 三档密度(0.5/1/2 辆/s,车型 85/10/5% 为假设,未标定);`sim` 跑 1800 s,后 600 s 每 1 s 出 FCD | ✅ 2026-12-02;低档稳态(全网约 175 辆,均速约 5.5 m/s),中档在变堵,高档全网锁死(均速 0.5 m/s、262 次 teleport) |
| `fcd_to_scene.py` | sionna 端:`align` 用 587 个同名路口拟合 SUMO→场景仿射(残差中位 0.05 m、最大 0.25 m,旋转 0.511° = UTM 子午线收敛角);检查车道 vs 场景路面网格(84.6% 在网格上,差的主要是 primary/secondary 多车道比 Blosm 路面宽,中位约 1 m);`fcd` 换到场景坐标、去隧道,统计各区车数、占路面比例 f、速度、压住验证点次数 | ✅ 2026-12-02;`align.txt`、`fcd_stats.txt`;f 低档 0.3–0.6%,高档 R2/R3 6–7%(锁死),R1 三档都只有 3–7 辆车 |
| `vehicle_rt.py` | 车辆进 S2 做 RT:金属箱体车辆池(car 400、van 80、bus 40,底离地 0.3 m),每快照只改位置/朝向/速度;`bench` 自检与测时;`pilot` 3 区 × 200 点 × 10/30/50° × (无车 + 低/高档各 3 个时刻) | bench ✅(停放池不改结果 ≤ 0.0005 dB;Doppler 只在碰车径上、≤ 2v/λ;放 449 辆 26.5 s,有车 0.9 s/点);pilot ✅ 2026-12-02 跑完,12 600 次求解,6.6 h,63 个文件,`pilot/run.log` |
| `analyze_pilot.py` | 试点汇总:有车 − 无车同点配对,LOS 丢失、ΔP、ΔDS、碰车功率占比、车辆 Doppler RMS 展宽 | ✅ 2026-12-02,`pilot_summary.txt` |
| `check_los_block.py` | 对照:纯几何(射线 vs 有朝向车辆框)数直射线穿车的点,与 RT 的 LOS 丢失逐点比;可选参数改 UE 高度作正对照;`ray_hits_boxes` 被 parked_rt 复用 | ✅ 2026-12-02,`pilot/los_block_check.txt`:5532 个基线 LOS 点,几何与 RT 都是 0,逐点一致 |
| `parked_cars.py` | 路边停车:规则(primary–residential 两侧平行停车)+ OSM 禁停标签排除;最外车道外 1.0 m,两端留 8 m,间距车长 + 1 m,占用率 0.8;轿车 70% / SUV 20% / 货车 10%(尺寸、比例都是假设);落进楼的丢掉;合并成一个 PLY | ✅ 2026-12-02:12 400 辆(R1/R2/R3 方块内 418/553/415),5.1% 落进楼丢掉,73% 中心在 Blosm 路面上;`parked/parked_stats.txt` |
| `plot_parked.py` | 停车摆放俯视检查图 | ✅ `parked/check_R2.png` |
| `parked_rt.py` | 停车网格进 S2 做 RT,每区 200 点 × 10/30/50/70/90°,与 gs_S30 无车结果配对;`analyze` 含几何 LOS 检查 | ✅ 2026-12-02,0.43 h,`parked/parked_summary.txt`:基线 LOS 1735 点里丢 2 个(R3 10°,RT 与几何一致);|ΔP| 均值 ≤ 0.30 dB;停车功率中位 ≤ 0.35%,p90 ≤ 16.6%;ΔK 多在 ±0.3 dB(R2 10° K_dual −0.95,32 点) |
| `match_counts.py` | 车流标定(一):巴黎线圈计数路段(opendata.paris.fr,2026-11 共 4 周,用户同意下载)匹配到 SUMO 边,写 routeSampler 的 edgedata(工作日 8–9、14–15 点中位流量) | ✅ 2026-12-02:187 条路段,80 同向 / 3 反向单行、42 双向分方向、17 方向不明、45 无匹配;约束 68 条边,q 中位约 700 辆/h;`calib/match.txt` |
| `sumo_pipeline.py calib` / `captest` | 车流标定(二):routeSampler 按计数抽路线(GEH<5 达 93%)+ 背景随机车流,仿真两小时;`captest` 测网络承载力 | ❌ 2026-12-02:实测流量下网络锁死(均速 0.09 m/s);需求缩到 50% 仍锁死(0.3–0.8 m/s,上千次瞬移)⇒ OSM 生成的 SUMO 路网承载不了真实流量,待决定 |
| `sidewalk_points.py` | 人行道终端点:沿机动车道离车道边 3–5 m,每区 200 点,剔除楼 / 车道 / 停车位 | ✅ 2026-12-02:到最近停车中心中位 3.6–4.3 m(旧验证点 17–47 m);`sidewalk/points.txt` |
| `sidewalk_rt.py` | 人行道终端 RT:无车 / 停车 / 停车 + 行驶车辆(FCD 快照),10–90°,K、Doppler、停车与车辆功率占比 | bench ✅(0.9 s/点,停车功率占比最高 38%);run(base、parked)✅ 2026-12-02(2.4 h);traffic 场景等车流来源决定 |
| `analyze_sidewalk.py` | 人行道终端:只有停车 − 无车,同点配对;LOS 丢失(RT + 几何)、ΔP、ΔDS、ΔK、停车功率占比,按距离 / 仰角分档,附验证点集对照 | ✅ 2026-12-02:LOS 丢失 3/1711(R3 10°,几何一致);\|ΔP\|>0.5 dB 14–34%(10–70°),>1 dB 4–26%;停车功率 p90 9–35%;10 m 外档 \|ΔP\|>0.5 dB 1%;`sidewalk/sidewalk_summary.txt` |
| `../ground_s_sens.py`(项目根目录) | 地面 S 敏感性(Cenni et al. 用地面 S 代替车辆):asphalt/ground/vegetation_ground 的 S = 0 / 0.3 / 0.5,其余材质 0.3;试点同一批点(每区 200)、10/30/50/70/90°、206°;同时 UE 以 50 km/h 沿最近车道运动,算移动终端 Doppler 展宽;`bench` 对照 | bench ✅(S0.3 与试点基线差 ≤ 0.001 dB;直射径 Doppler 与 v·k/λ 差 ≤ 0.01 Hz);run ✅ 2026-12-02,9000 次求解,0.81 h,45 个文件,直射径 Doppler 偏差 0.000 Hz |
| `../analyze_ground_s.py`(项目根目录) | 汇总:K_dual/K_RR、|ΔP|、ΔDS 随地面 S 的变化,与显式车辆对比;移动终端 Doppler 与 Cenni 表 VI(缩放到 2 GHz)对比 | ✅ 2026-12-02,`results/ground_s/ground_s_summary.txt`:K_RR 对地面 S 很敏感(90° S 0/0.3/0.5 = 23.2/12.5/8.5 dB),K_dual 只差 ±1 dB |

## 已知问题汇总

1. `fast_solver.py`:材质查表曾把"无交互"当成 asphalt,`mat_asphalt` 被高估到约 99%。代码已修,但修复前存盘的所有 `mat_asphalt`(仰角扫描、轴 C、XPR-Kx)仍是错的,fig21_material 的 asphalt 曲线不可用;其他量不受影响。需决定:图中去掉 asphalt,还是重跑仰角扫描。
2. `scene_audit/city_plos.py`:四城市 LOS 概率有 bug,不可引用。
3. `scene_audit/doppler_fit.py`:a_d 的单位错误(Hz/度 x rad/s);其假设本身已被 earth_rot.py 否定。
4. `scene_audit/explore_bdtopo.py`:屋顶最高海拔字段全空,"屋顶竖向高"一节会报错退出。
5. `analyze_cp_lp_mismatch.py`:基于没开 edge_diffraction 的 v1 数据,NLOS 部分待复核。

## 备份

加注释前的全部原文件在 `_backup_before_comments_20261120/`。本次只改了注释和文档字符串:逐文件比对语法树(去掉文档字符串后)与备份完全一致。`fast_solver.py` 除外,它同时被修 bug 的会话改了代码。
| `probe_rr_timing.py` | 测时:单阵元 VH 求解、只读 a/tau,路径级 K(dual、RHCP);206° 与 26°,10/40/70/80°,2e5 对 2e6 射线 | `results/microgrid/probe_rr_timing.txt` | ✅ 2026-12-01:2e6 射线每点 0.29–0.32 s(2e5 为 0.24 s);2e5 对 2e6 逐点 |ΔK| 中位 ≤ 0.4 dB 但个别点差 7–16 dB,补跑用 2e6;R1+R2 全部 LOS 点 75 604 次约 6.5 h,三区 127 025 次约 10.9 h |

纽约植被数据(用户 2026-12-10 批准下载):`nyc_data/lidar_2017/` 16 片 2017 NYC topobathy LiDAR(NOAA 开放桶 noaa-nos-coastal-lidar-pds `laz/geoid18/9306/`,COPC LAZ,1.63 GB,2017-05-04 飞行,UTM 18N 米,分类只有 1/2/17,无植被与建筑类)+ 报告 PDF;`nyc_data/lidar_2017_tiles.txt` 为下载清单;`nyc_data/trees/forestry_tree_points_map11.csv`(公园局 Forestry Tree Points hn5i-inap,map_11 ± 1100 m,9799 条,现存 Full 7354)。读 LAZ 用独立 venv `.venv_lidar/`(laspy 2.7.0 + lazrs,204 MB)。

**曼哈顿植被 S3 第 1 步(2026-12-10)**
- `scene_audit/nyc_lidar_chm.py`(`.venv_lidar`,-I):16 片 2017 LiDAR → map_11 场景坐标 0.5 m 离地高栅格 + 树点场景坐标;输出 `results/nyc_lidar/{chm_scene,trees_scene}.npz`,日志 `chm.log`。✅ 约 6 分钟
- `vegetation/nyc_tree_crowns.py`(sionna 环境,-I):照巴黎 tree_crowns.py;roofs.ply 栅格化外扩 1 m 扣楼,5x5 闭运算,径向剖面量孤立树冠半径,按树种组拟合 ln r–ln dbh,未检出树用 ln H–ln dbh 给树高,冠底假设与巴黎同值;输出 `results/trees_nyc/crowns.{npz,txt,png}`(npz 含 M2 用包络 E)。✅ 7287 棵建冠
- `manhattan_tree_pilot.py`(sionna 环境,-I):曼哈顿树冠衰减试点,方案 A(同巴黎);子命令 grid(`results/trees_nyc/canopy_grid.npz`,M1 0.47 M 格、M2 2.0 M 格)、test(5 点:MT0 与 MH 差 ≤ 3e-4 dB,0.5 s/点)、run(种子 42 × 方位 71/206 × 仰角 10/30/70,3000 点;MT0/MT1/MT2 + MTpaths)、analyze(compare.txt)。✅ 2026-12-10 跑完 3.2 h,日志 `results/manhattan_trees/run.log`;MT0 与 MH 每格 ≤13 点差 >0.1 dB(GPU 非确定性),LOS 判定不变
- `scene_audit/manhattan_tree_pilot_pooled.py`(sionna 环境,-I):把树冠试点两个方位合并成每仰角每区的 M1/M2 CL 变化,并查各区 400 m 框内 M2 树冠的覆盖和高度;输出 `results/manhattan_trees/pooled.txt`。✅ 2026-12-10
- `make_paper_lsp_figs.py`(sionna 环境,-I):会议论文用两城大尺度参数图,读 `results/two_city/figdata.npz`;巴黎 S3M2(带 LiDAR 树冠;DS/ASA/ZSA 的 d_corr 只有 S2),纽约 MH(无树);图 fig_plos、fig_lsp(LOS/NLOS × lgDS/lgASA/lgZSA/CL/σ_SF)、fig_dcorr(LOS/NLOS × SF/DS/ASA/ZSA,95% CI);均值点数 < 200 不画,d_corr 点数 < 1000 不估,CI 上限 > 3 倍为空心;输出 `results/paper_figs/*.png|pdf` 与 values.txt。✅ 2026-12-10。同日 `two_city_figdata.py` 加了 lgZSA 的 d_corr 与 38.811 ASA/ZSA d_corr 参照(备份 `_backup_two_city_figdata_20261210.py`)
- `gen_matlab_two_city.py`(sionna 环境,-I):把 make_paper_lsp_figs.py 的同一组数写成 19 个自包含 MATLAB 脚本 + `tc_colors.m`,输出到论文 scripts 目录(`E:\OneDrive - UGent\my papers\NTN_EuCAP_2027\scripts`);tc01 P_LOS,tc02–06 LOS 均值(lgDS/lgASA/lgZSA/CL/σ_SF),tc07–11 NLOS,tc12–15 LOS d_corr(SF/DS/ASA/ZSA),tc16–19 NLOS d_corr;用 tc 前缀是因为 gen_matlab.py 会删 fig*.m。本机无 MATLAB,未运行验证。✅ 2026-12-10;同日修截断与遮罩 bug(第二循环误用最后一组的 ok,导致 d_corr 缺点;已逐点核对 0 处不一致)、tc01 图例移到右下:均值图纵轴上下留 5%,d_corr 所有估计点连线、纵轴含全部估计值与可靠 CI(备份 _backup_gen_matlab_two_city_20261210.py)
- `scene_audit/dcorr_ci_width_diag.py`(sionna 环境,-I):诊断 d_corr 95% CI 为何有的很宽;读两城 dcorr_pooled.npz,算 CI 相对宽度与块数、短滞后点对数、块金及其 CI、方位间变异系数等的秩相关;输出 `results/two_city/dcorr_ci_diag.txt`。✅ 2026-12-10
| dcorr_improve.py | ✅ 2026-12-10 d_corr 改进第 1 步:9/16 块 bootstrap、固定块金 f=0/0.2/0.4、NLOS 高斯过程 REML(剖面 CI,κ=1 与 κ=方位数)。`python dcorr_improve.py {paris|manhattan} --group=G`;输出 results/dcorr_improve/{city}_{group}.npy(逐格存盘);DCI_EIG_MAX 控制特征分解缓存(5 进程并行时 LCZ1 曾因内存崩溃,已改) |
| scene_audit/dcorr_improve_summary.py | ✅ 汇总上面结果 → results/dcorr_improve/summary.txt |
| make_paper_lsp_figs.py / gen_matlab_two_city.py | 2026-12-11 改:d_corr CI 改用 dcorr_improve 的 16 块 bootstrap;空心点 = CI 上限 > 3 倍估计值 或 块金敏感(固定 f 0/0.2/0.4 变化 > 估计值一半);values.txt 加 ci_ 行(* 为不可靠);tc12–tc19 已重新生成。旧版备份 _backup_*_20261211.py |
| scene_audit/dcorr_synth_test.py | ✅ 2026-12-11 合成场检验 ACF 拟合 vs REML:真实点位与 NLOS 掩码(LCZ2a CL 10°、巴黎 R1+R2 CL 30°),6 种真值(指数 10/25f0.2/50、两尺度、对数正态、方差缓变 HET),每例 20 次。`--sets= --cases= --tag= --reps=`;输出 results/dcorr_improve/synth_test_{lcz2a,lcz2a_het,paris}.txt。注意 A.configure 不能从 manhattan 切回 paris,两城要分进程跑 |
| dcorr_micro.py | ⏳ 2026-12-11 相关距离第 3 步:十字微网格(锚点每区 40 个,偏移 ±0.25/0.5/1/2 m),方位 206°、仰角 10/30/50/70°,测 0.25–4 m 的 ρ 与射线采样块金(种子 43)。points 已生成(巴黎 1894 点、曼哈顿 1749 点,120 个锚点全部复核合格);冒烟(30°,每区 2 锚点)通过,锚点与正式扫描差 ≤ 1e-4;全量待批准(约 2.3 h GPU) |
| dcorr_micro.py | ✅ 2026-12-11 全量完成:两城各 120 锚点十字(±0.25–2 m),206°,10/30/50/70°,种子 42 + 43 噪声子集;巴黎 1894 点 ~80 min,曼哈顿 1749 点 ~70 min;输出 results/dcorr_micro/{city}_analysis.txt/.npy |
| scene_audit/dcorr_micro_check.py | 2026-12-11 微网格 vs 正式网格半方差 vs 正式 ACF 3 m 箱(同一 σ²);输出 {city}_check.txt |
| scene_audit/dcorr_micro_summary.py | 2026-12-11 实测块金 vs 拟合块金,ρ(2 m)、ρ(4 m) 三方对照;输出 results/dcorr_micro/summary.txt |
| scene_audit/dcorr_estimator_compare.py | 2026-12-11 正式 206° 积估计 ACF / 半方差 / 点对 Pearson 在 2–42 m 对照;输出 {city}_estimators.txt,合并 estimators_pooled.txt |
| scene_audit/render_s2_roofs.py | 2026-12-11 Sionna render_to_file:S1 vs S2 同机位(R1 中景/近景/低角度),汇报用;输出 results/render_s2/*_compare.png |
| scene_audit/render_trees.py | 2026-12-11 仅可视化:M1 椭球树冠 + 树干网格(与 tree_atten M1 几何一致)加进 S2 渲染,RT 不用;视角 R3 中景/近景(最密处 (−293, 315))/行人视角、R1 近景;输出 results/render_trees/*_compare.png |
| plot_paris_overall.py | 2026-12-11 参数 [paris|manhattan] [R12](两城分进程;paris R12 = 去掉 R3 → results/paris_overall_R12/);曼哈顿三区合并 MH → results/manhattan_overall/;巴黎总体(R1+R2+R3 合并,S3M2,8 方位)vs 38.811 dense urban:P_LOS、CL、SF σ、lgDS、lgASA、lgZSA 六张图(颜色=LOS/NLOS,线型=仿真/3GPP),汇报用;输出 results/paris_overall/fig1–6(.png/.pdf)、values.txt |
| scene_audit/manhattan_location_map.py | 2026-12-11 曼哈顿 map_11 范围与 LCZ1/2a/2b 三区画在本地 OSM 矢量底图上(未下载瓦片),标平均楼高;输出 results/manhattan_map/location_map.png/.pdf |
| scene_audit/render_manhattan.py | 2026-12-11 Sionna 渲染 map_11:整体、低角度整体、三区近景(可传视角名只渲染其一);输出 results/manhattan_map/render_*.png |
| dcorr_improve.py(改) | 2026-12-11 新增 manhattan 组 "all"(三区合并,只在 --group=all 时跑)与 --no-gp(跳过 REML);备份 _backup_dcorr_improve_20261211.py;结果 results/dcorr_improve/manhattan_all.npy(68 格,0 错) |
| plot_dcorr_city.py | 2026-12-11 相关距离 vs 仰角,仿真 vs 38.811,按城市:paris = R1+R2(同论文图 dc_series),manhattan = 三区合并;空心点 = 不可靠,浅色带 = 16 块 CI;输出 results/{paris_overall_R12|manhattan_overall}/fig7–10_dcorr_*(.png/.pdf)、dcorr_values.txt |
| scene_audit/azimuth_convergence.py | 2026-12-16 方位采样收敛检验(回应审稿"方位/仰角偏少"):8 方位合并值的刀切 SE、半分差/2(每半 2 沿街 + 2 对角)、单方位极差;参数 paris / manhattan 分进程;输出 results/two_city/azimuth_convergence_{city}.txt |
| manhattan_formal_sweep.py(改) | 2026-12-16 新增 run --stage 3(用户"16 个方位，先跑纽约"):新方位 4/49/94/139/184/229/274/319°(现有 + 22.5°,取整)× 10–80°,新仰角 15/25° × 16 方位,206° 种子 43 × 15/25°;共 98 格,只算新增;日志 results/manhattan_formal/stage3.log;备份 _backup_manhattan_formal_sweep_20261216.py;分析脚本的方位列表仍是 8 个,出结果前要改 | 2026-12-18 加 stage 4:35° × 16 方位 + 206° 种子 43(17 格,日志 stage4.log;备份 _backup_manhattan_formal_sweep_20261218.py)。
| analyze_formal_sweep.py / two_city_figdata.py / plot_paris_overall.py / plot_dcorr_city.py / dcorr_improve.py(改) | 2026-12-18 支持 16 方位:A.AZIMS16、A.AZ_SET("8" 默认 / "16")、A.azims_at(el)、A.elevs_full(var);T.group_stats(..., els=);plot_paris_overall.py manhattan az16 → results/manhattan_overall_az16/;dcorr_improve.py ... --az16 → {city}_{group}_az16.npy;plot_dcorr_city.py manhattan az16。默认(8 方位)输出逐字不变(已 diff 核对)。备份 _backup_*_20261218.py |
