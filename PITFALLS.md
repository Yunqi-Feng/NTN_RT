# 仿真踩过的坑与解决方法

整理日期:2026-11-24。按出问题的环节分组。每条写明现象、原因、解决方法和相关脚本。

最危险的一类是**静默失效**:程序不报错、结果看起来正常,但数值是错的。这一类在标题后用 ⚠️ 标出。

---

## 1. 运行环境

| # | 现象 | 原因 | 解决 | 相关 |
|---|---|---|---|---|
| 1.1 | Sionna 运行中途崩溃 | 本机驱动 596.08 的 OptiX 缓存 bug | 运行前设置 `OPTIX_CACHE_MAXSIZE=0`;主要脚本已在开头 `os.environ.setdefault` | 所有 RT 脚本 |
| 1.2 | 命令行直接打 `python` 没反应或弹出应用商店 | Windows 的 `python` 是应用商店占位程序 | 一律用 `D:\Anaconda\envs\sionna\python.exe` | — |
| 1.3 | numpy 报 `ndarray.ptp` 不存在 | numpy 2 删除了该方法 | 改用 `np.ptp(x)` | — |
| 1.4 | 脚本整批丢失 | 写在会话临时目录(scratchpad)里,临时目录被清空 | 从对话记录恢复;以后的脚本一律放进项目目录(`scene_audit/`、`vegetation/` 等) | `scene_audit/` |

## 2. 场景构建(Blender / Blosm -> Sionna)

| # | 现象 | 原因 | 解决 | 相关 |
|---|---|---|---|---|
| 2.1 | Mitsuba 导出时报 "invalid normals!" | Blosm 面状图层(人行广场、绿地、水体)曲线转网格后有零面积面、零长度的逐角法线 | 先用 `blender_fix_meshes.py` 合并顶点、删退化面、清自定义法线;仍报错的物体用 `blender_find_bad_meshes.py` 删除。注意 Mitsuba 读的是**逐角法线**,只查面法线会漏掉 | `blender_*.py` |
| 2.2 | Sionna 报 "Only triangle meshes are supported" | XML 里有 shapegroup / instance(道路、人行道、树) | 在 `clean_scene_city.py` 里把 instance 转成普通 ply,保留其 transform | `clean_scene_city.py`、`verify_scene.py` 第 8 项 |
| 2.3 ⚠️ | 漫散射路径数恒为 0,不报错 | 材质的 `scattering_coefficient` 默认是 0 | 把 S、Kx 固化进 XML;`verify_scene.py` 检查 S = 0 | `clean_scene_city.py`、`verify_scene.py` |
| 2.4 ⚠️ | XML 里写了散射系数,加载后却是 0 | bsdf 的 id 以 `itu_` 开头时,Sionna 的 `process_xml` 会清空该 bsdf,只留 type / thickness / color | bsdf id 不用 `itu_` 前缀(改为 facade、roof 等) | `clean_scene_city.py` |
| 2.5 ⚠️ | 场景能加载,但电磁参数是占位值 | 材质名带空格或 `.001` 后缀,没有被解析成 ITU 材质 | 在 XML 层按图层自动映射材质,不手工改名;`verify_scene.py` 检查每个对象的 `itu_type` | `clean_scene_city.py`、`verify_scene.py` |
| 2.6 ⚠️ | 20° 仰角时 72.6% 的功率来自穿墙折射径 | Sionna 材质默认厚度 0.1 m,混凝土穿透损耗只有 7.1 dB(0.5 m 时为 29.8 dB) | 立面 0.5 m、屋顶 0.2 m、地面类 2 m 以上;修正后穿墙径功率降到 0.1% | `clean_scene_city.py`、`sweep_thickness.py` |
| 2.7 ⚠️ | 贴地的路径随机丢失 | 水体、绿地、道路和地面平面都在 z = 0,四层共面,SBR 命中哪一层不确定 | 各类贴地图层分别抬高 3 / 6 / 9 cm,互不共面 | `clean_scene_city.py` |
| 2.8 | 杂物检测报出 8 个假阳性(全是真建筑) | 按"相对全场景尺寸"判断杂物,巴黎建筑被拆成很多小网格 | 改用两条硬判据:不是 Blosm 图层(文件名不以 map 开头),且三边都 < 20 m | `verify_scene.py`、`clean_scene_city.py` |
| 2.9 | 场景里有 Blender 默认立方体 | Blender 新建场景的遗留物 | 同上的杂物判据自动剔除 | `clean_scene_city.py` |
| 2.10 | 收发机高度放错 | Blender 导出设置会改变竖直轴 | `verify_scene.py` 以跨度最小的轴为竖直轴并打印出来 | `verify_scene.py` |
| 2.11 | 电波从场景边缘漏下去 | OSM 没有地面,地面平面没盖住全部建筑 | 手动加足够大的地面 Plane;`verify_scene.py` 检查覆盖 | `verify_scene.py` 第 7 项 |
| 2.12 ⚠️ | 天井里的点被判为"楼内" | matplotlib 把外环 + 内环拼成一条复合 `Path` 时,`contains_points` 不把内环当洞 | 外环单独判,再逐个排除内环(`bdtopo_buildings.ring_path`) | `bdtopo_buildings.py` |
| 2.13 ⚠️ | 原场景的"室外"UE 有 8.5% 落在 BD TOPO 轮廓内 | OSM/Blosm 缺了一些整栋楼或楼的一部分(区 2 的一座教堂、几处商业大楼),约一半点进入轮廓 > 2 m,其余是轮廓边界差 1-2 m | 用 BD TOPO 场景时按新轮廓重新剔除 UE(`ue_recheck.npz`);比较新旧场景只用两边都在室外的点 | `bdtopo_buildings.py`、`scene_audit/bdtopo_ue_diag.py` |
| 2.14 ⚠️ | LiDAR HD 的 MNH 在爱丽舍宫一带没有 nodata,但宫殿建筑消失,整片是长条三角面 | 禁拍区(ZICAD)的数据被删掉后用三角网插值填补,不标 nodata | 不能靠 nodata 找禁拍区;看局部梯度图(长直条纹、无纹理)人工圈出并剔除;9 块已查:Paris1 内只有爱丽舍宫(Matignon 在范围外);塞纳河水面也是插值,MNH 1–4 m 不可当地物 | `scene_audit/lidar_mnh_check.py` |

## 3. UE 位置与几何约定

| # | 现象 | 原因 | 解决 | 相关 |
|---|---|---|---|---|
| 3.1 ⚠️ | 某个 UE 在 60° 时 99.68% 的功率来自穿屋顶的折射径 | 首轮 10 个 UE 里有 3 个在楼内(只要求"离墙 6-12 m",不保证在室外) | 加室内判定:点落在任何屋顶三角形的水平投影内即为室内;3 个点剔除,整段结果作废 | `pick_ue_positions.py` |
| 3.2 | 方位相关的结论错位 | 方位角有三套约定:罗盘(北起顺时针)、场景 ENU(东起逆时针)、Sionna(东起逆时针,±180°) | 统一用 `leo_orbit.compass_to_scene()` 转换,并有五方向自检 | `leo_orbit.py` |
| 3.3 | 极化 / 角度含义弄反 | 互易设置:UE 是发射机,代理卫星是接收机 | `theta_t`、`phi_t` 是 UE 端角度,也就是下行到达角;微网格必须挂在 `tx_array` 上 | `snapshot_pipeline.py` |
| 3.4 | 同旋向圆极化反而正交 | 圆极化方向图在收发两端是共轭关系 | 接收端必须用 `side="rx"` 构造 | `circular_polarization.py` |
| 3.5 | 轴 B 里仰角和方位效应混在一起 | 偏置过境的方位一路在变(θ_max = 70° 时,10°→65° 方位变 46.6°) | 用近天顶过境(θ_max = 89.99°),采样在 80° 截止,方位只漂移 0.81° | `leo_orbit.py` |
| 3.6 | 构造的轨道没有精确过天顶 | 公式要地心纬度,代码传的是大地纬度(差约 0.19°);SGP4 还有摄动 | `find_pass` 在 ±2° 内扫描 RAAN 偏移修正 | `leo_orbit.py` |

## 4. 求解器设置

| # | 现象 | 原因 | 解决 | 相关 |
|---|---|---|---|---|
| 4.1 ⚠️ | 绕射功率精确为 0 | 只设了 `diffraction=True`;还必须同时设 `edge_diffraction=True` | 两个开关都开。开了以后 NLOS 下绕射占 6-23% 功率,CL 低约 2.2 dB;轴 B v1 因此作废,重跑为 v2 | `recheck_edge_cl.py`、`run_axis_b_v2.py` |
| 4.2 ⚠️ | 剪枝后 DS 从 11.6 ns 塌到 2.1 ns,ASA 变 0° | 按 40 dB 动态范围剪枝,65° 时只剩 2/193,147 条路径;远端弱径对 DS 的二阶矩和 K 因子贡献极大 | 计算 LSP 时用全部路径,不剪枝。聚类另外施加 40 dB 窗,两者不冲突 | `snapshot_pipeline.py`、`cluster_tracking.py` |
| 4.3 | 微网格直接 OOM | 用 Sionna 的阵列在求解内部展开微网格,82.9 万路径 x 450 端口需一次分配 4 GB | 先单点求解,再手写窄带阵列、对路径分块累加合成场;峰值内存与路径数无关 | `snapshot_pipeline.py` |
| 4.4 | 手写微网格与 Sionna 对拍差 5-11 dB | 把非相干求和 Σ\|a\|² 和相干求和 \|Σa\|² 拿来比 | 两边都相干求和;阵元坐标直接读 Sionna 的 `normalized_positions`;相位符号两种都试 | `snapshot_pipeline.validate_grid` |
| 4.5 | 长扫描越跑越慢,慢到 6.6 倍 | drjit 为不同路径规模特化新内核并一直保留,进程内存从 598 MB 涨到 1550 MB | 每 100 次求解调用 `gc.collect()`、`dr.flush_malloc_cache()`、`dr.flush_kernel_cache()`,代价为零 | `fast_solver.py`、`diag_ramp.py`、`diag_leak.py` |
| 4.6 | 每次求解额外慢 25-30% | 每次 remove / add 收发机都会触发场景重建 | 收发机只建一次,之后只改坐标 | `fast_solver.py` |
| 4.7 | 计时出现约 2 s 的假平台 | 把每个配置首次使用时的 JIT 编译算进了时间 | 每个配置连跑 3 次,丢掉第 1 次 | `bench_solver2.py` |
| 4.8 | 降低采样数省不了时间 | 每次求解约 0.25 s 是固定开销,与采样数几乎无关 | 直接用 2e6 采样 | `bench_clean.py` |
| 4.9 | 多 UE 一次求解显存爆掉 | 4 GB 显存,40 个 UE x 2e6 采样即 OOM | 分批求解 | `ntn_elevation_scan.py` |
| 4.10 | 整轮扫描被一个点打断 | 深阴影处 max_depth = 4 找不到任何路径,对空数组取 min 抛 ValueError | 零路径显式处理:n_full 记 0,其余记 NaN,由分析侧统计比例 | `fast_solver.lsp` |
| 4.11 | 批量 `np.stack` 时 KeyError | 材质占比只列出命中的材质,键集合随快照变化 | 所有材质都列出,未命中填 0 | `snapshot_pipeline.py`、`fast_solver.py` |
| 4.12 | 机制 / 材质占比落盘后丢失 | `np.savez` 会丢掉字典类型的字段 | 同时以 `mech_*`、`mat_*` 标量形式输出 | `snapshot_pipeline.aggregate` |
| 4.13 ⚠️ | 沥青的材质占比约 99%(真实约 5%) | 材质查表时把"该深度无交互"的哨兵值 4294967295 夹到最大的 object id(恰好是 asphalt) | 已修(`_mat_index`,回归测试 `test_mat_lut.py`);修复前存盘的 `mat_asphalt` 全部无效,fig21 不再画沥青 | `fast_solver.py`、`test_mat_lut.py` |
| 4.14 | 想用真实斜距做 RT,但时延精度不够 | float32 下 2 ms 量级的时延分辨率只有约 0.25 ns,约半个波长,会破坏相干叠加 | 代理卫星放在 20 km 处;绝对损耗、时延、Doppler 事后用斜距修正;相对量不受影响 | `sweep_proxy.py`、`slant_range.py` |

## 5. 估计器与统计

| # | 现象 | 原因 | 解决 | 相关 |
|---|---|---|---|---|
| 5.1 ⚠️ | 相关距离严重偏短(真值 10 m 只回收 2.51 m) | 一维轨迹逐条一阶去趋势,把长程相关一起减掉了 | 改用二维距离分箱 ACF + 全区域平面去趋势;先在真实坐标的合成场上验证估计器,再跑 RT | `validate_estimator.py`、`validate_geometry_2d.py` |
| 5.2 | 长相关距离回收不足 | 200 m 跨度时真值 20 m 只回收 0.73 倍 | 加跨度、保点数:400 x 400 m 区域,随机抽 1500 点(随机抽稀不损失精度) | `validate_span.py`、`validate_subsample.py` |
| 5.3 ⚠️ | 70° NLOS 给出 7.9 m,其实不可用 | 点对太少,多数 bin 作废,1/e 穿越是在相隔 14 m 的两个有效 bin 之间插值出来的 | 可信性闸门:10 m 内至少 3 个有效 bin,相邻有效 bin 间隔不超过 6 m,否则返回 NaN | `analyze_elev_sweep.py`、`audit_dcorr_bins.py` |
| 5.4 ⚠️ | LOS 状态场给出 3.0 m 的假相关距离 | P(LOS) = 0.01,2000 点里只有约 20 个 LOS,归一化因子 p(1−p) 把噪声放大 | 除点对数外,还检查少数态的样本数 | `analyze_kappa_azimuth.py` |
| 5.5 | 判为"双尺度"场 | 采样设计本身会让单尺度场也呈现两个"标度" | 用单尺度合成场做对照实验,结论撤回,场按单尺度处理 | `analyze_twoscale.py`、`diag_twoscale_control.py` |
| 5.6 | 相关距离可能被蒙特卡洛噪声压低 | 漫散射随机采样,同一位置换种子 LSP 也会抖动 | 比较换种子的抖动与相邻位置的差异,确认前者远小于后者 | `pretest_mc_noise.py` |
| 5.7 | 去趋势窗口越长,d_corr 越大 | 窗口长度本身决定测到的相关长度 | 用合成场对照区分估计器偏差与多尺度结构;正式结果用全区域平面去趋势 | `diag_detrend_window.py`、`diag_window_synth.py` |
| 5.8 | LOS 保持距离偏短 | 被行首、行尾截断的 run 系统性偏短(删失) | 只统计两端都在行内闭合的 run | `analyze_los_runlength.py` |
| 5.9 | K 因子被抬高约 13 dB | 把 2x2 四个极化分量的功率加在一起,交叉极化分量几乎全是漫散射 | K 只用单一极化(VV) | `analyze_k_factor.py` |
| 5.10 | 簇数顶到 128 | leader 聚类设了 128 个簇的上限,10-25° 有 36.7% 的快照封顶 | 封顶值视为删失,只报功率占比 ≥ 1% 的显著簇 | `cluster_tracking.py`、`analyze_axis_b_v2.py` |
| 5.11 | 簇数随算法变化很大 | 38.901 是生成式模型,没有规定识别簇的算法;三种算法差约 146% | 簇数只作方法学讨论,不作为与标准对比的数值 | `compare_clustering.py` |
| 5.12 | 高仰角的簇数无法解释 | 40 dB 窗内只剩约 18 条径 | 只看窗内 ≥ 500 条径的快照 | `run_clustering_batch.py` |
| 5.13 | 与 38.811 的互相关符号对不上 | 38.811 的 SF 是"增益"约定(NOTE 2),我们的 CL 是"损耗" | 涉及 SF / CL 的互相关先取反再比 | `ref_38811.py` 的 `cross()` |
| 5.14 | CL 均值与 38.811 差 13-17 dB | 部分来自口径差异:我们不设提取门限,NLOS 群体定义也不同 | 逐项排查后,CL 绝对值不报,只报趋势 | `diag_cl_population.py`、`diag_cl_threshold.py` |

## 6. 解读与表述

| # | 现象 | 原因 | 解决 |
|---|---|---|---|
| 6.1 | "约 60% 的建筑有 verified heights" | 60.7% 是"有 height 或 building:levels 至少其一",只有 13.7% 有 height | 改为分别报 13.7% / 47.3% / 39.3% |
| 6.2 | 把 OSM 标签、场景网格高度称为"实测" | 两者都不是测量 | "实测"只用于有外部测量来源的数据(BD TOPO 也只是参照库) |
| 6.3 | "巴黎楼高可信,无需误差带" | 39% 是 Blosm 默认值,比 BD TOPO 偏矮约 3.6 m;±4 m 可让 30-50° 的 LOS 概率变 ±9 个百分点 | 换 BD TOPO 高度后,50° 处的结论甚至反向;报 LOS 概率时附高度敏感度 |
| 6.4 | LOS Doppler 比 38.811 低 4% 被怀疑是误差 | 38.811 忽略了地球自转 | 用惯性系与自转系对比证明这是物理效应(`scene_audit/earth_rot.py`);"过境没正过天顶"的假设已否定 |
| 6.5 | 四城市 LOS 概率对比 | `city_plos.py` 有 bug(Paris1 给出 78.3%,应为 7.8%) | 结果不引用,bug 未修 |
| 6.6 | fig13 在 70° 混用了 LOS 与 NLOS 两种状态 | 状态切换阈值设在 70° | 待决定:截到 50°,或拆成两条线 |

## 7. 工具与代码维护

| # | 现象 | 原因 | 解决 |
|---|---|---|---|
| 7.1 | 文档字符串里写 Windows 路径导致语法错误 | 普通字符串里的 `\u`、`\S` 被当成转义 | 文档里的路径用 `/`;检查时把 SyntaxWarning 当作错误 |
| 7.2 | 批量替换在部分文件上不生效 | 一部分脚本是 CRLF 换行,一部分是 LF | 替换前按文件自身的换行格式处理,并检查有没有混用 |
| 7.3 | 想确认"只改了注释"却无从证明 | — | 改前备份,改后把每个文件去掉文档字符串的语法树与备份逐一比对 |
| 7.4 | MATLAB 脚本之间颜色变量冲突 | `ntn_colors.m` 用了 `global C` | 改为普通结构体 `C = struct();` |

---

## 通用经验

1. **新场景先跑 `verify_scene.py`,新估计器先跑合成场验证。** 2.3–2.5、5.1 这几类问题都是"能跑但结果错"。
2. **任何统计量都要配一个对照。** 包括合成场、换种子、换算法、换数据源。5.5、5.11、6.3 都是对照实验推翻了原先的结论。
3. **长扫描之前先做小规模预试。** 包括计时、显存、零路径点、键集合是否一致(4.5–4.11)。
4. **结果文件只存标量和数组。** 不要依赖字典;逐路径数据如果以后可能要用,就落盘(轴 B v2 没存,聚类对比只好重跑)。
5. **代码放在项目目录里,不放临时目录(1.4)。**
