# 基于 reference_640 的混合尺寸切片实验

独立入口 `mixed_slices.py`，不导入跟踪器、不跳帧、不进行在线更新。原 `tracktworoi.py` 保留。

## 现有功能与复用

`mixed_slice/fusion.py` 从当前 `tracktworoi.py` 提取无入口副作用的融合函数：边缘截断标记、碎片拼接/过滤、同类别多边形 IOS NMM、ProbIoU NMS、跨类别 IOS NMM。保留原策略，增加来源窗口传播与不改变几何结果的包围盒快速排除。模型继续由项目内 Ultralytics `YOLO` 加载。

原跟踪脚本的重叠率/输入尺寸不等于本实验配置；本实验统一使用 overlap=0.25、输入640、相同融合参数。已恢复原跟踪脚本的短边过滤：原图尺度短边小于20像素的预测在截断处理、拼接和NMM之前丢弃；五种方案完全一致。原始窗口缓存保留未过滤预测，融合后的reference_640执行过滤。类别尺寸先验来自原脚本，可在配置中修改，未针对本视频重新拟合。

旧的`mixed_slices_0037_roi_recall`实验使用短边阈值0，保留了部分碎片框，仅作历史记录；修正后输出到`mixed_slices_0037_roi_frag20`，不能直接沿用旧漏检数。`test_tracking_fragment_filter_and_fusion_parity`验证短边阈值边界，并用原tracktworoi函数定义核对迁移后融合输出。

## 运行（PowerShell）

```powershell
Set-Location D:\yolo26-tracking
& 'D:\anaconda\envs\YOLOv8-Deepsort\python.exe' -m unittest test_mixed_slices -v
& 'D:\anaconda\envs\YOLOv8-Deepsort\python.exe' mixed_slices.py smoke
& 'D:\anaconda\envs\YOLOv8-Deepsort\python.exe' mixed_slices.py all
& 'D:\anaconda\envs\YOLOv8-Deepsort\python.exe' mixed_slices.py run
```

`smoke`：单独的 `_smoke` 输出目录，2校准+2验证帧与连续3帧检测及预览。`all`：40校准+20验证，不自动跑完整视频。`run`：读取验证后 `deployment_layout.json` 并处理视频所有帧。也可以分别执行 `calibrate`、`validate`；`run --layout <layout.json>` 指定冻结布局。`--config <json>` 切换配置。

默认视频 `E:\DJI\112_roi.mp4`，模型 `runs\obb\exp_yolo26-3\weights\best.pt`，不是轻量化模型。实际分辨率、帧数、FPS均读取文件。该视频25515帧、29.97 FPS，约14.2分钟，不是两分钟素材。

### 0037视频的ROI召回优先实验

使用`--config mixed_slices_0037_roi.json`。读取同名`_roi.json`，mode=1区域取并集，再扣除mode=2区域，原图坐标不缩放。ROI外采用与跟踪脚本一致的101核模糊、51核羽化；推理前不画ROI线。融合前后按中心点过滤ROI外框，仍完整覆盖原图，不通过跳过ROI外窗口改变切片数量比较。ROI文件内容摘要计入缓存身份，ROI预处理计入完整检测耗时。

此配置按用户要求优先保留目标：`center_error_px=null`取消中心误差硬门槛，`quality_iou=match_iou=0.5`，总体保留率目标0.99、最差单帧0.95。中心误差仍报告。主指标保留同类别一对一匹配，额外报告不限类别几何匹配的未匹配数量和类别变化，不将全部同类别未匹配都解释为实际漏车。

```powershell
& 'D:\anaconda\envs\YOLOv8-Deepsort\python.exe' mixed_slices.py all --config mixed_slices_0037_roi.json
& 'D:\anaconda\envs\YOLOv8-Deepsort\python.exe' export_slice_samples.py outputs/mixed_slices_0037_roi_recall
& 'D:\anaconda\envs\YOLOv8-Deepsort\python.exe' analyze_slice_misses.py outputs/mixed_slices_0037_roi_recall
```

升级ROI/匹配实现后，旧实验输出保留可读，但旧manifest的源码摘要与新版不同；旧输出不能直接用于新版继续运行，应选择新的output目录重跑。

## 参数与质量含义

配置：`mixed_slices_config.json`。推理阈值、batch、FP16选项、切片/整图数量保护、抽帧/随机种子、质量阈值、搜索预算和融合参数均集中配置。默认单切片max_det=2000，同时修改YOLO26检测头内部top-k；达到上限直接报错，不能悄悄截断。整图默认无数量限制。

匹配：同类别且精确多边形旋转IoU≥0.5；匈牙利匹配先最大化匹配数量，再最大化总IoU。融合仍沿用项目ProbIoU策略，不能把融合阈值和评估旋转IoU混淆。

质量默认：总体保留率≥0.99、总体定位达标保留率≥0.99、每帧定位达标保留率≥0.95。定位达标指中心误差≤5原图像素且旋转IoU≥0.7。全部是初始实验阈值，5像素是临时默认，未经最优性验证。中心误差和IoU统计针对已匹配目标；未匹配单独报告，不能靠低中心误差掩盖漏检。新增检测不是人工确认的误检。

## 搜索与复现

默认12个连续时间块，分散留出4块验证，其余8块校准；每块内部按层随机抽样，固定seed=42。搜索只读取校准帧。

从全图1280布局开始，问题目标聚集生成可跨网格边界的960候选，随后采用已有640基准网格补充。候选吸附、上下文、数量、接受次数、总次数/分阶段次数及时间预算可配置。每次组合变化重新融合原始预测，以净新增定位达标目标/估计单窗口推理开销选择；估计开销是启发式，不保证完整融合耗时下降。最终真实验证计时才判定是否加速。

逐个尝试删除所有尺寸窗口；每次删除必须保持矩形并集覆盖全图且满足质量约束，并重新融合评估。迭代至单窗口删除无法继续，不宣称全局最优。删除阶段独立于补充搜索预算。未达标回退完整640。验证后若未达标，另存640部署回退文件，不反向使用验证集优化。

重复原命令恢复。原始预测、候选评价、搜索阶段、验证测量、视频已完成帧均持久化。候选中断可重建当前轮最佳项；已完成真实验证测量会复用，日志中的real inference表示来源为真实推理，不表示恢复时重复推理。若要重新测速，请使用新的output目录。

缓存身份包含模型/视频完整SHA256、帧号与像素摘要、窗口坐标/尺寸/有效区域、推理参数、库版本和实现源代码摘要。配置或源代码改变必须换output目录，防止混用旧实验。不要手工修改manifest、layout或缓存；单个输出目录禁止多进程同时写入。

## 坐标与输出

框 `xywhr=[cx,cy,w,h,r]`：原视频像素坐标，角度为弧度；`points`为四角点，`cls/conf/sources`为类别/置信度/来源窗口ID。采用Ultralytics/OpenCV的同一旋转矩形几何约定，不将框角度解释为车辆朝向。模型已将letterbox还原到原切片，适配器只加窗口偏移，禁止再次按640缩放。小图右/下填充114，中心落在无效填充区的预测过滤；边界框可跨出图像，不强行裁成非矩形。

默认结果目录 `outputs/mixed_slices_112_v1/`：

- `manifest.json`、`samples.json`：输入身份与实际零起始帧号、时间块归属。
- `reference_640/*.json`：融合后的基准，明确标记校准/验证；不是人工标注。
- `cache/`：原始窗口预测（未融合，含来源/有效区域）。
- `search_state.json`、`candidate_trials.json`、`search_trials/`、`selection_log.jsonl`：恢复点、各组合指标、候选增益及删除记录。
- `layout.json`：校准冻结布局；`deployment_layout.json`：验证后建议部署布局。
- `calibration_metrics.json`、`validation_trials/`、`validation.json`、`validation.csv`：逐帧/总体质量、未匹配和定位问题坐标、新增框、各方案真实耗时。
- `layout.png`、`calibration_problems.png`、`validation_problems.png`：布局及问题位置图，红色未匹配、橙色定位不达标。
- `REPORT.md`：实测报告。回退时另存`search_attempt_before_fallback.json`与`search_attempt_problems.png`，避免最终640自比较的空白问题图掩盖搜索失败原因。可用`python summarize_mixed_slices.py <结果目录>`重新生成报告。
- `offline_cost.json`：已正常完成的离线会话耗时（包括推理/搜索/I/O）。异常退出前尚未写入的离线会话时间不计入，重新运行耗时另记，报告应注明中断。
- `video_detections/00000000.json`等及最终`detections.jsonl`：正式逐帧融合结果；`state.json`保存完成帧数和累计耗时，可恢复。冒烟结果在`video_smoke/`并附PNG预览。

## 测速口径

**最新用户指定口径优先于下面的历史完整计时说明**：validation.json/CSV中的平均耗时仅统计真实模型调用（含其内部预处理/后处理）与坐标映射、结果传回CPU；ROI处理、裁剪、融合、解码和I/O全部不计入此指标。每次同步CUDA，完整处理时间另存每帧validation_trials中的full_pipeline_seconds。优化加速结论也只针对这一指定口径，不能称为整段视频加速。

五方案固定模型、640输入、阈值、融合、batch与精度，先预热，每个验证帧循环轮换方案顺序，默认每方案重复2次。检测计时真实调用模型且GPU前后同步，包括裁剪、预处理、推理、映射和融合，排除解码、可视化、缓存读写和结果保存。原始预测缓存只服务校准及基准生成，不替代计时推理。

正式视频另计含解码、逐帧保存、中间恢复点和最终JSONL汇总的处理时间；不含模型启动/预热及最后一次state文件写入。`offline_plus_video_seconds`将离线开销与这一处理时间相加。只有完整视频完成才可称为整段实测总耗时；冒烟3帧不能外称完整视频测试。断点恢复已完成帧不重算，进程中断后的未记录时间可能丢失。

`optimization_success`必须同时满足独立验证质量、实测快于640以及窗口数减少。该指标只是相对reference_640的一致性和速度，不是相对人工标注的检测精度，也不是跟踪MOTA。
