# 实验 A：只替换颈部两处下采样

入口：`train_mobilenetv4_gsconv_a.py`。不启动训练可直接阅读配置。

仅模型第12、15层 Conv 换成 GSConv，输出通道仍为96和128；主干、C3k2、SPPF、C2PSA、三尺度融合和 OBB26 头保持原样。不加入 VoVGSCSP。

GSConv依据官方实现的普通卷积、5×5逐通道卷积和通道重排结构：
https://github.com/AlanLi1997/slim-neck-by-gsconv/blob/master/gsconv-yolov5/models/common.py
激活沿用本项目SiLU，未换成官方旧YOLOv5代码中的Mish，避免额外改变激活变量。

训练参数读取 `runs/obb/exp_yolo26_mobilenetv4/args.yaml`，使用实际历史参数而非推测的默认值。训练前保存该文件快照。沿用基线YOLO(YAML)构建方式，不加载已训练的baseline best.pt，不额外增加预训练优势。数据文件路径相同不代表数据内容永远不变；比较时仍需保持数据和划分不变。

每次输出到独立目录 `runs/obb/exp_yolo26_mobilenetv4_gsconv_A_时间戳`，不会覆盖历史运行。

- `weights/best.pt`、`weights/last.pt`：训练器正常保存的最佳和最后权重。
- `results.csv`、训练及验证图：每轮损失、验证指标和训练器图表。
- `args.yaml`：训练器实际参数；`requested_args.yaml`：入口传入参数。
- `experiment.json`、`experiment_sources/`：结构说明、环境、源文件快照和SHA256、基线results.csv副本。
- `console.log`：终端及框架日志。
- `final_metrics.json`：正常结束后的验证指标。
- `run_status.json`：运行状态与总耗时；异常退出时保留已生成结果。强制结束进程或断电不能保证最终状态文件写出。

检查结果见 `outputs/gsconv_A_validation/validation.json`：基线3285040参数，A为3204896，减少80144（约2.44%）；两处下采样合计166336→86192。通过640/960/1280 GPU前向、批量2奇数空间尺寸及GSConv反向梯度检查。参数减少不代表已证实推理加速，精度和真实延迟需训练后测量。

启动：
```powershell
& 'D:\anaconda\envs\YOLOv8-Deepsort\python.exe' 'D:\yolo26-tracking\train_mobilenetv4_gsconv_a.py'
```
