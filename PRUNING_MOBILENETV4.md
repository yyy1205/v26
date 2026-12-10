# MobileNetV4 OBB 通道剪枝

已生成候选权重：`runs/obb/prune_mobilenetv4_20/pruned.pt`。原始 `best.pt` 未修改。

本方案只剪 UniversalInvertedBottleneckBlock 的内部扩展通道，同时裁剪对应的 BN、深度卷积和投影卷积输入。按折叠 BN 缩放后的扩展卷积权重幅值排序，保留通道数向上对齐到 8。模块输入输出宽度保持不变。

`--ratio 0.2` 表示这些内部通道的目标剪枝比例，不是全模型参数减少 20%。这是保守的局部结构化剪枝，尚未覆盖 neck 和检测头。

## 已完成检查

| 指标 | 原始模型 | 剪枝候选 |
|---|---:|---:|
| 参数量 | 3,285,040 | 3,085,352 |
| 640 输入理论 GFLOPs（本地 profiler） | 5.4679 | 5.1450 |
| 权重文件字节数 | 7,118,867 | 6,716,570 |

参数减少 6.08%，理论计算量减少约 5.90%。实际延迟需在相同硬件和推理后端测量。

通过 640×640 前向推理、保存重载、专用 trainer 保留结构，以及合成 OBB 标注的损失计算和反向传播检查。合成数据检查仅验证可训练性，不代表检测精度。尚未进行完整验证集评估或精度恢复微调。

## 微调已有候选

在项目根目录 PowerShell 执行：

```powershell
& 'D:\anaconda\envs\YOLOv8-Deepsort\python.exe' prune_mobilenetv4_obb.py --weights runs/obb/prune_mobilenetv4_20/pruned.pt --finetune-only --epochs 50
```

默认使用 `obb.yaml`，640 输入，batch 16，GPU 0，SGD，初始学习率 0.001。默认关闭 AMP；显存不足可加 `--batch 8`。训练输出在 `runs/obb/prune_mobilenetv4_20/finetune/`（重名时自动递增）。使用训练后 `weights/best.pt` 进行最终比较。

**微调必须使用此脚本的 PrunedOBBTrainer。** 当前项目常规 `YOLO(...).train()` 会按原始 YAML 重建模型，不能保证保留剪枝结构。推理可以正常 `YOLO('.../pruned.pt')` 加载。该脚本用于单设备、新一轮微调，不提供断点恢复入口。

## 另建剪枝实验并对比完整验证集

```powershell
& 'D:\anaconda\envs\YOLOv8-Deepsort\python.exe' prune_mobilenetv4_obb.py --ratio 0.2 --output runs/obb/prune_mobilenetv4_20_eval --validate
```

验证结果存入新实验目录的 `validation.json`。加 `--finetune` 可在验证后继续微调。完整验证包含原始模型和剪枝候选各一次推理。已有候选文件不会被覆盖，请为每个实验指定新的 `--output`。

部署前比较原始、剪枝未微调、剪枝微调后模型的 mAP50–95、各类别召回率和相同推理设置下的延迟，尤其关注小目标和 truck/bus 类别。当前候选尚不能判定优于原模型。
