# 固定翼无人机侦察与打击

2026中国大学生飞行器设计创新大赛 — 固定翼无人机察打一体项目

## 目录结构

```
├── code/           # 源代码
│   ├── config/     # 配置文件（mission_config.yaml）
│   ├── docs/       # 理论文档
│   ├── mission/    # 任务模块
│   ├── models/     # 模型相关
│   ├── scripts/    # 脚本
│   ├── sim/        # 仿真
│   └── vision/     # 计算机视觉
├── docx/           # 竞赛文档与附件
└── requirements.txt
```

## 技术栈

- **视觉识别**: OpenCV + YOLOv8 + EasyOCR
- **飞控通信**: MAVLink (pymavlink) / 串口通信 (pyserial)
- **仿真**: Pygame
- **深度学习**: PyTorch / TorchVision / Ultralytics
- **数据处理**: NumPy / SciPy / Matplotlib

## 环境配置

```bash
pip install -r requirements.txt
```
