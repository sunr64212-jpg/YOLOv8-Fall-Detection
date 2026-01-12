# YOLOv8-Fall-Detection (基于 YOLOv8 的行人摔倒检测系统)

![Python](https://img.shields.io/badge/Python-3.8-blue) ![YOLOv8](https://img.shields.io/badge/Model-YOLOv8-green)

## 📖 项目介绍
这是一个基于 YOLOv8 的计算机视觉项目，旨在识别视频流或图像中的行人摔倒行为。该项目实现了从数据准备、模型训练到推理应用的全流程。

主要特点：
- 使用 **YOLOv8n** 模型进行迁移训练。
- 实现了针对摔倒场景的数据集清洗与划分。
- 包含基于 PyQt/OpenCV 的交互式推理工具。
- 在测试集上达到了 **mAP@0.5 = 0.90** 的精度。
- 程序支持以下模式：

[1] 图片检测

[2] 视频文件检测

[3] 实时摄像头检测


## 🛠️ 环境安装

1. 克隆仓库：
```bash
git clone [https://github.com/你的用户名/你的仓库名.git](https://github.com/你的用户名/你的仓库名.git)
cd 你的仓库名
```


## 🤝 致谢
感谢 Ultralytics 提供的 YOLOv8 框架。

感谢 bond007 的开源falldataset数据集
数据集链接 https://link.gitcode.com/i/3ffc160648546613d107cc3201e73281?uuid_tt_dd=10_28835444760-1767872607627-885369&isLogin=1&from_id=142002636