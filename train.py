from ultralytics import YOLO
import torch
import os


def main():
    # 1. 硬件检查 (技术能力锻炼：了解你的算力环境)
    device = '0' if torch.cuda.is_available() else 'cpu'
    if device == '0':
        gpu_name = torch.cuda.get_device_name(0)
        print(f"🚀 检测到 GPU: {gpu_name}，火力全开！")
    else:
        print("⚠️ 未检测到 GPU，将使用 CPU 训练。速度会很慢，建议去云端 (Colab/AutoDL) 跑。")

    # 2. 加载模型
    # yolov8n.pt 是预训练权重，会自动下载
    # 第一次训练建议用 nano (n) 版本，速度快，适合调试 pipeline
    model = YOLO('yolov8n.pt')

    # 3. 开始训练 (关键参数解析)
    # data: 指向你的 yaml 文件
    # epochs: 训练轮次。5000张图，建议先跑 50 轮看效果。
    # batch: 显存够大(8G+)就设 16 或 32，不够就设 8 或 4。-1 为自动检测。
    # imgsz: 图片大小，默认 640。
    # project/name: 定义日志保存路径，方便回溯。
    print("开始训练...")
    try:
        results = model.train(
            data='yolo_falldataset/data.yaml',  # 指向你的配置文件
            epochs=50,  # 训练轮数
            imgsz=640,  # 输入图片大小
            batch=8,  # 批次大小 (如果显存爆了报错 CUDA OOM，把这个改小)
            device=device,  # 指定设备
            project='runs/train',  # 结果保存在 runs/train/
            name='fall_detect_v1',  # 本次实验名字
            workers=4,  # 数据加载线程数，Windows下如果报错设为0
            exist_ok=True,  # 如果同名文件夹存在，覆盖它（方便调试）
            pretrained=True,  # 使用预训练权重
            optimizer='auto',  # 自动选择优化器 (SGD/AdamW)
            verbose=True
        )
        print("✅ 训练完成！")
        print(f"模型结果保存在: {results.save_dir}")

    except Exception as e:
        print(f"❌ 训练发生错误: {e}")
        print("如果是内存不足(OOM)，请尝试将 batch 参数改小，例如 batch=4")


if __name__ == '__main__':
    # Windows 下多进程必须放在 if __name__ == '__main__': 之下
    main()