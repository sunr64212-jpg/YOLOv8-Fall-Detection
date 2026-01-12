import os
import shutil
import random
from tqdm import tqdm

# ================= 核心配置区域 (请仔细核对) =================

# 1. 这里填你的【图片】所在的完整绝对路径
# 注意：字符串前加 r 是为了防止 Windows 路径中的斜杠被转义
SOURCE_IMAGES_DIR = r"E:\falldataset_yolo\falldataset\img"

# 2. 如果你的 txt 标签和图片在同一个文件夹，就保持和上面一样
# 如果标签在另一个文件夹（比如 labels），请修改下面这行
SOURCE_LABELS_DIR = r"E:\falldataset_yolo\falldataset\txt"

# 3. 输出路径
OUTPUT_DIR = r"E:\falldataset_yolo\yolo_falldataset"


# ==========================================================

def check_structure():
    """检查路径是否正确"""
    if not os.path.exists(SOURCE_IMAGES_DIR):
        print(f"❌ 错误：找不到图片目录: {SOURCE_IMAGES_DIR}")
        return False

    # 尝试列出前几个文件看看
    files = os.listdir(SOURCE_IMAGES_DIR)
    images = [f for f in files if f.lower().endswith(('.jpg', '.jpeg', '.png'))]

    if len(images) == 0:
        print(f"⚠️ 警告：在 {SOURCE_IMAGES_DIR} 下没有找到图片！")
        print(f"   该目录下现有的内容: {files[:5]} ...")
        print("   -> 请检查图片是否在子文件夹里？比如 'images' 或 'JPEGImages'？")
        return False

    print(f"✅ 成功检测到 {len(images)} 张图片。准备开始处理...")
    return True


def split_dataset():
    if not check_structure():
        return

    # 1. 准备输出目录
    for split in ['train', 'val', 'test']:
        os.makedirs(os.path.join(OUTPUT_DIR, split, 'images'), exist_ok=True)
        os.makedirs(os.path.join(OUTPUT_DIR, split, 'labels'), exist_ok=True)

    # 2. 获取图片列表
    images = [f for f in os.listdir(SOURCE_IMAGES_DIR) if f.lower().endswith(('.jpg', '.jpeg', '.png'))]
    random.seed(42)
    random.shuffle(images)

    train_end = int(len(images) * 0.8)
    val_end = train_end + int(len(images) * 0.1)

    print("正在复制文件，请稍候...")

    missing_labels = 0

    for i, img_name in tqdm(enumerate(images), total=len(images)):
        if i < train_end:
            split = 'train'
        elif i < val_end:
            split = 'val'
        else:
            split = 'test'

        # 构建源路径
        src_img_path = os.path.join(SOURCE_IMAGES_DIR, img_name)

        # 寻找对应的 txt
        # 假设标签文件名和图片名一致，只是后缀不同
        label_name = os.path.splitext(img_name)[0] + ".txt"
        src_label_path = os.path.join(SOURCE_LABELS_DIR, label_name)

        if os.path.exists(src_label_path):
            shutil.copy(src_img_path, os.path.join(OUTPUT_DIR, split, 'images', img_name))
            shutil.copy(src_label_path, os.path.join(OUTPUT_DIR, split, 'labels', label_name))
        else:
            missing_labels += 1
            # 如果没有标签，通常这张图也不要用于训练，否则会变成“背景图”（负样本）
            # 这里我们选择跳过，或者你可以选择仅复制图片
            # print(f"跳过无标签图片: {img_name}")

    print(f"\n🎉 处理完成！")
    print(f"数据已保存在: {OUTPUT_DIR}")
    if missing_labels > 1000:
        print(f"⚠️ 注意: 有 {missing_labels} 张图片因为找不到对应的 TXT 标签而被跳过。")
        print("   如果这个数字很大，请检查 SOURCE_LABELS_DIR 设置是否正确。")


if __name__ == "__main__":
    split_dataset()