import os
from tqdm import tqdm

# 数据集根目录
DATASET_DIR = r"E:\falldataset_yolo\yolo_falldataset"


def fix_label_files():
    # 遍历 train, val, test 文件夹
    for split in ['train', 'val', 'test']:
        label_dir = os.path.join(DATASET_DIR, split, 'labels')
        if not os.path.exists(label_dir):
            continue

        print(f"正在处理 {split} 集的标签...")

        # 获取该目录下所有 txt 文件
        files = [f for f in os.listdir(label_dir) if f.endswith('.txt')]

        count_fixed = 0
        for file_name in tqdm(files):
            file_path = os.path.join(label_dir, file_name)

            # 读取内容
            with open(file_path, 'r') as f:
                lines = f.readlines()

            new_lines = []
            modified = False

            for line in lines:
                parts = line.strip().split()
                if len(parts) > 0:
                    class_id = parts[0]
                    # 核心逻辑：如果检测到 ID 是 '1'， 强行改成 '0'
                    if class_id == '1':
                        parts[0] = '0'
                        new_line = " ".join(parts) + "\n"
                        new_lines.append(new_line)
                        modified = True
                    else:
                        new_lines.append(line)  # 如果本来就是 0 或者其他，保持原样

            # 如果有修改，才写回文件
            if modified:
                with open(file_path, 'w') as f:
                    f.writelines(new_lines)
                count_fixed += 1

        print(f"✅ {split} 集处理完成：修正了 {count_fixed} 个文件。")


if __name__ == "__main__":
    fix_label_files()