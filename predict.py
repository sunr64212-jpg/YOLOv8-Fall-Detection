import os
import cv2
from ultralytics import YOLO

# ================= 配置区域 =================
# 自动指向你训练好的最佳模型
# 如果你之后重新训练了，记得修改这个路径
MODEL_PATH = r"E:\falldataset_yolo\runs\detect\runs\train\fall_detect_v1\weights\best.pt"

# 置信度阈值 (0.5 表示只有 50% 以上把握才画框，防止误报)
CONF_THRESHOLD = 0.5


# ===========================================

def get_file_path(prompt_text):
    """
    辅助函数：获取用户输入的文件路径，并处理 Windows 的引号问题
    """
    path = input(prompt_text).strip()
    # 很多人复制路径时会带双引号 (例如 "C:\path\to\image.jpg")，需要去掉
    path = path.replace('"', '').replace("'", "")

    if not os.path.exists(path):
        print(f"❌ 错误：找不到文件 -> {path}")
        return None
    return path


def main():
    # 1. 加载模型
    if not os.path.exists(MODEL_PATH):
        print(f"❌ 严重错误：找不到模型文件 -> {MODEL_PATH}")
        print("请检查路径是否正确，或者是否已经完成了训练。")
        return

    print(f"🔄 正在加载模型: {MODEL_PATH} ...")
    try:
        model = YOLO(MODEL_PATH)
        print("✅ 模型加载成功！")
    except Exception as e:
        print(f"❌ 模型加载失败: {e}")
        return

    # 2. 显示功能菜单
    while True:
        print("\n" + "=" * 30)
        print("   🏃‍♂️ 行人摔倒检测系统 v1.0")
        print("=" * 30)
        print(" [1] 检测单张图片 (Image)")
        print(" [2] 检测视频文件 (Video)")
        print(" [3] 打开摄像头实时检测 (Webcam)")
        print(" [q] 退出程序 (Quit)")
        print("=" * 30)

        choice = input("👉 请输入选项 (1/2/3/q): ").lower()

        if choice == '1':
            # --- 图片模式 ---
            path = get_file_path("📂 请输入图片文件的完整路径: ")
            if path:
                print("🚀 正在推理中...")
                # save=True 会把结果保存在 runs/detect/predict 文件夹下
                results = model.predict(path, conf=CONF_THRESHOLD, show=True, save=True)
                print("✅ 检测完成！按任意键关闭图片窗口...")
                # 必须加这两行，否则图片窗口会一闪而过
                cv2.waitKey(0)
                cv2.destroyAllWindows()

        elif choice == '2':
            # --- 视频模式 ---
            path = get_file_path("🎬 请输入视频文件的完整路径: ")
            if path:
                print("🚀 正在处理视频 (按 'q' 键中断)...")
                # 视频通常不需要 cv2.waitKey(0)，因为播放完自动结束
                results = model.predict(path, conf=CONF_THRESHOLD, show=True, save=True)
                print(f"✅ 视频处理完成。结果已保存。")

        elif choice == '3':
            # --- 摄像头模式 ---
            print("📷 正在打开摄像头...")
            print("⚠️  注意：点击视频窗口并按 'q' 键可退出实时检测")

            # source='0' 代表系统默认摄像头
            # stream=True 使用生成器模式，更节省内存
            results = model.predict(source='0', conf=CONF_THRESHOLD, show=True, stream=True)

            for r in results:
                # 这里不需要写额外逻辑，model.predict 会自动处理窗口刷新
                # 只要循环在跑，摄像头就会一直开着
                pass
            print("✅ 摄像头已关闭。")

        elif choice == 'q':
            print("👋 再见！")
            break

        else:
            print("❌ 无效选项，请重新输入。")


if __name__ == "__main__":
    main()