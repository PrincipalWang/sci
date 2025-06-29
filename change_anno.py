import os
from PIL import Image

# 定义图片和注释文件目录
images_dir = "images"
output_dir = "changed"
if not os.path.exists(output_dir):
    os.makedirs(output_dir)

# 处理每个图片文件和对应的注释文件
for filename in os.listdir(images_dir):
    if filename.endswith(".jpg"):
        image_path = os.path.join(images_dir, filename)
        annotation_path = os.path.join(images_dir, filename.replace(".jpg", ".txt"))

        # 打开图片获取其尺寸
        with Image.open(image_path) as img:
            width, height = img.size

        # 读取注释文件
        with open(annotation_path, "r") as f:
            annotations = f.readlines()

        # 转换注释为相对坐标
        relative_annotations = []
        for annotation in annotations:
            parts = annotation.strip().split()
            cls = int(parts[0])
            xmin = int(parts[1])
            ymin = int(parts[2])
            xmax = int(parts[3])
            ymax = int(parts[4])

            # 计算相对坐标
            xmin_rel = xmin / width
            ymin_rel = ymin / height
            xmax_rel = xmax / width
            ymax_rel = ymax / height

            # 生成相对坐标的注释行
            relative_annotation = f"{cls} {xmin_rel:.6f} {ymin_rel:.6f} {xmax_rel:.6f} {ymax_rel:.6f}\n"
            relative_annotations.append(relative_annotation)

        # 保存相对坐标的注释文件
        output_annotation_path = os.path.join(output_dir, filename.replace(".jpg", ".txt"))
        with open(output_annotation_path, "w") as f:
            f.writelines(relative_annotations)

print("注释文件转换完成。")
