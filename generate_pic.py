import os
import random
from PIL import Image, ImageDraw

# 创建输出目录
output_dir = "images"
if not os.path.exists(output_dir):
    os.makedirs(output_dir)

# 生成2000张图片和对应的标注文件
for i in range(100000, 103000):
    # 打开原始图片
    image = Image.open("ai_image.jpg")
    draw = ImageDraw.Draw(image)

    # 随机生成一个bbox
    width, height = image.size
    xmin = random.randint(0, width - 50)
    ymin = random.randint(0, height - 50)
    xmax = xmin + random.randint(30, 50)
    ymax = ymin + random.randint(30, 50)

    # 随机生成一个类别（0~127）
    cls = random.randint(0, 145)

    # 保存图片
    image_path = os.path.join(output_dir, f"{i}.jpg")
    image.save(image_path)

    # 保存标注文件
    annotation_path = os.path.join(output_dir, f"{i}.txt")
    with open(annotation_path, "w") as f:
        f.write(f"{cls} {xmin} {ymin} {xmax} {ymax}\n")

# 打包成压缩文件
import shutil

shutil.make_archive("images_and_annotations", 'zip', output_dir)
