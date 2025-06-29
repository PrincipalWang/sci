import os
from PIL import Image

# 定义标记图片目录和输出目录
marks_dir = "C:/tt100k_2021/tt100k_2021/marks"
images_dir = "images"
output_dir = "changed"
if not os.path.exists(output_dir):
    os.makedirs(output_dir)

cls_to_mark = {
    0: "i1", 1: "i2", 2: "i3", 3: "i4", 4: "i5", 5: "i6", 6: "i7", 7: "i8",
    8: "i9", 9: "i10", 10: "i11", 11: "i12", 12: "i13", 13: "i14", 14: "i15",
    15: "il50", 16: "ip", 17: "p1", 18: "p2", 19: "p3", 20: "p4", 21: "p5",
    22: "p6", 23: "p7", 24: "p8", 25: "p9", 26: "p10", 27: "p11", 28: "p12",
    29: "p13", 30: "p14", 31: "p15", 32: "p16", 33: "p17", 34: "p18", 35: "p19",
    36: "p20", 37: "p21", 38: "p22", 39: "p23", 40: "p24", 41: "p25", 42: "p26",
    43: "p27", 44: "p28", 45: "p29", 46: "pa10", 47: "pb", 48: "pc", 49: "pd",
    50: "pe", 51: "pg", 52: "ph3.5", 53: "pl40", 54: "pm10", 55: "pn", 56: "pne",
    57: "pnl", 58: "pr40", 59: "ps", 60: "pw3", 61: "w1", 62: "w2", 63: "w3",
    64: "w4", 65: "w5", 66: "w6", 67: "w7", 68: "w8", 69: "w9", 70: "w10",
    71: "w11", 72: "w12", 73: "w13", 74: "w14", 75: "w15", 76: "w16", 77: "w17",
    78: "w18", 79: "w19", 80: "w20", 81: "w21", 82: "w22", 83: "w23", 84: "w24",
    85: "w25", 86: "w26", 87: "w27", 88: "w28", 89: "w29", 90: "w30", 91: "w31",
    92: "w32", 93: "w33", 94: "w34", 95: "w35", 96: "w36", 97: "w37", 98: "w38",
    99: "w39", 100: "w40", 101: "w41", 102: "w42", 103: "w43", 104: "w44", 105: "w45",
    106: "w46", 107: "W47", 108: "w48", 109: "w49", 110: "w50", 111: "w51", 112: "w52",
    113: "w53", 114: "w54", 115: "w55", 116: "w56", 117: "w57", 118: "w58", 119: "w59",
    120: "w60", 121: "w61", 122: "w62", 123: "w63", 124: "w64", 125: "w65", 126: "w66",
    127: "w67", 128: "ph5", 129: "pl60", 130: "pcl", 131: "pl50", 132: "pcr", 133: "pl5",
    134: "ph4.5", 135: "pl80", 136: "pl30", 137: "i4l", 138: "i2r", 139: "pl35",
    140: "pw3.2", 141: "pm20", 142: "pbp", 143: "pl120", 144: "il100", 145: "il60"
}

# 加载标记图片
marks = {}
for filename in os.listdir(marks_dir):
    if filename.endswith(".png"):
        mark_name = filename.split(".")[0]
        mark_image = Image.open(os.path.join(marks_dir, filename)).convert("RGBA")
        marks[mark_name] = mark_image
        # output_path = os.path.join(output_dir, filename)
        # marks[mark_name].convert("RGB").save(output_path, "JPEG")

# 处理每张图片和对应的注释文件
for filename in os.listdir(images_dir):
    if filename.endswith(".jpg"):
        image_path = os.path.join(images_dir, filename)
        annotation_path = os.path.join(images_dir, filename.replace(".jpg", ".txt"))

        # 打开原始图片
        image = Image.open(image_path).convert("RGBA")

        # 读取注释文件
        with open(annotation_path, "r") as f:
            annotations = f.readlines()

        # 遍历注释并添加标记
        for annotation in annotations:
            parts = annotation.strip().split()
            cls = int(parts[0])
            xmin = int(parts[1])
            ymin = int(parts[2])
            xmax = int(parts[3])
            ymax = int(parts[4])

            # 获取对应的标记图片
            mark_name = cls_to_mark.get(cls)
            mark_image = marks.get(mark_name)
            if mark_image:
                mark_resized = mark_image.resize((xmax - xmin, ymax - ymin))
                image.paste(mark_resized, (xmin, ymin), mark_resized)

        # 保存修改后的图片
        output_path = os.path.join(output_dir, filename)
        image.convert("RGB").save(output_path, "JPEG")

print("处理完成。")
