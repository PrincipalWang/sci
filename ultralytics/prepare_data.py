import json
import os
import random
from shutil import copyfile
from PIL import Image

# Update the classes based on the provided JSON file
classes=['i1', 'i2', 'i3', 'i4', 'i5', 'i6', 'i7', 'i8', 'i9', 'i10',
         'i11', 'i12', 'i13', 'i14', 'i15', 'il50', 'ip', 'p1', 'p2',
         'p3', 'p4', 'p5', 'p6', 'p7', 'p8', 'p9', 'p10', 'p11', 'p12',
         'p13', 'p14', 'p15', 'p16', 'p17', 'p18', 'p19', 'p20', 'p21',
         'p22', 'p23', 'p24', 'p25', 'p26', 'p27', 'p28', 'p29', 'pa10',
         'pb', 'pc', 'pd', 'pe', 'pg', 'ph3.5', 'pl40', 'pm10', 'pn', 'pne',
         'pnl', 'pr40', 'ps', 'pw3', 'w1', 'w2', 'w3', 'w4', 'w5', 'w6', 'w7',
         'w8', 'w9', 'w10', 'w11', 'w12', 'w13', 'w14', 'w15', 'w16', 'w17',
         'w18', 'w19', 'w20', 'w21', 'w22', 'w23', 'w24', 'w25', 'w26', 'w27',
         'w28', 'w29', 'w30', 'w31', 'w32', 'w33', 'w34', 'w35', 'w36', 'w37',
         'w38', 'w39', 'w40', 'w41', 'w42', 'w43', 'w44', 'w45', 'w46', 'w47',
         'w48', 'w49', 'w50', 'w51', 'w52', 'w53', 'w54', 'w55', 'w56', 'w57',
         'w58', 'w59', 'w60', 'w61', 'w62', 'w63', 'w64', 'w65', 'w66', 'w67',
         'ph5', 'pl60', 'pcl', 'pl50', 'pcr', 'pl5', 'ph4.5', 'pl80', 'pl30',
         'i4l', 'i2r', 'pl35', 'pw3.2', 'pm20', 'pbp', 'pl120', 'il100',
         'il60', 'il90', 'pl110', 'il80', 'pl100', 'ph4', 'pmb', 'pl15',
         'pl70', 'pdd', 'pr70', 'pm30', 'im', 'pl20', 'pw3.5', 'pcd', 'pr30',
         'wc', 'pm13', 'ph3', 'pl90', 'pbm', 'ph3.3', 'pl10', 'pss', 'pm55',
         'phclr', 'pm25', 'ph2.2', 'pr60', 'pr20', 'pn-2', 'iz', 'p1n', 'ph4.3',
         'pm8', 'pm15', 'pr80', 'pa14', 'ph4.2', 'pa13', 'il70', 'pm50', 'ph2',
         'pr100', 'pm5', 'pr50', 'pm2', 'pr5', 'pmr', 'pm1.5', 'ph2.9', 'il110',
         'pt', 'pm35', 'pa12', 'pw4', 'pm2.5', 'ph2.8', 'ph5.3', 'ph5.5', 'ph2.6',
         'ph4.8', 'pmblr', 'pctl', 'ph1.8', 'pm40', 'pl25', 'pa18', 'pa6', 'pw4.5',
         'ph2.5', 'pm46', 'ph3.2', 'ph2.4', 'pl65', 'pw4.2', 'phcs', 'ph2.1', 'pr45',
         'pcs', 'pw2.5', 'pr10', 'pa8', 'ph4.4', 'pnlc', 'pclr', 'ph3.8']

TRAIN_RATIO = 80

def clear_hidden_files(path):
    dir_list = os.listdir(path)
    for i in dir_list:
        abspath = os.path.join(os.path.abspath(path), i)
        if os.path.isfile(abspath):
            if i.startswith("._"):
                os.remove(abspath)
        else:
            clear_hidden_files(abspath)

def convert(size, box):
    dw = 1. / size[0]
    dh = 1. / size[1]
    x = (box[0] + box[1]) / 2.0
    y = (box[2] + box[3]) / 2.0
    w = box[1] - box[0]
    h = box[3] - box[2]
    x = x * dw
    w = w * dw
    y = y * dh
    h = h * dh
    return (x, y, w, h)


def convert_annotation(json_data, image_id):
    image_info = json_data['imgs'][str(image_id)]c
    objects = image_info['objects']

    image_path = os.path.join(work_space_dir, image_info['path'])
    with Image.open(image_path) as img:
        width, height = img.size

    out_file = open(f'VOCdevkit/VOC2007/YOLOLabels/{image_id}.txt', 'w')

    size = [width, height]

    for obj in objects:
        cls = obj['category']
        if cls not in classes:
            classes.append(cls)
        cls_id = classes.index(cls)
        bbox = obj['bbox']
        bb = convert(size, (bbox['xmin'], bbox['xmax'], bbox['ymin'], bbox['ymax']))
        out_file.write(f"{cls_id} {' '.join([str(a) for a in bb])}\n")
    out_file.close()

wd = os.getcwd()
data_base_dir = os.path.join(wd, "VOCdevkit/")
if not os.path.isdir(data_base_dir):
    os.mkdir(data_base_dir)
work_space_dir = os.path.join(data_base_dir, "VOC2007/")
if not os.path.isdir(work_space_dir):
    os.mkdir(work_space_dir)
annotation_dir = os.path.join(work_space_dir, "Annotations/")
if not os.path.isdir(annotation_dir):
    os.mkdir(annotation_dir)
clear_hidden_files(annotation_dir)
yolo_labels_dir = os.path.join(work_space_dir, "YOLOLabels/")
if not os.path.isdir(yolo_labels_dir):
    os.mkdir(yolo_labels_dir)
clear_hidden_files(yolo_labels_dir)
yolov8_images_dir = os.path.join(data_base_dir, "images/")
if not os.path.isdir(yolov8_images_dir):
    os.mkdir(yolov8_images_dir)
clear_hidden_files(yolov8_images_dir)
yolov8_labels_dir = os.path.join(data_base_dir, "labels/")
if not os.path.isdir(yolov8_labels_dir):
    os.mkdir(yolov8_labels_dir)
clear_hidden_files(yolov8_labels_dir)
yolov8_images_train_dir = os.path.join(yolov8_images_dir, "train/")
if not os.path.isdir(yolov8_images_train_dir):
    os.mkdir(yolov8_images_train_dir)
clear_hidden_files(yolov8_images_train_dir)
yolov8_images_val_dir = os.path.join(yolov8_images_dir, "val/")
if not os.path.isdir(yolov8_images_val_dir):
    os.mkdir(yolov8_images_val_dir)
clear_hidden_files(yolov8_images_val_dir)
yolov8_labels_train_dir = os.path.join(yolov8_labels_dir, "train/")
if not os.path.isdir(yolov8_labels_train_dir):
    os.mkdir(yolov8_labels_train_dir)
clear_hidden_files(yolov8_labels_train_dir)
yolov8_labels_val_dir = os.path.join(yolov8_labels_dir, "val/")
if not os.path.isdir(yolov8_labels_val_dir):
    os.mkdir(yolov8_labels_val_dir)
clear_hidden_files(yolov8_labels_val_dir)

train_file = open(os.path.join(wd, "yolov8_train.txt"), 'w')
val_file = open(os.path.join(wd, "yolov8_val.txt"), 'w')
train_file.close()
val_file.close()
train_file = open(os.path.join(wd, "yolov8_train.txt"), 'a')
val_file = open(os.path.join(wd, "yolov8_val.txt"), 'a')

with open('C:/ultralytics/ultralytics/VOCdevkit/VOC2007/annotations_all.json') as json_file:
    json_data = json.load(json_file)

for image_id, image_info in json_data['imgs'].items():
    image_path = os.path.join(work_space_dir, image_info['path'])
    if os.path.isfile(image_path):
        voc_path = image_info['path']
        # print(voc_path)
        label_name = f"{image_id}.txt"
        # print(label_name)
        label_path = os.path.join(yolo_labels_dir, label_name)
        # print(label_path)
        prob = random.randint(1, 100)
        # print("Probability: %d" % prob)
        if prob < TRAIN_RATIO:  # train dataset
            train_file.write(image_path + '\n')
            convert_annotation(json_data, image_id)  # convert label
            copyfile(image_path, os.path.join(yolov8_images_train_dir, os.path.basename(voc_path)))
            copyfile(label_path, os.path.join(yolov8_labels_train_dir, label_name))
        else:  # val dataset
            val_file.write(image_path + '\n')
            convert_annotation(json_data, image_id)  # convert label
            copyfile(image_path, os.path.join(yolov8_images_val_dir, os.path.basename(voc_path)))
            copyfile(label_path, os.path.join(yolov8_labels_val_dir, label_name))

train_file.close()
val_file.close()

