import os
import cv2

def convert_to_yolo_format(x1, y1, x2, y2, image_width, image_height):
    width = x2 - x1
    height = y2 - y1
    x_center = x1 + width / 2
    y_center = y1 + height / 2

    x_center_norm = x_center / image_width
    y_center_norm = y_center / image_height
    width_norm = width / image_width
    height_norm = height / image_height

    return x_center_norm, y_center_norm, width_norm, height_norm

def process_bbox_files(bbox_dir, image_dir):
    for bbox_file in os.listdir(bbox_dir):
        if bbox_file.endswith('.txt'):
            bbox_path = os.path.join(bbox_dir, bbox_file)
            image_path = os.path.join(image_dir, os.path.splitext(bbox_file)[0] + '.jpg')

            # Read image to get dimensions
            image = cv2.imread(image_path)
            if image is None:
                print(f"Image not found: {image_path}")
                continue
            image_height, image_width = image.shape[:2]

            # Read bounding boxes
            with open(bbox_path, 'r') as f:
                bboxes = f.readlines()

            normalized_bboxes = []
            for bbox in bboxes:
                x1, y1, x2, y2, conf, cls = map(float, bbox.split())
                x_center_norm, y_center_norm, width_norm, height_norm = convert_to_yolo_format(x1, y1, x2, y2, image_width, image_height)
                normalized_bboxes.append(f"{cls} {x_center_norm} {y_center_norm} {width_norm} {height_norm} {conf}\n")

            # Save normalized bounding boxes
            with open(bbox_path, 'w') as f:
                f.writelines(normalized_bboxes)

# Define the directories
bbox_dir = 'bbox_output'
image_dir = 'ultralytics/VOCdevkit/images/val'

# Process all bbox files
process_bbox_files(bbox_dir, image_dir)
