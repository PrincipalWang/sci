import os
import numpy as np
from sklearn.metrics import precision_score, recall_score, f1_score
from collections import defaultdict


# Function to load bounding boxes from file
def load_bboxes(file_path):
    bboxes = []
    with open(file_path, 'r') as file:
        lines = file.readlines()
        for line in lines:
            if line.strip():  # Check for non-blank lines
                bboxes.append(list(map(float, line.strip().split())))
    return bboxes


# Calculate the metrics
def calculate_metrics(bbox_output_dir, real_labels_dir):
    TP = 0
    TN = 0
    FP = 0
    FN = 0

    all_classes = set()

    for file_name in os.listdir(real_labels_dir):
        if file_name.endswith('.txt'):
            real_bboxes = load_bboxes(os.path.join(real_labels_dir, file_name))
            pred_bboxes = load_bboxes(os.path.join(bbox_output_dir, file_name))

            # Collect all unique classes
            all_classes.update([bbox[0] for bbox in real_bboxes])
            all_classes.update([int(bbox[0]) for bbox in pred_bboxes])

            real_classes = {bbox[0] for bbox in real_bboxes}
            pred_classes = {bbox[0] for bbox in pred_bboxes}

            for cls in all_classes:
                if not real_classes and not pred_classes:
                    TN += 1
                if cls in real_classes and cls in pred_classes:
                    TP += 1
                elif cls in real_classes and cls not in pred_classes:
                    FN += 1
                elif cls not in real_classes and cls in pred_classes:
                    FP += 1

    Traffic_Sign_Precision = TP / (TP + FP) if (TP + FP) > 0 else 0
    Traffic_Sign_Recall = TP / (TP + FN) if (TP + FN) > 0 else 0
    Traffic_Sign_F1 = 2 * Traffic_Sign_Precision * Traffic_Sign_Recall / (Traffic_Sign_Precision + Traffic_Sign_Recall) if (Traffic_Sign_Precision + Traffic_Sign_Recall) > 0 else 0

    print('In detail:')
    print('True Positives:', TP)
    print('False Positives:', FP)
    print('False Negatives:', FN)
    print('True Negatives:', TN)
    print('Traffic Sign Precision：{:.3f}'.format(Traffic_Sign_Precision))
    print('Traffic Sign Recall: {:.3f}'.format(Traffic_Sign_Recall))
    print('Traffic Sign F1: {:.3f}'.format(Traffic_Sign_F1))
    print('Accuracy: {:.3f}'.format((TP + TN) / (TP + TN + FN + FP)))
    print('AUC: {:.3f}'.format((TP / (TP + FN) + TN / (TN + FP)) / 2))


# Define the directories
bbox_output_dir = 'bbox_output'
real_labels_dir = 'ultralytics/VOCdevkit/labels/val'

# Calculate the metrics
calculate_metrics(bbox_output_dir, real_labels_dir)
