import json
import pylab as pl
import random
import numpy as np
import cv2
import anno_func

datadir = "C:\\ultralytics/"
filedir = datadir + "/new_annotations.json"
annos = json.loads(open(filedir).read())
result_anno_file = datadir + "/new_pre_annotations.json"
results_annos = json.loads(open(result_anno_file).read())
sm = anno_func.eval_annos(annos, results_annos, iou=0.5, types=anno_func.type45, check_type=True)
print(sm['report'])