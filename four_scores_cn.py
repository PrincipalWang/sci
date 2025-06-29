# -*- coding: utf-8 -*-
from ultralytics import YOLO
import matplotlib
import os
matplotlib.use('TkAgg')
from sklearn.metrics import accuracy_score, precision_score,f1_score,recall_score
from sklearn.metrics import classification_report

# 验证结果
model = YOLO('ultralytics/runs/detect/train_yolov8s4/weights/best.pt')
# 模型标签
names = {0:'i1',1:'i2',2:'i3',3:'i4',4:'i5',5:'i6',6:'i7',
         7:'i8',8:'i9',9:'i10',10:'i11',11:'i12',12:'i13',13:'i14',
         14:'i15',15:'il50',16:'ip',17:'p1',18:'p2',19:'p3',20:'p4',
         21:'p5',22:'p6',23:'p7',24:'p8',25:'p9',26:'p10',27:'p11',
         28:'p12',29:'p13',30:'p14',31:'p15',32:'p16',33:'p17',34:'p18',
         35:'p19',36:'p20',
  37: 'p21',
  38: 'p22',
  39: 'p23',
  40: 'p24',
  41: 'p25',
  42: 'p26',
  43: 'p27',
  44: 'p28',
  45: 'p29',
  46: 'pa10',
  47: 'pb',
  48: 'pc',
  49: 'pd',
  50: 'pe',
  51: 'pg',
  52: 'ph3.5',
  53: 'pl40',
  54: 'pm10',
  55: 'pn',
  56: 'pne',
  57: 'pnl',
  58: 'pr40',
  59: 'ps',
  60: 'pw3',
  61: 'w1',
  62: 'w2',
  63: 'w3',
  64: 'w4',
  65: 'w5',
  66: 'w6',
  67: 'w7',
  68: 'w8',
  69: 'w9',
  70: 'w10',
  71: 'w11',
  72: 'w12',
  73: 'w13',
  74: 'w14',
  75: 'w15',
  76: 'w16',
  77: 'w17',
  78: 'w18',
  79: 'w19',
  80: 'w20',
  81: 'w21',
  82: 'w22',
  83: 'w23',
  84: 'w24',
  85: 'w25',
  86: 'w26',
  87: 'w27',
  88: 'w28',
  89: 'w29',
  90: 'w30',
  91: 'w31',
  92: 'w32',
  93: 'w33',
  94: 'w34',
  95: 'w35',
  96: 'w36',
  97: 'w37',
  98: 'w38',
  99: 'w39',
  100: 'w40',
  101: 'w41',
  102: 'w42',
  103: 'w43',
  104: 'w44',
  105: 'w45',
  106: 'w46',
  107: 'W47',
  108: 'w48',
  109: 'w49',
  110: 'w50',
  111: 'w51',
  112: 'w52',
  113: 'w53',
  114: 'w54',
  115: 'w55',
  116: 'w56',
  117: 'w57',
  118: 'w58',
  119: 'w59',
  120: 'w60',
  121: 'w61',
  122: 'w62',
  123: 'w63',
  124: 'w64',
  125: 'w65',
  126: 'w66',
  127: 'w67',
  128: 'ph5',
  129: 'pl60',
  130: 'pcl',
  131: 'pl50',
  132: 'pcr',
  133: 'pl5',
  134: 'ph4.5',
  135: 'pl80',
  136: 'pl30',
  137: 'i4l',
  138: 'i2r',
  139: 'pl35',
  140: 'pw3.2',
  141: 'pm20',
  142: 'pbp',
  143: 'pl120',
  144: 'il100',
  145: 'il60',
  146: 'il90',
  147: 'pl110',
  148: 'il80',
  149: 'pl100',
  150: 'ph4',
  151: 'pmb',
  152: 'pl15',
  153: 'pl70',
  154: 'pdd',
  155: 'pr70',
  156: 'pm30',
  157: 'im',
  158: 'pl20',
  159: 'pw3.5',
  160: 'pcd',
  161: 'pr30',
  162: 'wc',
  163: 'pm13',
  164: 'ph3',
  165: 'pl90',
  166: 'pbm',
  167: 'ph3.3',
  168: 'pl10',
  169: 'pss',
  170: 'pm55',
  171: 'phclr',
  172: 'pm25',
  173: 'ph2.2',
  174: 'pr60',
  175: 'pr20',
  176: 'pn-2',
  177: 'iz',
  178: 'p1n',
  179: 'ph4.3',
  180: 'pm8',
  181: 'pm15',
  182: 'pr80',
  183: 'pa14',
  184: 'ph4.2',
  185: 'pa13',
  186: 'il70',
  187: 'pm50',
  188: 'ph2',
  189: 'pr100',
  190: 'pm5',
  191: 'pr50',
  192: 'pm2',
  193: 'pr5',
  194: 'pmr',
  195: 'pm1.5',
  196: 'ph2.9',
  197: 'il110',
  198: 'pt',
  199: 'pm35',
  200: 'pa12',
  201: 'pw4',
  202: 'pm2.5',
  203: 'ph2.8',
  204: 'ph5.3',
  205: 'ph5.5',
  206: 'ph2.6',
  207: 'ph4.8',
  208: 'pmblr',
  209: 'pctl',
  210: 'ph1.8',
  211: 'pm40',
  212: 'pl25',
  213: 'pa18',
  214: 'pa6',
  215: 'pw4.5',
  216: 'ph2.5',
  217: 'pm46',
  218: 'ph3.2',
  219: 'ph2.4',
  220: 'pl65',
  221: 'pw4.2',
  222: 'phcs',
  223: 'ph2.1',
  224: 'pr45',
  225: 'pcs',
  226: 'pw2.5',
  227: 'pr10',
  228: 'pa8',
  229: 'ph4.4',
  230: 'pnlc',
  231: 'pclr',
  232: 'ph3.8'}
# 验证集路径
base_path = 'ultralytics/VOCdevkit/images/val'

# 将names的key与value值互换，存入dict_names中
dict_names = {v: k for k, v in names.items()}
# 存储真实标签
real_labels = []
# 存储预测标签
pre_labels = []
# 遍历base_path下的所有文件夹，每个文件夹是一个分类
for i in os.listdir(base_path):
  img_path = os.path.join(base_path, i)
    # if i in dict_names:  # 确保文件夹名称在字典中
    #     label = dict_names[i]  # 获取文件夹对应的标签
    #     # 获取 base_path 下的所有文件夹中的所有图片
    #     for j in os.listdir(os.path.join(base_path, i)):
    #         # 获取图片的路径
    #         img_path = os.path.join(base_path, i, j)
    #         # 检测图片
    #         res = model.predict(img_path)[0]
    #         # 图片真实标签
    #         real_labels.append(label)
        # 图片预测标签
  res = model.predict(img_path)[0]
  print(res)
  #pre_labels.append(res.probs.top1)
# print("每个类别的精确率、召回率和F1-Score：")
# print(classification_report(real_labels, pre_labels, target_names=list(names.values())))
# # 计算并打印一系列评估指标，包括准确率、精确率、F1分数和召回率
# # 参数:
# # real_labels: 真实标签列表，表示样本的真实类别
# # pre_labels: 预测标签列表，表示模型预测的样本类别
# print('单独计算的准确率、精确率、F1分数和召回率:')
# # 1. accuracy_score: 准确率，表示预测正确的样本占总样本的比例
# print('accuracy_score:',accuracy_score(real_labels, pre_labels))
# # 2. precision_score: 精确率，表示预测为正类且实际为正类的样本占预测为正类样本的比例
# print('precision_score:',precision_score(real_labels, pre_labels, average='macro'))
# # 3. f1_score: F1分数，是精确率和召回率的调和平均值，综合评估精确度和召回率
# print('f1_score:',f1_score(real_labels, pre_labels, average='macro'))
# # 4. recall_score: 召回率，表示预测为正类且实际为正类的样本占实际正类样本的比例
# print('recall_score:',recall_score(real_labels, pre_labels, average='macro'))
