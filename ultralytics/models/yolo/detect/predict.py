# Ultralytics YOLO 🚀, AGPL-3.0 license

from ultralytics.engine.predictor import BasePredictor
from ultralytics.engine.results import Results
from ultralytics.utils import ops
import os
import numpy as np


class DetectionPredictor(BasePredictor):
    """
    A class extending the BasePredictor class for prediction based on a detection model.

    Example:
        ```python
        from ultralytics.utils import ASSETS
        from ultralytics.models.yolo.detect import DetectionPredictor

        args = dict(model='yolov8n.pt', source=ASSETS)
        predictor = DetectionPredictor(overrides=args)
        predictor.predict_cli()
        ```
    """

    def postprocess(self, preds, img, orig_imgs):
        """Post-processes predictions and returns a list of Results objects."""
        preds = ops.non_max_suppression(
            preds,
            self.args.conf,
            self.args.iou,
            agnostic=self.args.agnostic_nms,
            max_det=self.args.max_det,
            classes=self.args.classes,
        )

        if not isinstance(orig_imgs, list):  # input images are a torch.Tensor, not a list
            orig_imgs = ops.convert_torch2numpy_batch(orig_imgs)

        results = []
        for i, pred in enumerate(preds):
            orig_img = orig_imgs[i]
            pred[:, :4] = ops.scale_boxes(img.shape[2:], pred[:, :4], orig_img.shape)
            img_path = self.batch[0][i]
            results.append(Results(orig_img, path=img_path, names=self.model.names, boxes=pred))

            self.save_bboxes(img_path, pred)


        return results

    def save_bboxes(self, img_path, bboxes):
        """Saves bounding boxes to a directory."""
        save_dir = 'bbox_output'
        os.makedirs(save_dir, exist_ok=True)

        base_name = os.path.basename(img_path)
        save_path = os.path.join(save_dir, f"{os.path.splitext(base_name)[0]}.txt")

        with open(save_path, 'w') as f:
            for bbox in bboxes:
                x1, y1, x2, y2, conf, cls = bbox
                f.write(f"{cls} {x1} {y1} {x2} {y2} {conf}\n")
