from typing import Dict
from mmdet.apis import DetInferencer
from mmengine import Config
import numpy as np

LABEL_MAP_CATALOG = {
    
    0: "TextRegion",
    1: "ImageRegion",
    2: "NoiseRegion",
    3: "MathRegion",
    4: "LineDrawingRegion",
    5: "TableRegion",
    6: "SeparatorRegion",
    7: "GraphicRegion",
    8: "ChartRegion",
    9: "FrameRegion"
    
}

COLOR_MAP_CATLOG= {

    "TextRegion" : (0, 0, 255),
    "ImageRegion" : (255, 0, 0),
    "NoiseRegion" : (64, 64, 64),
    "MathRegion" : (51, 153, 255),
    "LineDrawingRegion" : (255, 153, 204),
    "TableRegion" : (102, 204, 0),
    "SeparatorRegion" : (0, 0, 51),
    "GraphicRegion" : (153, 153 , 0),
    "ChartRegion" : (153, 76, 0),
    "FrameRegion" : (255, 255, 0)

}

class LayoutDetection():

    def __init__(self, config_path: str, checkpoint_path: str, confidence_threshold: float, device: str,):
        
        config = Config.fromfile(config_path)
        config.model.test_cfg.nms['iou_threshold'] = 1.0
        config.model.test_cfg.max_per_img = -1
        config.model.test_cfg.mask_thr_binary = 0.2
        config.model.test_cfg.score_thr = confidence_threshold

        # Load the model
        self.model = DetInferencer(config, checkpoint_path, device)
    
    def perdict(self, image: np.ndarray) -> Dict:

        results = self.model(image,
                             no_save_vis=True,
                             draw_pred=False, 
                             return_datasamples=True)
        
        bboxes = results['predictions'][0].pred_instances.bboxes
        scores = results['predictions'][0].pred_instances.scores
        label_indices = results['predictions'][0].pred_instances.labels
        masks = results['predictions'][0].pred_instances.masks

        predictions =  {
              "bboxes" : bboxes,
              "scores" :scores,
              "label_indices" : label_indices,
              "masks" : masks
        }

        return predictions
    

    

     