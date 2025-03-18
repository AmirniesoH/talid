# from PIL import Image
from typing import List, Dict
# import torch
from mmdet.apis import DetInferencer
# import cv2
from mmengine import Config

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

# COLOR_MAP_CATLOG= {

#     "TextRegion" : "darkblue",
#     "ImageRegion" : "darkred",
#     "NoiseRegion" : "darkkhaki ",
#     "MathRegion" : "honeydew",
#     "LineDrawingRegion" : "darkviolet",
#     "TableRegion" : "darkmagenta",
#     "SeparatorRegion" : "darkgoldenrod",
#     "GraphicRegion" : "orange",
#     "ChartRegion" : "thistle",
#     "FrameRegion" : "black"

# }

COLOR_MAP_CATLOG= {

    "TextRegion" : (255, 0, 0),
    "ImageRegion" : (0, 0, 255),
    "NoiseRegion" : (64, 64, 64),
    "MathRegion" : (255, 153, 51),
    "LineDrawingRegion" : (204, 153, 255),
    "TableRegion" : (0, 204, 102),
    "SeparatorRegion" : (51, 0, 0),
    "GraphicRegion" : (0, 153 , 153),
    "ChartRegion" : (0, 76, 153),
    "FrameRegion" : (0, 255, 255)

}

class LayoutDetection():

    def __init__(self, config_path: str, checkpoint_path: str, confidence_threshold: float, device: str,):
        
        config = Config.fromfile(config_path)
        config.model.test_cfg.nms['iou_threshold'] = 1.0
        config.model.test_cfg.max_per_img = -1
        config.model.test_cfg.score_thr = confidence_threshold        # Load the model
        self.model = DetInferencer(config, checkpoint_path, device)
    
    def perdict(self, image_path) -> Dict:


        results = self.model(image_path,
                                 no_save_vis=True,
                                 draw_pred=False, 
                                 return_datasamples=True
                                 )
        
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
    

    

     