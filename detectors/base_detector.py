from typing import Dict
import numpy as np
import torch
from abc import ABC, abstractmethod
from mmengine import Config
from mmdet.apis import DetInferencer


class BaseDetector(ABC):

    def __init__(self,
                 config_path:str,
                 model_path:str,
                 confidence_threshold:float,
                 nms_threshold:float,
                 device:str="cpu"):
        
        config = Config.fromfile(config_path)
        config.model.test_cfg.nms['iou_threshold'] = nms_threshold
        config.model.test_cfg.max_per_img = None
        config.model.test_cfg.mask_thr_binary = 0.2
        config.model.test_cfg.score_thr = confidence_threshold

        # Load the model
        self.model = DetInferencer(config, model_path, device)
    
    def predict(self,
                image: np.ndarray) -> Dict[str, torch.Tensor]:

        results = self.model(image,
                             no_save_vis=True,
                             draw_pred=False, 
                             return_datasamples=True)
        
        bboxes = results['predictions'][0].pred_instances.bboxes
        scores = results['predictions'][0].pred_instances.scores
        masks = results['predictions'][0].pred_instances.masks

        detections =  {"bboxes" : bboxes,
                       "scores" :scores,
                       "masks" : masks}

        return detections
    
    @abstractmethod
    def postprocess(self, image:np.ndarray, detections:Dict[str, torch.Tensor], **kwargs):
        pass


    # def predict_using_layout_detections(self, image: np.ndarray, layout_detections: Dict) -> Dict:
        
    #     image_height, image_width = image.shape[:2]

    #     background_color = (255, 255, 255)
        
    #     layout_bboxes = layout_detections['bboxes']

    #     detections =  {
    #           "bboxes" : [],
    #           "masks" : [],
    #           "scores": []
    #     }

    #     for i, layout_bbox in enumerate(layout_bboxes):

    #         temporary_image = np.full(shape=(image_height, image_width, 3),
    #                         fill_value=background_color,
    #                         dtype=np.uint8)
            
    #         x_min, y_min, x_max, y_max = map(int, layout_bbox)

    #         # roi = image[y_min:y_max, x_min:x_max]
    #         temporary_image[y_min:y_max, x_min:x_max] =  image[y_min:y_max, x_min:x_max]
    #         cv2.imwrite(f'image_perbbox/bbox_{i}.jpg', temporary_image)

    #         # results_per_layout_bbox = self.predict(roi)

    #         # detections['masks'].extend(results_per_layout_bbox['masks'])
    #         # detections['bboxes'].extend(results_per_layout_bbox['bboxes'])
    #         # detections['scores'].extend(results_per_layout_bbox['scores'])

            
    #     return detections
    
   