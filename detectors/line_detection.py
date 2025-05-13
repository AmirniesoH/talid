import numpy as np
import torch
from typing import Dict
from utils.line_postprocessing import (convert_polygons_to_masks,
                                       identify_high_overlap_masks,
                                       trim_masks)
from utils.logger import setup_logger
from ultralytics import YOLO

logger = setup_logger(__name__)

class LineDetector():

    def __init__(self, checkpoint_path:str, confidence_threshold:float, nms_threshold:float):
        self.confidence_threshold = confidence_threshold
        self.nms_threshold = nms_threshold

        # initializing the model
        self.model = YOLO(checkpoint_path)


    def predict(self, image:np.ndarray)->Dict:

        results = self.model(source=image,
                             conf=self.confidence_threshold,
                             iou=self.nms_threshold)
        masks = results[0].masks
        
        if masks:
            polygons = results[0].masks.xy
        else:
            polygons=[]

        detections =  {
              "polygons" : polygons
        }

        return detections

    def predict_using_layout_detections(self, image: np.ndarray, layout_detections: Dict) -> Dict:
        
        image_height, image_width = image.shape[:2]

        background_color = (167, 210, 233)
        
        layout_bboxes = layout_detections['bboxes']
        layout_label_indices = layout_detections['label_indices']

        detections =  {
              "polygons" : []
        }

        for i, layout_bbox in enumerate(layout_bboxes):
            
            if layout_label_indices[i]!=0:
                continue

            temporary_image = np.full(shape=(image_height, image_width, 3),
                            fill_value=background_color,
                            dtype=np.uint8)
            
            x_min, y_min, x_max, y_max = map(int, layout_bbox)
    
            temporary_image[y_min:y_max, x_min:x_max] =  image[y_min:y_max, x_min:x_max]

            results_per_layout_bbox = self.predict(temporary_image)

            detections['polygons'].extend(results_per_layout_bbox['polygons'])

        return detections
    
    def postprocess(self, image: np.ndarray, polygons: np.ndarray, overlap_threshold: float, trim_threshold: float) -> Dict:
        
        image_height, image_width = image.shape[:2]
                
        masks = convert_polygons_to_masks(polygons, (image_height, image_width))
        
        trimmed_masks = trim_masks(masks, trim_threshold)
    
        filtered_indices = identify_high_overlap_masks(trimmed_masks, overlap_threshold)
        postprocessed_masks = trimmed_masks[filtered_indices]

        postprocessed_masks = torch.tensor(postprocessed_masks)

        postprocessed_detections = {
            'masks':postprocessed_masks
            }

        return postprocessed_detections