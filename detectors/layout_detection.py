from typing import Dict
from mmdet.apis import DetInferencer
from mmengine import Config
import numpy as np
import torch
from mmcv.ops.nms import batched_nms 
from utils.layout_postprocessing import(identify_bboxes_within_image,
                                        cluster_detections_by_nms,
                                        merge_bboxes,
                                        tighten_bboxes,
                                        identify_high_overlap_bboxes)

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

COLOR_MAP_CATALOG= {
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

class LayoutDetector():

    def __init__(self, config_path: str, checkpoint_path: str, confidence_threshold: float, device: str,):
        
        config = Config.fromfile(config_path)
        config.model.test_cfg.nms['iou_threshold'] = 1.0
        config.model.test_cfg.max_per_img = None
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

        detections =  {
              "bboxes" : bboxes,
              "scores" :scores,
              "label_indices" : label_indices,
              "masks" : masks
        }

        return detections
    
    def perform_nms(self, bboxes : torch.Tensor, scores : torch.Tensor, label_indices: torch.Tensor, iou_threshold: float) -> torch.Tensor:
        """
        Performs non-maximum suppression (NMS) on the boxes according
        to their intersection-over-union (IoU).

        NMS iteratively removes lower scoring boxes which have an
        IoU greater than iou_threshold with another (higher scoring)
        box.

        If multiple boxes have the exact same score and satisfy the IoU
        criterion with respect to a reference box, the selected box is
        not guaranteed to be the same between CPU and GPU. This is similar
        to the behavior of argsort in PyTorch when repeated values are present.

        Args:
            boxes (Tensor[N, 4])): boxes to perform NMS on. They
                are expected to be in ``(x1, y1, x2, y2)`` format with ``0 <= x1 < x2`` and
                ``0 <= y1 < y2``.
            scores (Tensor[N]): scores for each one of the boxes
            labels_indices (Tensor[N]): A tensor containing the labels corresponding to each bounding box.
            iou_threshold (float): discards all overlapping boxes with IoU > iou_threshold

        Returns:
            Tensor: int64 tensor with the indices of the elements that have been kept
            by NMS, sorted in decreasing order of scores
        """

        bboxes, filtered_indices = batched_nms(bboxes, scores, label_indices, dict(iou_threshold=iou_threshold, type='nms'))

        return filtered_indices 

    def postpocess(self, image: np.ndarray, bboxes: torch.Tensor, scores: torch.Tensor, label_indices: torch.Tensor, iou_threshold: float, overlap_threshold: float, varience_threshold: float) -> Dict:
        
        image_height, image_width = image.shape[:2]
        
        # Keep only bboxes that are entirely inside the image boundaries. 
        filtered_indices = identify_bboxes_within_image(bboxes, (image_height, image_width))
        bboxes = bboxes[filtered_indices]
        scores = scores[filtered_indices]
        label_indices= label_indices[filtered_indices]

        postprocessed_bboxes = []
        postprocessed_scores = [] 
        postprocessed_label_indices = []

        # Grouping by label_indices
        for label in label_indices.unique():
            
            # Find the indices corresponding to each label
            indices = (label_indices == label).nonzero(as_tuple=True)[0]
            
            # Get bboxes and scores for this label
            bboxes_per_label = bboxes[indices]
            scores_per_label = scores[indices]

            
            
            # Cluster detections by NMS
            clusters = cluster_detections_by_nms(bboxes_per_label, scores_per_label, iou_threshold) 

            # handling error
            if len(clusters["bboxes"])==0:
                continue

            # agregating bboxes in each cluster
            postprocessed_bboxes_per_label = []
            postprocessed_scores_per_label = []

            for cluster_bboxes, cluster_scores in zip(clusters['bboxes'], clusters['scores']):
                
                merged_bbox = merge_bboxes(cluster_bboxes)
                
                postprocessed_scores_per_label.append(max(cluster_scores))
                postprocessed_bboxes_per_label.append(merged_bbox)
            
            # Convert List to Tensor
            postprocessed_bboxes_per_label = torch.stack(postprocessed_bboxes_per_label)
            postprocessed_scores_per_label = torch.stack(postprocessed_scores_per_label)
            
            # Tighten Bboxes
            postprocessed_bboxes_per_label = tighten_bboxes(image, postprocessed_bboxes_per_label, varience_threshold)

            # Identity high overlap bboxes
            filtered_indices = identify_high_overlap_bboxes(postprocessed_bboxes_per_label, postprocessed_scores_per_label, overlap_threshold)
            postprocessed_bboxes_per_label= postprocessed_bboxes_per_label[filtered_indices]
            postprocessed_scores_per_label = postprocessed_scores_per_label[filtered_indices]

            for postprocessed_bbox, postprocessed_score in zip(postprocessed_bboxes_per_label, postprocessed_scores_per_label):
                postprocessed_bboxes.append(postprocessed_bbox)
                postprocessed_scores.append(postprocessed_score)
                postprocessed_label_indices.append(label)

        if len(postprocessed_bboxes)==0:
            postprocessed_bboxes = torch.tensor([])
            postprocessed_scores = torch.tensor([])
            postprocessed_label_indices = torch.tensor([])
        else:
            # Convert a list to tensor
            postprocessed_bboxes = torch.stack(postprocessed_bboxes)
            postprocessed_scores = torch.stack(postprocessed_scores)
            postprocessed_label_indices = torch.stack(postprocessed_label_indices)

        postprocessed_detections = {
            'bboxes' :postprocessed_bboxes,
            'scores' : postprocessed_scores,
            'label_indices' : postprocessed_label_indices
            }
        
        return postprocessed_detections

    

     