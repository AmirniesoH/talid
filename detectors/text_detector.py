import numpy as np
import torch
from typing import Dict
from .base_detector import BaseDetector
from utils.postprocessing import (apply_nms,
                                  identify_bboxes_within_image,
                                  merge_bboxes_by_iou,
                                  tighten_bboxes_by_variance,
                                  identify_smaller_bboxes_by_overlap)

class TextDetector(BaseDetector):
    
    def filter_detections_by_nms(self,
                                 detections: Dict[str, torch.Tensor],
                                 nms_threshold: float) -> Dict[str, torch.Tensor]:
        """
        Filter detections using Non-Maximum Suppression (NMS).

        This method applies NMS to remove redundant overlapping bounding boxes based on
        their Intersection over Union (IoU) values. It calls the `apply_nms` function
        defined in the postprocessing module to compute the indices of the retained
        detections, and returns only those boxes, scores, and masks.

        Args:
            detections (Dict[str, torch.Tensor]): A dictionary containing:
                - 'bboxes' (torch.Tensor): Tensor of shape (N, 4) with bounding boxes 
                in (x1, y1, x2, y2) format.
                - 'scores' (torch.Tensor): Tensor of shape (N,) with confidence scores.
                - 'masks' (torch.Tensor): Tensor of shape (N, H, W) with instance masks.
            iou_threshold (float): IoU threshold for suppressing overlapping boxes.

        Returns:
            Dict[str, torch.Tensor]: Filtered detections dictionary containing only 
            the boxes, scores, and masks that remain after NMS.
        """


        bboxes = detections.get("bboxes")
        scores = detections.get("scores")
        masks = detections.get("masks")

        if bboxes.numel()==0:    
            return {"bboxes" : torch.tensor([]),
                    "scores" :torch.tensor([]),
                    "masks" : torch.tensor([])}
        
        filtered_indices = apply_nms(bboxes,
                                     scores,
                                     nms_threshold)
        
        filtered_bboxes = bboxes[filtered_indices]
        filtered_scores = scores[filtered_indices]
        filtered_masks = masks[filtered_indices]

        return {"bboxes" : filtered_bboxes,
                "scores" :filtered_scores,
                "masks" : filtered_masks}



    def postprocess(self,
                    image: np.ndarray,
                    detections:Dict[str, torch.Tensor],
                    **kwargs) -> Dict[str, torch.Tensor]:
        """
        Perform post-processing on raw text detection outputs to refine and clean the
        predicted bounding boxes.

        This method applies a sequence of geometric and statistical filters to the
        raw detections produced by the model. It removes boxes outside the image
        boundaries, merges highly overlapping boxes, tightens boxes based on local
        variance analysis, and filters out smaller redundant boxes. The resulting
        bounding boxes are more accurate and better aligned with actual text regions.

        The following operations are applied in order:

            1. **Boundary Filtering:**  
                Remove bounding boxes that lie partially or completely outside the image 
                using `identify_bboxes_within_image`.

            2. **IoU-Based Merging:**  
                Combine boxes that have high Intersection over Union (IoU) overlap using 
                `merge_bboxes_by_iou`. This reduces duplicate detections of the same text region.

            3. **Variance-Based Tightening:**  
                Refine bounding box edges by comparing local pixel variance near the box edges 
                to the global image variance using `tighten_bboxes_by_variance`. Low-variance 
                edges are tightened inward to better fit the text region.

            4. **Overlap-Based Filtering:**  
                Remove smaller boxes that are significantly overlapped by larger boxes using 
                `identify_smaller_bboxes_by_overlap`.

        Args:
            image (np.ndarray): The input image as a NumPy array, used for variance 
                analysis and boundary checks.
            detections (Dict[str, torch.Tensor]): A dictionary containing raw model outputs:
                - 'bboxes' (torch.Tensor): Tensor of shape (N, 4) with bounding boxes 
                    in (x1, y1, x2, y2) format.
                - 'scores' (torch.Tensor): Tensor of shape (N,) with confidence scores
                    for each bounding box.
            **kwargs: Optional keyword arguments for tuning the post-processing steps:
                - `iou_threshold` (float, default=0.4): IoU threshold for merging 
                    overlapping boxes.
                - `variance_threshold` (float, default=0.1): Variance ratio threshold 
                    used to determine whether an edge should be tightened.
                - `overlap_threshold` (float, default=0.1): Overlap ratio threshold 
                    for filtering smaller redundant boxes.

        Returns:
            Dict[str, torch.Tensor]: A dictionary containing the refined post-processed
            detections with:
                - 'bboxes' (torch.Tensor): Tensor of shape (M, 4), where M ≤ N, representing 
                    the cleaned and merged bounding boxes after all post-processing steps.
        """
 
        # Initialize Post-Processing Parameters
        iou_threshold = kwargs.get("iou_threshold", 0.4)
        variance_threshold = kwargs.get("variance_threshold", 0.1)
        overlap_threshold = kwargs.get("overlap_threshold", 0.1)

        bboxes = detections.get("bboxes")
        scores = detections.get("scores")

        if bboxes.numel()==0:
            return {"bboxes":torch.tensor([])}
        
        filtered_indices = identify_bboxes_within_image(image,
                                                        bboxes)
        postprocessed_bboxes = bboxes[filtered_indices]
        postprocessed_scores = scores[filtered_indices]
        

        postprocessed_bboxes = merge_bboxes_by_iou(postprocessed_bboxes,
                                                   postprocessed_scores,
                                                   iou_threshold)
        

        postprocessed_bboxes = tighten_bboxes_by_variance(image,
                                                          postprocessed_bboxes,
                                                          variance_threshold)
        

        filtered_indices = identify_smaller_bboxes_by_overlap(postprocessed_bboxes,
                                                              overlap_threshold)
        postprocessed_bboxes = postprocessed_bboxes[filtered_indices]
        
        return {"bboxes":postprocessed_bboxes}