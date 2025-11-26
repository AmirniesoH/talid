import numpy as np
import torch
from typing import Dict
from .base_detector import BaseDetector
from utils.postprocessing import (identify_bboxes_within_image,
                                  identify_conflict_masks_by_overlap)

class LineDetector(BaseDetector):
            
    def postprocess(self,
                    image: np.ndarray,
                    detections: Dict[str, torch.Tensor],
                    **kwargs) -> Dict[str, torch.Tensor]:
        """
        Perform post-processing on raw line detection outputs to filter and refine
        the detected bounding boxes and masks.

        This method applies a lightweight filtering pipeline to remove invalid or
        redundant detections. It first eliminates bounding boxes that extend beyond
        the image boundaries, then identifies masks that exhibit excessive or
        inconsistent overlap with others. The process refines the final detections
        to retain only clean, reliable line candidates.

        The following operations are applied in order:

            1. **Boundary Filtering:**  
               Remove bounding boxes that are partially or completely outside the image 
               boundaries using `identify_bboxes_within_image`.

            2. **Mask Overlap Refinement:**  
               Identify masks that overlap too heavily with other predicted masks using
               `identify_conflict_masks_by_overlap`. For each mask, an overlap ratio is 
               computed by measuring how many of its pixels fall inside multi-mask 
               overlap regions. Masks whose ratio exceeds `overlap_threshold` are flagged 
               as conflicts and excluded from the final results.

        Args:
            image (np.ndarray): The input image as a NumPy array, used for validating 
                bounding box boundaries.
            detections (Dict[str, torch.Tensor]): A dictionary containing raw model outputs:
                - 'bboxes' (torch.Tensor): Tensor of shape (N, 4), representing bounding boxes 
                  in (x1, y1, x2, y2) format.
                - 'scores' (torch.Tensor): Tensor of shape (N,), containing confidence scores 
                  for each bounding box.
                - 'masks' (torch.Tensor): Tensor of shape (N, H, W), representing binary masks 
                  for each detected line region.
            **kwargs: Optional keyword arguments for post-processing configuration:
                - `overlap_threshold` (float, default=0.8): Overlap ratio threshold used to 
                  identify masks with excessive conflict regions.

        Returns:
            Dict[str, torch.Tensor]: A dictionary containing the refined detections after
            post-processing, including:
                - 'bboxes' (torch.Tensor): Filtered bounding boxes.
                - 'scores' (torch.Tensor): Confidence scores of retained detections.
                - 'masks' (torch.Tensor): Corresponding binary masks for the remaining boxes.
        """
        # Initilize Post-Processing Parameters
        overlap_threshold = kwargs.get("overlap_threshold", 0.8)

        
        bboxes = detections.get("bboxes")
        scores = detections.get("scores")
        masks = detections.get("masks")

        if bboxes.numel()==0:
            return {"bboxes":torch.tensor([]),
                    "scores":torch.tensor([]),
                    "masks":torch.tensor([])}
        
        filtered_indices = identify_bboxes_within_image(image,
                                                        bboxes)
        postprocessed_bboxes = bboxes[filtered_indices]
        postprocessed_scores = scores[filtered_indices] 
        postprocessed_masks = masks[filtered_indices]

        filtered_indices = identify_conflict_masks_by_overlap(postprocessed_masks,
                                                              overlap_threshold)
        postprocessed_bboxes = postprocessed_bboxes[filtered_indices]
        postprocessed_scores = postprocessed_scores[filtered_indices]
        postprocessed_masks = postprocessed_masks[filtered_indices]

        return {"bboxes":postprocessed_bboxes,
                "scores":postprocessed_scores,
                "masks":postprocessed_masks}