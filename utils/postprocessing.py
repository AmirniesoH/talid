import torch
from PIL import Image, ImageStat, ImageDraw
from typing import List, Tuple
import numpy as np
from torchvision.ops.boxes import box_iou
from mmcv.ops.nms import batched_nms 

def identify_bboxes_within_image(image: np.ndarray,
                             bboxes: torch.Tensor) -> torch.Tensor:
    """
    Identify bounding boxes that are within the image boundaries.

    Args:
        image (np.ndarray): Input image array of shape (H, W, C).
        bboxes (torch.Tensor): Tensor of shape [N, 4] in (x1, y1, x2, y2) format.
    
    Returns:
        torch.Tensor: Boolean mask or indices of valid bounding boxes.
    """
    
    def is_bbox_outside_image(bbox: torch.Tensor,
                              image_size : Tuple) -> bool :
        """
        Check whether a bounding box lies partially or completely outside the image boundaries.

        Args:
            bbox (torch.Tensor): A tensor of shape (4,) representing the bounding box 
                in (x1, y1, x2, y2) format.
            image_size (Tuple[int, int]): The image size as (height, width).

        Returns:
             bool: True if the bounding box is partially or completely outside the image
        """
        
        height , width = image_size
        x_min, y_min, x_max, y_max = map(int, bbox)

        if (x_min<0 or x_max>width) or (y_min<0 or y_max>height):
            return True
        
        return False
    
    image_size = image.shape[:2]    
    filtered_indices = torch.ones(len(bboxes), dtype=torch.bool)
    
    # Identify bboxes within image
    for i, bbox in enumerate(bboxes):
        if is_bbox_outside_image(bbox, image_size):
            filtered_indices[i] = False

    return filtered_indices

def merge_bboxes_by_iou(bboxes: torch.Tensor,
                        scores: torch.Tensor,
                        iou_threshold: float) -> torch.Tensor:
    """
    Merge bounding boxes that have high pairwise IoU overlap.

    Bounding boxes whose Intersection over Union (IoU) exceeds the given 
    `iou_threshold` are grouped together and combined into a single box.

    Args:
        bboxes (torch.Tensor): Tensor of shape (N, 4) containing bounding boxes 
            in (x1, y1, x2, y2) format.
        scores (torch.Tensor): Tensor of shape (N,) containing the confidence 
            scores associated with each bounding box.
        iou_threshold (float): Threshold for grouping boxes. Boxes with IoU 
            greater than this value are merged into a single group.

    Returns:
        torch.Tensor: Tensor of shape (M, 4) containing the merged bounding boxes.
    """
    def cluster_bboxes_by_iou(bboxes : torch.Tensor,
                              scores: torch.Tensor,
                              iou_threshold: float) -> List[torch.Tensor]:
        """
        Group bounding boxes into clusters based on pairwise IoU overlap.

        Bounding boxes whose Intersection over Union (IoU) exceeds `iou_threshold`
        are placed into the same cluster.

        Args:
            bboxes (torch.Tensor): Tensor of shape (N, 4) containing bounding boxes
                in (x1, y1, x2, y2) format.
            scores (torch.Tensor): Tensor of shape (N,) containing confidence scores
                for each bounding box.
            iou_threshold (float): IoU threshold above which two boxes are considered
                to belong to the same cluster.

        Returns:
            List[torch.Tensor]: A list of merged bounding boxes (each of shape (4,)).
        """

        indices = torch.argsort(-scores)

        clustered_bboxes = []

        while len(indices) > 0:
            iou = box_iou(bboxes[indices[0]].unsqueeze(0), bboxes[indices])
            overlapped = torch.nonzero( iou[0] >= iou_threshold ).squeeze(1)
            non_overlapped = torch.nonzero( iou[0] < iou_threshold ).squeeze(1)
            clustered_bboxes.append(bboxes[indices[overlapped]])
            indices = indices[non_overlapped]

        return clustered_bboxes
    
    def merge_bboxes(bboxes: torch.Tensor) -> torch.Tensor:
        """
        Merge multiple bounding boxes into a single box that encloses them all.

        The merged bounding box is defined by taking:
        - the minimum x1 and y1 across all boxes, and
        - the maximum x2 and y2 across all boxes.

        This ensures the merged box fully contains every bounding box in the input cluster.

        Args:
            bboxes (torch.Tensor): Tensor of shape (K, 4), where each row represents a
                bounding box in (x1, y1, x2, y2) format.

        Returns:
            torch.Tensor: A tensor of shape (4,) representing the merged bounding box
        """

        top_left, _ = torch.min(bboxes[:, 0:2], dim=0)
        bottom_right, _ = torch.max(bboxes[:, 2:4], dim=0)

        merged_bbox= torch.tensor([top_left[0], top_left[1], bottom_right[0], bottom_right[1]])

        return merged_bbox
    
    clustered_bboxes = cluster_bboxes_by_iou(bboxes,
                                     scores,
                                     iou_threshold) 
        
    # merge bboxes in each cluster
    merged_bboxes = []

    for cluster in clustered_bboxes:
        
        merged_bbox = merge_bboxes(cluster)
        merged_bboxes.append(merged_bbox)
    
    # Convert List to Tensor
    merged_bboxes = torch.stack(merged_bboxes)

    return merged_bboxes
    
def tighten_bboxes_by_variance(image :np.ndarray,
                               bboxes: torch.Tensor,
                               variance_threshold: float) -> torch.Tensor:
    """
    Tighten bounding boxes by comparing edge variance to the overall image variance.

    For each bounding box, this function computes the pixel variance along each of
    its four edges (top, bottom, left, right) and compares it to the global image
    variance. If the ratio (edge_variance / image_variance) is below the specified
    variance_threshold, the edge is assumed to contain background and is moved
    inward by one pixel.

    Args:
        image (np.ndarray): the orginal image.
        bboxes (torch.Tensor): Tensor of shape (N, 4), containing bounding boxes
            in (x1, y1, x2, y2) format.
        variance_threshold (float): Threshold ratio used to determine whether to
            tighten a bounding box edge.

    Returns:
        torch.Tensor: Tensor of shape (N, 4) containing the refined (tightened)
            bounding boxes.
    """
    
    def determine_roi_by_variance(image: Image,
                                  global_variance: float,
                                  variance_threshold: float) -> torch.Tensor:
        """
        Determine a tightened region of an image based on local edge variance.

        This function analyzes the pixel variance along the four edges (top, bottom,
        left, right) of the given image region. Each edge's variance is compared to 
        the global image variance. If the ratio (edge_variance / global_variance) is 
        below the specified threshold, that edge is assumed to contain background and 
        the region is tightened by moving that edge inward by one pixel.

        Args:
            image (np.ndarray): The image region to analyze, typically a cropped portion 
                of the original image.
            global_variance (float): The variance of the entire original image.
            variance_threshold (float): Threshold ratio used to determine whether an 
                image edge should be tightened inward.

        Returns:
            torch.Tensor: A tensor of shape (4,) representing the inward pixel offsets 
                for each edge in the order (left, top, right, bottom). Positive values 
                indicate inward tightening.
        """

        def create_mask(image_size : Tuple[int, int],
                        coordinates: Tuple[int, int, int, int]) -> Image:
            """
            Create a binary mask image with a filled rectangular region at the specified coordinates.

            The function initializes a blank (black) mask of the given image size and fills
            the region defined by `coordinates` with white pixels (value 255).

            Args:
                image_size (Tuple[int, int]): The size of the mask as (height, width).
                coordinates (Tuple[int, int, int, int]): The rectangle coordinates defined as
                    (x_min, y_min, x_max, y_max), representing the region to be filled.

            Returns:
                PIL.Image.Image: A binary (grayscale) mask image where the specified region
                    is filled with 255 and the rest is 0.
            """
            mask = Image.new(mode="L", size=image_size, color=0)
            draw = ImageDraw.Draw(mask)
            draw.rectangle([coordinates[0], coordinates[1], coordinates[2], coordinates[3]], fill=255)

            return mask
        
        width, height = image.size

        x_min= 0
        y_min= 0
        x_max= width
        y_max= height

        coordinates_status = torch.zeros(4, dtype=bool)


        for i in range(width):

            if not coordinates_status[0]:
                mask = create_mask((width, height), (i, 0, i+1, height))
                left_local_variance = ImageStat.Stat(image, mask).var[0]

                left_variance_ratio = left_local_variance / global_variance
            
                if abs(left_variance_ratio) > variance_threshold:
                    x_min=i
                    coordinates_status[0] = True

                
            if not coordinates_status[2]:
                mask = create_mask((width, height), (width-(i+1), 0, width-i, height))
                right_lacal_variance = ImageStat.Stat(image, mask).var[0]

                right_variance_ratio = right_lacal_variance / global_variance

                if abs(right_variance_ratio) > variance_threshold:
                    x_max = width-i
                    coordinates_status[2] = True


        for i in range(height):

            if not coordinates_status[1]:
                mask = create_mask((width, height), (0, i, width, i+1))
                top_local_variance = ImageStat.Stat(image, mask).var[0]

                top_variance_ratio = top_local_variance / global_variance

                if abs(top_variance_ratio) > variance_threshold:
                    y_min=i
                    coordinates_status[1] = True
                                    
            if not coordinates_status[3]:
                mask = create_mask((width, height), (0, height-(i+1), width, height-i))
                bottom_local_variance = ImageStat.Stat(image, mask).var[0]
            
                bottom_variance_ratio = bottom_local_variance / global_variance

                if abs(bottom_variance_ratio) > variance_threshold:
                    y_max = height-i
                    coordinates_status[3] = True

        return torch.tensor([x_min, y_min, x_max, y_max])

    def is_bbox_valid(bbox : torch.Tensor) -> bool :
        """
        Check whether a bounding box has valid geometry.

        A bounding box is considered valid if its coordinates satisfy:
            x_min < x_max  and  y_min < y_max

        Args:
            bbox (torch.Tensor): A tensor of shape (4,) representing a bounding box
                in (x_min, y_min, x_max, y_max) format.

        Returns:
            bool: True if the bounding box is valid, False otherwise.
        """

        if (bbox[0] >= bbox[2]) or (bbox[1] >= bbox[3]):
            return False
        
        return True
    
    image = Image.fromarray(image)

    global_variance = ImageStat.Stat(image).var[0]

    if global_variance!=0:

        for i, bbox in enumerate(bboxes):
            
            cropped_image = image.crop(tuple(bbox.tolist()))
            roi_coordinates = determine_roi_by_variance(cropped_image,
                                                           global_variance,
                                                           variance_threshold)
            
            if is_bbox_valid(roi_coordinates) :
            
                adjusted_bbox = torch.tensor(
                        [bbox[0]+roi_coordinates[0],
                        bbox[1]+roi_coordinates[1],
                        bbox[0]+roi_coordinates[2],
                        bbox[1]+roi_coordinates[3]]
                        )

                bboxes[i] = adjusted_bbox

    return bboxes

def identify_smaller_bboxes_by_overlap(bboxes: torch.Tensor,
                                      overlap_threshold: float) -> torch.Tensor:
    """
    Identify bounding boxes that are significantly overlapped by larger boxes.

    For each pair of bounding boxes, the intersection area is computed. If the ratio 
    (intersection_area / area_of_smaller_box) exceeds `overlap_threshold`, the smaller 
    box is considered redundant and marked for removal.

    Args:
        bboxes (torch.Tensor): Tensor of shape (N, 4), containing bounding boxes in 
            (x1, y1, x2, y2) format.
        overlap_threshold (float): Threshold ratio used to determine if a smaller box 
            is excessively overlapped by another box.

    Returns:
        torch.Tensor: Boolean mask or index tensor indicating which bounding boxes 
            should be retained after filtering.
    """

    def compute_intersection(bbox: torch.Tensor,
                             other_bboxes: torch.Tensor) -> torch.Tensor:
        """
        Computes the intersection areas between a bounding box and multiple other bounding boxes.

        Args:
            bbox (Tensor[4]): A single bounding box represented as (x1, y1, x2, y2).
            other_bboxes (Tensor[M, 4]): A tensor containing M bounding boxes, each represented as (x1, y1, x2, y2).

        Returns:
            Tensor[M]: A tensor containing the intersection areas between bbox and each of the other_bboxes.
        """
        x1 = torch.maximum(bbox[0], other_bboxes[:, 0])
        y1 = torch.maximum(bbox[1], other_bboxes[:, 1])
        x2 = torch.minimum(bbox[2], other_bboxes[:, 2])
        y2 = torch.minimum(bbox[3], other_bboxes[:, 3])

        # Compute width and height of the intersection rectangle
        intersection_width = torch.clamp(x2 - x1, min=0)
        intersection_height = torch.clamp(y2 - y1, min=0)

        # Compute and return the intersection areas
        return intersection_width * intersection_height

    num_bboxes = len(bboxes)

    if num_bboxes== 0:
        return bboxes  # Return empty tensor if there are no bounding boxes

    # Calculate areas for all bounding boxes
    areas = (bboxes[:, 2] - bboxes[:, 0]) * (bboxes[:, 3] - bboxes[:, 1])

    # Prepare a tensor to track boxes to keep
    filtered_indices = torch.ones(len(bboxes), dtype=torch.bool)

    # Sort bboxes by area in descending order (optional for consistent results)
    sorted_indices = torch.argsort(areas, descending=True)

    bboxes = bboxes[sorted_indices]
    areas = areas[sorted_indices]

    for i in range(num_bboxes):
        
        if not filtered_indices[i] or i+1 >= num_bboxes:
            continue
        
        # Compute intersection with all remaining boxes
        intersection_areas = compute_intersection(bboxes[i], bboxes[i+1:])

        # Calculate overlap ratio relative to both boxes
        overlap_ratios = intersection_areas / areas[i + 1:]

        # Determine which boxes to suppress
        mask =  overlap_ratios > overlap_threshold
 
        filtered_indices[i + 1:][mask] = False

    return sorted_indices[filtered_indices]

def apply_nms(bboxes:torch.Tensor,
              scores:torch.Tensor,
              iou_threshold: float) -> torch.Tensor:
    """
    Apply Non-Maximum Suppression (NMS) to filter overlapping bounding boxes.

    This function removes redundant bounding boxes that have a high Intersection over
    Union (IoU) overlap with higher-scoring boxes. It returns the indices of the boxes
    that are retained after suppression.

    Args:
        bboxes (torch.Tensor): Tensor of shape (N, 4) containing bounding boxes in
            (x1, y1, x2, y2) format.
        scores (torch.Tensor): Tensor of shape (N,) containing confidence scores
            associated with each bounding box.
        iou_threshold (float): IoU threshold for suppression. Boxes with IoU greater
            than this value are removed in favor of higher-scoring boxes.

    Returns:
        torch.Tensor: 1D tensor of indices corresponding to the bounding boxes that
            are kept after NMS. The indices can be used to index into `bboxes` and
            `scores` to retrieve the filtered detections.
    """
    
    # Create label_indices — all zeros since it's single-class
    label_indices = torch.zeros(len(bboxes), dtype=torch.int64)

    bboxes, filtered_indices = batched_nms(bboxes, scores, label_indices, dict(iou_threshold=iou_threshold, type='nms'))

    return filtered_indices 

def identify_conflict_masks_by_overlap(masks: torch.Tensor, overlap_threshold: float) -> torch.Tensor:
    """
    Identify conflict masks based on excessive overlap with other masks.

    This function analyzes a set of predicted segmentation masks and determines
    which ones exhibit inconsistent or excessive overlap with the others. For each
    mask, the algorithm computes how many of its pixels fall inside regions where 
    multiple active masks overlap. Dividing this value by the mask's total area 
    yields an overlap ratio. Masks whose overlap ratio exceeds the given threshold 
    are marked as conflicts, and the process repeats iteratively until no remaining 
    mask violates the threshold.

    This behaves like a lightweight watershed-style refinement, identifying masks 
    that are over-merged, fragmented, or generally inconsistent based on their 
    overlap patterns.

    Args:
        masks (torch.Tensor): Boolean or binary tensor of shape (N, H, W) containing 
            N segmentation masks.
        overlap_threshold (float): Threshold applied to the overlap ratio. Masks 
            whose ratio exceeds this value are considered conflict masks.

    Returns:
        torch.Tensor: Boolean tensor of shape (N,) indicating which masks are 
            retained (`True`) and which ones are identified as conflicts (`False`). 
            This output can be used to filter the original `masks` tensor.
    """

    filtered_indices = torch.ones(len(masks), dtype=torch.bool)

    while True:
        
        filtered_masks = masks[filtered_indices]                                
        
        aggregated_mask = filtered_masks.sum(dim=0)                   

        overlap_maps = aggregated_mask.unsqueeze(0) * filtered_masks        

        filtered_masks_areas = filtered_masks.sum(dim=(1, 2))                   
        overlapping_pixels_counts = (overlap_maps > 1).sum(dim=(1, 2))                   

        overlap_ratios = overlapping_pixels_counts.float() / filtered_masks_areas.float()                 # (K,)

        max_overlap_ratio, index_of_max_overlap_ratio = overlap_ratios.max(dim=0)

        if max_overlap_ratio > overlap_threshold:
            true_indices = torch.nonzero(filtered_indices).flatten()
            selected_index_to_remove = true_indices[index_of_max_overlap_ratio]
            filtered_indices[selected_index_to_remove] = False
        else:
            break

    return filtered_indices