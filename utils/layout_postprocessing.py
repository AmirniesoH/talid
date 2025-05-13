import torch
from torchvision.ops.boxes import box_iou
from PIL import Image, ImageStat, ImageDraw
from typing import List, Tuple
import numpy as np

def identify_bboxes_within_image(bboxes: torch.Tensor, image_size: Tuple) -> torch.Tensor:
    """
    Identifies which bounding boxes are fully contained within the image boundaries.

    This function checks each bounding box to determine if it lies entirely within the 
    specified image dimensions. It returns a boolean mask indicating valid boxes.

    Args:
        bboxes (Tensor[N, 4]): Bounding boxes in (x1, y1, x2, y2) format,
            where 0 <= x1 < x2 and 0 <= y1 < y2.
        image_size (Tuple[int, int]): Size of the image as (height, width).

    Returns:
        Tensor[N]: A boolean tensor where each element is True if 
            the corresponding bounding box is fully within the image boundaries, and False otherwise.
    """
    def is_bbox_outside_image(bbox : torch.Tensor, image_size : Tuple) -> bool :
        """
        Checks whether a bounding box lies partially or completely outside the image boundaries.

        This function returns `True` if any part of the bounding box falls outside the image dimensions, 
        and `False` only if the entire bounding box is fully contained within the image.

        Args:
            bbox (Tensor[4]): A single bounding box in (x1, y1, x2, y2) format,
                where 0 <= x1 < x2 and 0 <= y1 < y2.
            image_size (Tuple[int, int]): Size of the image as (height, width).

        Returns:
            bool: `True` if the bounding box is partially or fully outside the image boundaries,
                `False` if it is completely contained within the image.
        """
        height , width = image_size
        x_min, y_min, x_max, y_max = map(int, bbox)

        if x_min<0 or x_max>width or y_min<0 or y_max>height:
            return True
        
        return False
    
    filtered_indices = torch.ones(len(bboxes), dtype=torch.bool)
    
    for i, bbox in enumerate(bboxes):
        if is_bbox_outside_image(bbox, image_size):
            filtered_indices[i] = False

    return filtered_indices

def cluster_detections_by_nms(bboxes : torch.Tensor, scores: torch.Tensor, iou_threshold: float) -> List[torch.Tensor]:
    """
    Applies the Non-Maximum Suppression (NMS) algorithm to filter overlapping bounding boxes based on their score.
    
    Note that this algorithm, unlike nms, groups bounding boxes that overlap significantly into clusters.
    
    Args:
        bboxes (Tensor[N, 4]): Bounding boxes to cluster, in (x1, y1, x2, y2) format, 
            where 0 <= x1 < x2 and 0 <= y1 < y2.
        scores (Tensor[N]): Scores associated with each bounding box.
        iou_threshold (float): IoU threshold above which boxes are considered to belong 
            to the same cluster.

    Returns:
        List[M]: A list containing M clusters of bounding boxes. 
            Each cluster is a tensor of shape (N, 4), where each bounding box is in (x1, y1, x2, y2) format.
    """

    indices = torch.argsort(-scores)

    clustered_detections = {
        "bboxes":[],
        "scores":[]
    }

    while len(indices) > 0:
        iou = box_iou(bboxes[indices[0]].unsqueeze(0), bboxes[indices])
        overlapped = torch.nonzero( iou[0] >= iou_threshold ).squeeze(1)
        non_overlapped = torch.nonzero( iou[0] < iou_threshold ).squeeze(1)
        clustered_detections["bboxes"].append(bboxes[indices[overlapped]])
        clustered_detections["scores"].append(scores[indices[overlapped]])
        indices = indices[non_overlapped]

    return clustered_detections

def merge_bboxes(bboxes: torch.Tensor) -> torch.Tensor:
    """
    merges a set of bounding boxes by calculating the minimum and maximum 
    coordinates along the x and y axes.

    For a given set of boxes, the function calculates:
        - `x_min`: The minimum x-coordinate among all bounding boxes.
        - `y_min`: The minimum y-coordinate among all bounding boxes.
        - `x_max`: The maximum x-coordinate among all bounding boxes.
        - `y_max`: The maximum y-coordinate among all bounding boxes.

    These values define the smallest bounding box that contains all of the input boxes.

    Args:
        bboxes (Tensor[N, 4]): A tensor containing N bounding boxes, where each box 
            is represented as (x1, y1, x2, y2), with the format:
            - (x1, y1): top-left corner
            - (x2, y2): bottom-right corner

    Returns:
        List[4]: A list containing the aggregated bounding box in the form 
            (x_min, y_min, x_max, y_max), which bounds all the input boxes.
    """
    top_left, _ = torch.min(bboxes[:, 0:2], dim=0)
    bottom_right, _ = torch.max(bboxes[:, 2:4], dim=0)

    merged_bbox= torch.tensor([top_left[0], top_left[1], bottom_right[0], bottom_right[1]])

    return merged_bbox

def identify_high_overlap_bboxes(bboxes: torch.Tensor, scores:torch.Tensor, overlap_threshold : float) -> torch.Tensor:
    """
    identifies bounding boxes that have a high degree of overlap with another bounding box.

    A bounding box is identified as overlapping if the intersection area between two bounding boxes 
    is greater than a specified threshold relative to the area of one of the boxes.

    Args:
        bboxes (Tensor[N, 4]): A tensor containing N bounding boxes, each represented as (x1, y1, x2, y2).
            - (x1, y1): Top-left corner of the bounding box.
            - (x2, y2): Bottom-right corner of the bounding box.
        scores (Tensor[N]): Scores associated with each bounding box.
        threshold (float): A value between 0 and 1 indicating the maximum allowable overlap.
            If the intersection area divided by the area of either bounding box exceeds this threshold,
            one of the bounding boxes is removed. Default is 0.5.

    Returns:
        Tensor: A boolean tensor mask where True indicates the bounding box is kept.
    """

    def compute_intersection(bbox, other_bboxes):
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
    scores = scores[sorted_indices]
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
        mask = (scores[i+1:] < scores[i]) & mask
 
        filtered_indices[i + 1:][mask] = False

    # Return filtered boxes, restoring original order
    return sorted_indices[filtered_indices] 

def tighten_bboxes(image : np.ndarray, bboxes : torch.Tensor, variance_threshold : float) -> torch.Tensor :
    """
    Tightens bounding boxes by removing unimportant regions, focusing on relevant content.
    
    Args:
        bboxes (Tensor[N, 4]): A tensor containing bounding boxes in the format (x_min, y_min, x_max, y_max).
        delta_variance_threshold (float): Threshold for identifying optimal margins to exclude insignificant regions from bounding boxes.

    Returns:
        Tensor: A tensor of tightened bounding boxes adjusted to enclose only relevant regions.
    
    """
    
    def determine_optimal_margin(image : Image, global_variance : float ,epsilon: float) -> torch.Tensor:
        """
        Determines the optimal margin of an image based on the variance of pixel values
        along vertical and horizontal lines. This function finds the coordinates (x_min, y_min, 
        x_max, y_max) that define the region of interest (ROI) in the image, based on where the 
        delta variance ratio between a line and the entire image exceeds a given threshold (epsilon).
        
        The algorithm works as follows:
        - For vertical lines, it starts at the leftmost and rightmost edges of the image and 
        moves right and left, respectively. For each vertical line, it calculates the variance 
        of the line and computes the variance ratio, which is the variance of the line divided 
        by the total variance of the entire image. The algorithm stops moving the line when the 
        delta ratio exceeds the epsilon threshold, and (the corresponding x-coordinate - 1) is stored.
        - Similarly, for horizontal lines, it starts at the topmost and bottommost edges of the 
        image and moves downward and upward, respectively. The variance of the line is compared 
        to the image's total variance, and (the y-coordinate -1) is stored when the delta ratio exceeds epsilon.
        
        Args:
            image (np.ndarray): The input image (height x width).
            epsilon (float): The threshold ratio of line variance to image variance. This determines 
                            when the variance of a line is significantly larger than the total 
                            image variance.
        
        Returns:
            Tensor : A tenosr containing the coordinates of the margin: (x_min, y_min, x_max, y_max).
                        These coordinates define the region of interest (ROI) in the image.
        """

        def create_mask(image_size : Tuple, coordinates: Tuple) -> Image:
            """
            Creates a binary mask image.

            The function generates a binary image where a rectangle defined by the provided coordinates is filled with a white color (255), and the rest of the image is black (0).
            The size of the mask image is specified by `image_size`.

            Args:
                image_size (tuple): A tuple (width, height) representing the size of the output mask image.
                coordinates (tuple): A tuple (x1, y1, x2, y2) representing the coordinates of the rectangle.
                    - (x1, y1): top-left corner of the rectangle.
                    - (x2, y2): bottom-right corner of the rectangle.

            Returns:
                Image: A binary mask image with the specified size, where the rectangle is white (255) and the rest is black (0).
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
            
                if abs(left_variance_ratio) > epsilon:
                    x_min=i
                    coordinates_status[0] = True

                
            if not coordinates_status[2]:
                mask = create_mask((width, height), (width-(i+1), 0, width-i, height))
                right_lacal_variance = ImageStat.Stat(image, mask).var[0]

                right_variance_ratio = right_lacal_variance / global_variance

                if abs(right_variance_ratio) > epsilon:
                    x_max = width-i
                    coordinates_status[2] = True


        for i in range(height):

            if not coordinates_status[1]:
                mask = create_mask((width, height), (0, i, width, i+1))
                top_local_variance = ImageStat.Stat(image, mask).var[0]

                top_variance_ratio = top_local_variance / global_variance

                if abs(top_variance_ratio) > epsilon:
                    y_min=i
                    coordinates_status[1] = True
                                    
            if not coordinates_status[3]:
                mask = create_mask((width, height), (0, height-(i+1), width, height-i))
                bottom_local_variance = ImageStat.Stat(image, mask).var[0]
            
                bottom_variance_ratio = bottom_local_variance / global_variance

                if abs(bottom_variance_ratio) > epsilon:
                    y_max = height-i
                    coordinates_status[3] = True

        return torch.tensor([x_min, y_min, x_max, y_max])

    def is_bbox_valid(bbox : torch.Tensor) -> bool :
        """
        Checks the validity of bounding boxes by ensuring that the coordinates are properly ordered.

        Args:
            x1 (float): The x-coordinate of the top-left corner of the bounding box.
            y1 (float): The y-coordinate of the top-left corner of the bounding box.
            x2 (float): The x-coordinate of the bottom-right corner of the bounding box.
            y2 (float): The y-coordinate of the bottom-right corner of the bounding box.

        Returns:
            bool: `True` if the bounding box is valid (i.e., x1 <= x2 and y1 <= y2), `False` otherwise.
        
        """

        if (bbox[0] >= bbox[2]) or (bbox[1] >= bbox[3]):
            return False
        
        return True
    
    image = Image.fromarray(image)

    global_variance = ImageStat.Stat(image).var[0]

    if global_variance!=0:

        for i, bbox in enumerate(bboxes):
            
            cropped_image = image.crop(tuple(bbox.tolist()))
            optimal_cordinates = determine_optimal_margin(cropped_image, global_variance, variance_threshold)
            

            if is_bbox_valid(optimal_cordinates) :
            
                adjusted_bbox = torch.tensor(
                        [bbox[0]+optimal_cordinates[0],
                        bbox[1]+optimal_cordinates[1],
                        bbox[0]+optimal_cordinates[2],
                        bbox[1]+optimal_cordinates[3]]
                        )

                bboxes[i] = adjusted_bbox

    return bboxes






