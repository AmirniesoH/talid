import torch
import numpy as np
from detectron2.layers import batched_nms
from torchvision.ops.boxes import box_iou
from PIL import Image, ImageStat, ImageDraw


def perform_nms(bboxes : torch.Tensor, scores: torch.Tensor, label_indices: torch.Tensor, iou_threshold: float) -> torch.Tensor:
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

    filtered_idx = batched_nms(bboxes, scores, label_indices, iou_threshold)

    return filtered_idx 

def cluster_detections_by_iou(bboxes : torch.Tensor, label_indices: torch.Tensor, iou_threshold: float) ->list:
    """
    Clusters bounding boxes based on their Intersection-over-Union (IoU).

    This function groups bounding boxes that have an IoU greater than the specified threshold. 
    All boxes with significant overlap (according to the IoU threshold) are assigned to the same cluster. 
    The function returns a tensor where each cluster contains a set of bounding boxes.

    Args:
        bboxes (Tensor[N, 4]): Bounding boxes to cluster, in (x1, y1, x2, y2) format, 
            where 0 <= x1 < x2 and 0 <= y1 < y2.
        labels_indices (Tensor[N]): A tensor containing the labels corresponding to each bounding box.
        iou_threshold (float): IoU threshold above which boxes are considered to belong 
            to the same cluster.

    Returns:
        List[M]: A list containing M clusters of detections. 
            Each cluster is a tensor of shape (N, 5), where each detection is in (x1, y1, x2, y2, label) format.
    """
    indices = torch.arange(len(bboxes))
    label_indices = label_indices.unsqueeze(1)


    clusters = []

    while len(indices) > 0:
            iou = box_iou(bboxes[indices[0]].unsqueeze(0), bboxes[indices])
            overlapped = torch.nonzero( iou[0] > iou_threshold ).squeeze(1)
            non_overlapped = torch.nonzero( iou[0] < iou_threshold ).squeeze(1)
            detection = torch.cat((bboxes[indices[overlapped]],label_indices[indices[overlapped]]), dim=1)
            clusters.append(detection)
            indices = indices[non_overlapped]

    return clusters

def cluster_detections_by_nms(bboxes : torch.Tensor, scores: torch.Tensor, iou_threshold: float) -> list:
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

    clusters = []

    while len(indices) > 0:
            iou = box_iou(bboxes[indices[0]].unsqueeze(0), bboxes[indices])
            overlapped = torch.nonzero( iou[0] > iou_threshold ).squeeze(1)
            non_overlapped = torch.nonzero( iou[0] < iou_threshold ).squeeze(1)
            if overlapped.numel()!=0:
                clusters.append(bboxes[indices[overlapped]])
            indices = indices[non_overlapped]

    return clusters

def trim_bboxes(img : Image, bboxes : torch.Tensor, epsilon : float) -> torch.Tensor :
    """
    Removes insignificant regions from bounding boxes by filtering out unimportant pixels.

    Args:
        bboxes (Tensor[N, 4]): A tensor containing bounding boxes in the format (x_min, y_min, x_max, y_max).
        
    Returns:
        Tensor: A tensor of refined bounding boxes with insignificant regions removed.
    """
    global_varience = ImageStat.Stat(img).var[0]

    if global_varience!=0:
        for i, bbox in enumerate(bboxes):
            
            cropped_img = img.crop(tuple(bbox.tolist()))

            optimal_cordinates = determine_optimal_margin(cropped_img, epsilon, global_varience)
            
            updated_optimal_cordinates_based_on_bbox = (bbox[0]+optimal_cordinates[0],
                                                        bbox[1]+optimal_cordinates[1],
                                                        bbox[0]+optimal_cordinates[2],
                                                        bbox[1]+optimal_cordinates[3]) 
            
            bbox = update_bbox_based_on_margin(bbox, updated_optimal_cordinates_based_on_bbox)

            # bbox = torch.tensor([bbox[0]+optimal_cordinates[0],
            #                     bbox[1]+optimal_cordinates[1],
            #                     bbox[0]+optimal_cordinates[2],
            #                     bbox[1]+optimal_cordinates[3]])

            bboxes[i] = bbox

    return bboxes



    


def identity_common_labels(label_indices: torch.Tensor) -> torch.Tensor:
    """
    Identifies the bounding boxes with the most frequent label by analyzing the label indices.

    Args:
        labels_indices (Tensor[N]): A tensor containing the labels corresponding to each bounding box.

    Returns:
        Tensor: A boolean tensor mask where True indicates the label is kept.
    """
    # Count occurrences of each label
    unique_labels, counts = torch.unique(label_indices, return_counts=True)

    #   Get the maximum count  
    max_count = counts.max()

    # Get indices of the most frequent label(s)
    most_frequent_indices = (counts == max_count).nonzero(as_tuple=True)[0]

    filtered_idx = torch.isin(label_indices , unique_labels[most_frequent_indices])

    return filtered_idx

def aggregate_bboxes(bboxes: torch.Tensor) -> torch.Tensor:
    """
    Aggregates a set of bounding boxes by calculating the minimum and maximum 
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

    aggregated_bbox= torch.tensor([top_left[0], top_left[1], bottom_right[0], bottom_right[1]])

    return aggregated_bbox

def determine_optimal_margin(img : Image, epsilon: float, global_varience : float) -> tuple:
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
        img (PIL.Image): The input image (height x width).
        epsilon (float): The threshold ratio of line variance to image variance. This determines 
                         when the variance of a line is significantly larger than the total 
                         image variance.
    
    Returns:
        Tuple : A tuple containing the coordinates of the margin: (x_min, y_min, x_max, y_max).
                      These coordinates define the region of interest (ROI) in the image.
    """

    def create_mask(image_size : tuple, coordinates: tuple) -> Image:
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
    

    width, height = img.size

    # global_varience = ImageStat.Stat(img).var[0]

    x_min= 0
    y_min= 0
    x_max= width
    y_max= height

    coordinates_status = torch.zeros(4, dtype=bool)

    for i in range(width):
        
        # if i >= (width-i) and not not coordinates_status[0] and not coordinates_status[2]:
        #     break

        if not coordinates_status[0]:
            mask = create_mask((width, height), (i, 0, i+1, height))
            varience_left_margin_line = ImageStat.Stat(img, mask).var[0]

            varience_ratio_left_margin_line_1 = varience_left_margin_line / global_varience
            
            #intialize varience_ratio_left_margin_line
            if i == 0:
                varience_ratio_left_margin_line_0 = varience_ratio_left_margin_line_1

            
            delta_varience_ratio_left_margin_line =  varience_ratio_left_margin_line_1 - varience_ratio_left_margin_line_0 

            if abs(delta_varience_ratio_left_margin_line) > epsilon:
                x_min=i
                coordinates_status[0] = True

            varience_ratio_left_margin_line_0 = varience_ratio_left_margin_line_1

            
        if not coordinates_status[2]:
            mask = create_mask((width, height), (width-(i+1), 0, width-i, height))
            varience_right_margin_line = ImageStat.Stat(img, mask).var[0]

            varience_ratio_right_margin_line_1 = varience_right_margin_line / global_varience

            #intialize varience_ratio_right_margin_line
            if i == 0:
                varience_ratio_right_margin_line_0 = varience_ratio_right_margin_line_1

            delta_varience_ratio_right_margin_line =  varience_ratio_right_margin_line_1 - varience_ratio_right_margin_line_0 

            if abs(delta_varience_ratio_right_margin_line) > epsilon:
                x_max = width-i
                coordinates_status[2] = True

            varience_ratio_right_margin_line_0 = varience_ratio_right_margin_line_1

    for i in range(height):

        # if i >= (height-i) and not coordinates_status[1] and not coordinates_status[3] :
        #     break

        if not coordinates_status[1]:
            mask = create_mask((width, height), (0, i, width, i+1))
            varience_top_margin_line = ImageStat.Stat(img, mask).var[0]

            varience_ratio_top_margin_line_1 = varience_top_margin_line / global_varience

            #intialize varience_ratio_top_margin_line
            if i == 0:
                varience_ratio_top_margin_line_0 = varience_ratio_top_margin_line_1

            delta_varience_ratio_top_margin_line =  varience_ratio_top_margin_line_1 - varience_ratio_top_margin_line_0 

            if abs(delta_varience_ratio_top_margin_line) > epsilon:
                y_min=i
                coordinates_status[1] = True
            
            varience_ratio_top_margin_line_0 = varience_ratio_top_margin_line_1
            
        if not coordinates_status[3]:
            mask = create_mask((width, height), (0, height-(i+1), width, height-i))
            varience_bottom_margin_line = ImageStat.Stat(img, mask).var[0]
        
            varience_ratio_bottom_margin_line_1 = varience_bottom_margin_line / global_varience

            #intialize varience_ratio_bottom_margin_line
            if i == 0:
                varience_ratio_bottom_margin_line_0 = varience_ratio_bottom_margin_line_1

            delta_varience_ratio_bottom_margin_line =  varience_ratio_bottom_margin_line_1 - varience_ratio_bottom_margin_line_0 

            if abs(delta_varience_ratio_bottom_margin_line) > epsilon:
                y_max = height-i
                coordinates_status[3] = True

            varience_ratio_bottom_margin_line_0 = varience_ratio_bottom_margin_line_1

    return (x_min, y_min, x_max, y_max)

def update_bbox_based_on_margin(bbox : torch.Tensor, coordinates : tuple) -> torch.Tensor:
    """
    Adjusts bounding boxes based on a specified margin, ensuring that the bounding box coordinates
    do not fall outside the defined margins. The function updates the bounding box coordinates 
    so that they are constrained by the margins, ensuring that each coordinate is within its respective margin.

    Args:
        # bboxes (Tensor[N, 4]): A tensor containing N bounding boxes, each represented as (x_min, y_min, x_max, y_max).
        bbox (Tensor[4]): A tensor represented as (x_min, y_min, x_max, y_max).
        coordinates (tuple): A tuple representing the left, top, right, and bottom margins (left_margin, top_margin, right_margin, bottom_margin).

    Returns:
        # Tensor[N, 4]: The updated bounding boxes with coordinates constrained by the specified margins.
        Tensor[4]: The updated bounding box with coordinates constrained by the specified margins.

    """

    # for bbox in bboxes:
    #     if bbox[0]<coordinates[0] and coordinates[0]<bbox[2]:
    #         bbox[0] = coordinates[0]
    #     if bbox[1]<coordinates[1] and coordinates[1]<bbox[3]:
    #         bbox[1] = coordinates[1]

    #     if bbox[2]>coordinates[2] and coordinates[2]>bbox[0]:
    #         bbox[2] = coordinates[2]
    #     if bbox[3]>coordinates[3] and coordinates[3]>bbox[1]:
    #         bbox[3] = coordinates[3]
    
    if bbox[0]<coordinates[0] and coordinates[0]<bbox[2]:
        bbox[0] = coordinates[0]
    if bbox[1]<coordinates[1] and coordinates[1]<bbox[3]:
        bbox[1] = coordinates[1]

    if bbox[2]>coordinates[2] and coordinates[2]>bbox[0]:
        bbox[2] = coordinates[2]
    if bbox[3]>coordinates[3] and coordinates[3]>bbox[1]:
        bbox[3] = coordinates[3]

    return bbox

def identity_high_overlap_bboxes(bboxes: torch.Tensor, threshold : float) -> torch.Tensor:
    """
    Removes bounding boxes that have a high degree of overlap with another bounding box.

    A bounding box is removed if the intersection area between two bounding boxes 
    is greater than a specified threshold relative to the area of one of the boxes.

    Args:
        bboxes (Tensor[N, 4]): A tensor containing N bounding boxes, each represented as (x1, y1, x2, y2).
            - (x1, y1): Top-left corner of the bounding box.
            - (x2, y2): Bottom-right corner of the bounding box.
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


    if bboxes.shape[0]== 0:
        return bboxes  # Return empty tensor if there are no bounding boxes

    # Calculate areas for all bounding boxes
    areas = (bboxes[:, 2] - bboxes[:, 0]) * (bboxes[:, 3] - bboxes[:, 1])

    # Prepare a tensor to track boxes to keep
    filtered_idx = torch.ones(len(bboxes), dtype=torch.bool)

    # Sort bboxes by area in descending order (optional for consistent results)
    sorted_indices = torch.argsort(areas, descending=True)
    bboxes = bboxes[sorted_indices]
    areas = areas[sorted_indices]

    for i in range(len(bboxes)):
        if not filtered_idx[i]:
            continue

        # Compute intersection with all remaining boxes
        intersection_area = compute_intersection(bboxes[i], bboxes[i+1:])

        # Calculate overlap ratio relative to both boxes
        overlap_i = intersection_area / areas[i]
        overlap_rest = intersection_area / areas[i + 1:]

        # Determine which boxes to suppress
        suppress_mask = (overlap_i > threshold) | (overlap_rest > threshold)
        filtered_idx[i + 1:][suppress_mask] = False

    # Return filtered boxes, restoring original order
    return sorted_indices[filtered_idx]
    


# def drop_nested_bboxes(bboxes: torch.Tensor, label_indices: torch.Tensor) -> torch.Tensor:
#     """
#     Removes bounding boxes that are fully nested within another bounding box with the same label.

#     A bounding box is considered nested within another if:
#         - The top-left corner (x1, y1) is within the other box's top-left corner.
#         - The bottom-right corner (x2, y2) is within the other box's bottom-right corner.

#     Args:
#         bboxes (Tensor[N, 4]): A tensor containing N bounding boxes, each represented as (x1, y1, x2, y2).
#             - (x1, y1): top-left corner.
#             - (x2, y2): bottom-right corner.
#         labels (Tensor[N]): A tensor containing the labels corresponding to each bounding box.

#     Returns:
#         Tensor: A boolean tensor mask where True indicates the bounding box is kept.
#     """
#     annotated_bboxes = torch.cat(bboxes, label_indices, dim=1)
#     filtered_idx = torch.ones(bboxes.shape[0], dtype=torch.bool)

#     for i, annotated_bbox in enumerate(annotated_bboxes):
#         for candidated_annotated_bbox in annotated_bboxes:
            
#             if (
#                 annotated_bbox[4] == candidated_annotated_bbox[4] and
#                 annotated_bbox[0] > candidated_annotated_bbox[0]  and
#                 annotated_bbox[1] > candidated_annotated_bbox[1]  and 
#                 annotated_bbox[2] < candidated_annotated_bbox[2]  and 
#                 annotated_bbox[3] < candidated_annotated_bbox[3]
#                 ):

#                 filtered_idx[i]=False
    
#     return filtered_idx


# def drop_unvalidated_bboxes(bboxes:torch.Tensor, label_indices:torch.Tensor, iou_threshold : float) -> torch.Tensor:
#     """
#     Clusters bounding boxes based on IoU and removes bounding boxes with unvalidated labels 
#     (i.e., keeping boxes with the most frequent label in each cluster).
    
#     Args:
#         bboxes (Tensor[N, 4]): A tensor containing N bounding boxes, each represented as (x1, y1, x2, y2).
#         labels (Tensor[N]): A tensor containing the labels for each bounding box.
#         iou_threshold (float): IoU threshold for clustering bounding boxes.
    
#     Returns:
#         Tensor: The bounding boxes after dropping those with the least frequent label within each cluster.
#     """
