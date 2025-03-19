import torch
from mmdet.structures.mask import bitmap_to_polygon
from mmcv.ops.nms import batched_nms 
from torchvision.ops.boxes import box_iou
from PIL import Image, ImageStat, ImageDraw
from utils.logger_setup import logger
from typing import List, Tuple
import numpy as np

class PostProcessor():
    
    def __init__(self) -> None:
        pass

    def run(self, image: np.ndarray, bboxes: torch.Tensor, scores: torch.Tensor, label_indices: torch.Tensor, iou_threshold: float, overlap_threshold: float, varience_threshold: float) -> Tuple:
        
        postprocessed_bboxes = []  
        postprocessed_label_indices = []

        # Grouping by label_indices
        for label in label_indices.unique():
            
            # Find the indices corresponding to each label
            indices = (label_indices == label).nonzero(as_tuple=True)[0]
            
            # Get bboxes and scores for this label
            bboxes_per_label = bboxes[indices]
            scores_per_label = scores[indices]

            
            
            # Cluster detections by NMS
            clusters = self.__cluster_detections_by_nms(bboxes_per_label, scores_per_label, iou_threshold) 

            # handling error
            if len(clusters)==0:
                continue

            # agregating bboxes in each cluster
            postprocessed_bboxes_per_label = []
            for cluster in clusters:
                merged_bbox = self.__merge_bboxes(cluster)
                postprocessed_bboxes_per_label.append(merged_bbox)
            # convert list to a tensor
            postprocessed_bboxes_per_label = torch.stack(postprocessed_bboxes_per_label)

            # Tighten Bboxes
            postprocessed_bboxes_per_label = self.__tighten_bboxes(image, postprocessed_bboxes_per_label, varience_threshold)

            # Identity high overlap bboxes
            filtered_idx = self.__identify_high_overlap_bboxes(postprocessed_bboxes_per_label, overlap_threshold)
            # Filter out bboxes
            postprocessed_bboxes_per_label= postprocessed_bboxes_per_label[filtered_idx]

            for postprocessed_bbox in postprocessed_bboxes_per_label:
                postprocessed_bboxes.append(postprocessed_bbox)
                postprocessed_label_indices.append(label)

        if len(postprocessed_bboxes)==0:
            logger.warning("post processing is not possible.")
            return torch.tensor([]), torch.tensor([])
        
        # Convert a list to tensor
        postprocessed_bboxes = torch.stack(postprocessed_bboxes)
        postprocessed_label_indices = torch.stack(postprocessed_label_indices)

        return postprocessed_bboxes, postprocessed_label_indices






        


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

        bboxes, filtered_idx = batched_nms(bboxes, scores, label_indices, dict(iou_threshold=iou_threshold, type='nms'))

        return filtered_idx 

    def __cluster_detections_by_nms(self, bboxes : torch.Tensor, scores: torch.Tensor, iou_threshold: float) -> List:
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
                overlapped = torch.nonzero( iou[0] >= iou_threshold ).squeeze(1)
                non_overlapped = torch.nonzero( iou[0] < iou_threshold ).squeeze(1)
                # if overlapped.numel()!=0:
                clusters.append(bboxes[indices[overlapped]])
                indices = indices[non_overlapped]

        return clusters

    def __merge_bboxes(self, bboxes: torch.Tensor) -> torch.Tensor:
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

    def __identify_high_overlap_bboxes(self, bboxes: torch.Tensor, overlap_threshold : float) -> torch.Tensor:
        """
        identifies bounding boxes that have a high degree of overlap with another bounding box.

        A bounding box is identified as overlapping if the intersection area between two bounding boxes 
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
            intersection_areas = compute_intersection(bboxes[i], bboxes[i+1:])

            # Calculate overlap ratio relative to both boxes
            overlap_ratios = intersection_areas / areas[i + 1:]

            # Determine which boxes to suppress
            mask =  overlap_ratios > overlap_threshold
            filtered_idx[i + 1:][mask] = False

        # Return filtered boxes, restoring original order
        return sorted_indices[filtered_idx] 

    def __tighten_bboxes(self, image : np.ndarray, bboxes : torch.Tensor, varience_threshold : float) -> torch.Tensor :
        """
        Tightens bounding boxes by removing unimportant regions, focusing on relevant content.
        
        Args:
            bboxes (Tensor[N, 4]): A tensor containing bounding boxes in the format (x_min, y_min, x_max, y_max).
            delta_varience_threshold (float): Threshold for identifying optimal margins to exclude insignificant regions from bounding boxes.

        Returns:
            Tensor: A tensor of tightened bounding boxes adjusted to enclose only relevant regions.
        
        """
        
        def determine_optimal_margin(image : Image, global_varience : float ,epsilon: float) -> torch.Tensor:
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
                    left_local_varience = ImageStat.Stat(image, mask).var[0]

                    left_varience_ratio = left_local_varience / global_varience
                
                    if abs(left_varience_ratio) > epsilon:
                        x_min=i
                        coordinates_status[0] = True

                    
                if not coordinates_status[2]:
                    mask = create_mask((width, height), (width-(i+1), 0, width-i, height))
                    right_lacal_varience = ImageStat.Stat(image, mask).var[0]

                    right_varience_ratio = right_lacal_varience / global_varience

                    if abs(right_varience_ratio) > epsilon:
                        x_max = width-i
                        coordinates_status[2] = True


            for i in range(height):

                if not coordinates_status[1]:
                    mask = create_mask((width, height), (0, i, width, i+1))
                    top_local_varience = ImageStat.Stat(image, mask).var[0]

                    top_varience_ratio = top_local_varience / global_varience

                    if abs(top_varience_ratio) > epsilon:
                        y_min=i
                        coordinates_status[1] = True
                                        
                if not coordinates_status[3]:
                    mask = create_mask((width, height), (0, height-(i+1), width, height-i))
                    bottom_local_varience = ImageStat.Stat(image, mask).var[0]
                
                    bottom_varience_ratio = bottom_local_varience / global_varience

                    if abs(bottom_varience_ratio) > epsilon:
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

        global_varience = ImageStat.Stat(image).var[0]

        if global_varience!=0:

            for i, bbox in enumerate(bboxes):
                
                cropped_image = image.crop(tuple(bbox.tolist()))
                optimal_cordinates = determine_optimal_margin(cropped_image, global_varience, varience_threshold)
                

                if is_bbox_valid(optimal_cordinates) :
               
                    adjusted_bbox = torch.tensor(
                            [bbox[0]+optimal_cordinates[0],
                            bbox[1]+optimal_cordinates[1],
                            bbox[0]+optimal_cordinates[2],
                            bbox[1]+optimal_cordinates[3]]
                            )

                    bboxes[i] = adjusted_bbox

        return bboxes

def remove_invalid_bboxes(bboxes: torch.Tensor, image_size: List) -> torch.Tensor:
        
    def is_bbox_outside_image(bbox : torch.Tensor, image_size : List) -> bool :
        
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

def is_valid_polygon(polygon:List)->bool:
    
    x_coords = polygon[:, 0]  # Extract x coordinates
    y_coords = polygon[:, 1]  # Extract y coordinates

    xmin, xmax = min(x_coords), max(x_coords)
    ymin, ymax = min(y_coords), max(y_coords)

    if xmax==xmin or ymin==ymax:
        return False
    
    return True

def convert_polygon_to_bbox(polygon: List) -> List:

    x_coords = polygon[:, 0]  # Extract x coordinates
    y_coords = polygon[:, 1]  # Extract y coordinates

    xmin, xmax = min(x_coords), max(x_coords)
    ymin, ymax = min(y_coords), max(y_coords)
    
    return [xmin, ymin, xmax, ymax]

def convert_masks_to_polygons(masks: torch.Tensor) -> List:
    
    polygons=[]
    for mask in masks:
        contours, _ = bitmap_to_polygon(mask)
        polygons.append(contours)

    return polygons