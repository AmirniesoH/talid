from typing import Tuple
import numpy as np
import cv2

def identify_high_overlap_masks(masks: np.ndarray,overlap_threshold : float) -> np.ndarray:
    """
    Identifies masks that have a high degree of overlap with other masks.

    A mask is considered to have high overlap if the intersection area between it and any other mask
    exceeds a specified threshold relative to its own area.

    Args:
        masks (np.ndarray[N, H, W]): A numpy array containing N binary masks of size (H, W).
            Each mask should be a binary array where foreground pixels are 1 and background pixels are 0.
        overlap_threshold (float): A value between 0 and 1 indicating the overlap ratio threshold.
            If the intersection area divided by the area of a mask exceeds this threshold
            with respect to any other mask, it is marked as overlapping.

    Returns:
        np.ndarray[N]: A boolean array where True indicates the mask is kept (i.e., not excessively overlapping).
    """

    def compute_intersection(mask:np.ndarray, other_masks:np.ndarray)->np.ndarray:
        """
        Computes the intersection areas between a single mask and multiple other masks.

        Args:
            mask (np.ndarray[H, W]): A binary mask.
            other_masks (np.ndarray[M, H, W]): A numpy array of M binary masks.

        Returns:
            np.ndarray[M]: An array containing the intersection areas between the given mask and each of the other masks.
        """
        intersection_areas = np.count_nonzero(other_masks & mask, axis=(1, 2)) 

        return intersection_areas

    # Calculate areas for all masks
    areas = np.count_nonzero(masks, axis=(1, 2))

    num_masks = len(masks)
    
    if num_masks== 0:
        return masks  # Return empty tensor if there are no masks

    # Prepare an array to track masks to keep
    filtered_indices = np.ones(len(masks), dtype=bool)

    # Sort masks by area in descending order (optional for consistent results)
    sorted_indices = np.argsort(areas)[::-1]

    masks = masks[sorted_indices]
    areas = areas[sorted_indices]

   
    for i in range(num_masks):
        
        if not filtered_indices[i] or i+1>= num_masks:
            continue
        
        # Compute intersection with all remaining masks
        intersection_areas = compute_intersection(masks[i], masks[i+1:])
        
        # Calculate overlap ratio relative to both masks
        overlap_ratios = intersection_areas / areas[i + 1:]

        # Determine which masks to suppress
        invalid_masks =  overlap_ratios > overlap_threshold

        filtered_indices[i + 1:][invalid_masks] = False

    # Return filtered boxes, restoring original order
    return sorted_indices[filtered_indices] 


def trim_masks(masks: np.ndarray, trim_threshold: float) -> np.ndarray:
    """
    Reduces overlap between binary masks by subtracting shared areas.

    For each pair of masks, if the intersection area between them exceeds a specified
    threshold (relative to the smaller mask), the overlapping region is removed from
    the mask with the larger area. This helps in reducing redundant overlaps between
    masks while retaining the majority of each mask's unique region.

    Args:
        masks (np.ndarray[N, H, W]): A numpy array containing N binary masks of shape (H, W).
            Each mask is a binary array where foreground pixels are 1 and background pixels are 0.
        trim_threshold (float): A float between 0 and 1 indicating the minimum allowed overlap ratio.
            If the intersection area divided by the smaller of the two mask areas is greater than
            this threshold, the intersection is removed from the larger mask.

    Returns:
        np.ndarray[N, H, W]: A numpy array of trimmed binary masks with reduced overlap.
    """

    # Calculate areas for all masks
    areas = np.count_nonzero(masks, axis=(1, 2))
            
    trimmed_masks = masks.copy()

    num_masks = len(trimmed_masks)
    
    for i in range(num_masks):
        for j in range(i + 1, num_masks):

            if areas[i] == 0 or areas[j] == 0:
                continue  # Skip empty masks

            intersection = np.bitwise_and(trimmed_masks[i], trimmed_masks[j])
            intersection_area = np.count_nonzero(intersection)

            max_area = max(areas[i], areas[j])
            if max_area == 0:
                continue

            overlap_ratio = intersection_area / max_area

            if overlap_ratio <= trim_threshold:
                # Subtract intersection from the larger mask
                if areas[i] > areas[j]:
                    trimmed_masks[i][intersection != 0] = 0
                    areas[i] = np.count_nonzero(trimmed_masks[i])
                else:
                    trimmed_masks[j][intersection != 0] = 0
                    areas[j] = np.count_nonzero(trimmed_masks[j])

    return trimmed_masks

def convert_polygons_to_masks(polygons:np.ndarray , image_size:Tuple[int]) -> np.ndarray:
    """
    Converts multiple polygon annotations to binary mask representations.

    This function takes a collection of polygons and generates a binary mask for each one, 
    where pixels inside the polygon are set to 1 and all others are set to 0. Each mask 
    matches the given image size.

    Args:
        polygons (np.ndarray): An array of shape (M, N, 2), where M is the number of polygons, 
            and each polygon is defined by N (x, y) points.
        image_size (Tuple[int, int]): Size of the image as (height, width).

    Returns:
        np.ndarray: A binary mask array of shape (M, height, width), where each slice [i] 
            is the mask corresponding to the i-th polygon.
    """
    masks = []
    for polygon in polygons:
        mask = np.zeros(image_size, dtype=np.uint8)
        cv2.fillPoly(mask, [np.array(polygon, dtype=np.int32)], 255)
        masks.append(mask)

    return np.array(masks)
