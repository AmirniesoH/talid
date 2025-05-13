import torch
import numpy as np
import cv2
import torch
import random

def draw_bboxes(image: np.ndarray, bboxes: torch.Tensor, labels_indices: torch.Tensor, label_map: dict, color_map: dict, scores: torch.Tensor = None, show_label: bool = True, text_only: bool = False) -> np.ndarray:
    """
    Draw bounding boxes with labels on the image using OpenCV.

    Args:
        image (np.ndarray): The input image (BGR format).
        bboxes (torch.Tensor): A tensor of shape (N, 4) with bounding boxes (x_min, y_min, x_max, y_max).
        labels_indices (torch.Tensor): A tensor of shape (N) containing label indices.
        label_map (dict): A dictionary mapping label indices to label names.
        color_map (dict): A dictionary mapping label names to colors (BGR format).
        scores (torch.Tensor, optional): A tensor of shape (N) containing confidence scores. Defaults to None.
        show_label (bool, optional): Whether to display labels. Defaults to True.
        only_text (bool, optional): If True, only show labels and scores as textual output without drawing. Defaults to False.

    Returns:
        np.ndarray: The image with bounding boxes and labels drawn.
    """
    copied_image = image.copy()

    for i in range(len(bboxes)):
        label = label_map.get(int(labels_indices[i]), "Unknown")

        if text_only and "Text" not in label:
            continue

        bbox = bboxes[i].tolist()
        x_min, y_min, x_max, y_max = map(int, bbox)

        color = color_map.get(label, (255, 255, 255))  # Default to white (BGR)
        
        # Draw bounding box
        cv2.rectangle(copied_image, (x_min, y_min), (x_max, y_max), color, thickness=2)

        if show_label:
            if scores!=None:
                score = scores[i]
                label_text = f"{label}: {score:.2f}"
            else:
                label_text = label

            # Get text size
            font = cv2.FONT_HERSHEY_SIMPLEX
            font_scale = 0.5
            font_thickness = 1
            text_size, _ = cv2.getTextSize(label_text, font, font_scale, font_thickness)
            text_w, text_h = text_size

            # Draw filled rectangle for text background
            cv2.rectangle(copied_image, (x_min, y_min - text_h - 5), (x_min + text_w, y_min), (0, 0, 0), thickness=-1)

            # Draw label text
            cv2.putText(copied_image, label_text, (x_min, y_min - 5), font, font_scale, (255, 255, 255), font_thickness, lineType=cv2.LINE_AA)
            
    return copied_image

def draw_masks(image: np.ndarray, masks: torch.Tensor, labels_indices: torch.Tensor = None, label_map: dict = None, color_map: dict = None, text_only: bool = False) -> np.ndarray:
    """
    Draw segmentation masks on the image.

    Args:
        image (np.ndarray): The input image in PIL format.
        masks (torch.Tensor): A tensor of shape (N, H, W) containing binary masks (0 or 1).
        labels_indices (torch.Tensor): A tensor of shape (N) containing label indices.
        label_map (dict): A dictionary mapping label indices to label names.
        color_map (dict): A dictionary mapping label names to colors (BGR format).
        only_text (bool, optional): If True, only masks corresponding to labels containing "Text" will be drawn. Defaults to False.

    Returns:
        np.ndarray: The image with segmentation masks applied.
    """
    copied_image = image.copy()
    masks = masks.numpy()
    
    mask_overlay = image.copy()
    
    for i, mask in enumerate(masks):
        
        if label_map!=None and labels_indices!=None:
        
            label = label_map.get(int(labels_indices[i]), "Unknown")

            if text_only and "Text" not in label:
                continue

        mask = mask.astype(np.uint8) * 255  # Convert mask to binary (0 or 255)
        
        if color_map==None:
            color = tuple(random.choices(range(256), k=3))
        else:
            color = color_map.get(label, (255, 255, 255))  # Default to white (BGR)
        
        # Apply mask with transparency
        mask_overlay[mask > 0] = color
    
    # Blend original image with mask overlay
    copied_image = cv2.addWeighted(copied_image, 0.6, mask_overlay, 0.4, 0)
    
    return copied_image