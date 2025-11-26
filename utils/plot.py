import torch
import numpy as np
import cv2
import torch
import random

def draw_bboxes(image: np.ndarray,
                bboxes: torch.Tensor,
                **kwargs) -> np.ndarray:
    """
    Draw bounding boxes (and optional labels) on an image for visualization.

    This function overlays rectangular bounding boxes on a copy of the input image.
    It optionally annotates each box with a class name and confidence score. 
    The resulting image can be used for inspection, debugging, or presentation of
    detection results.

    Args:
        image (np.ndarray): The input image in BGR format (as used by OpenCV).
        bboxes (torch.Tensor): Tensor of shape (N, 4) containing bounding boxes in 
            (x1, y1, x2, y2) format, where coordinates are pixel values.

    Keyword Args:
        scores (torch.Tensor, optional): Tensor of shape (N,) containing confidence
            scores for each bounding box. If provided along with `class_name`, the 
            label "<class_name>: <score>" is drawn above each box.
        class_name (str, optional): Name of the object class to display in the label.
            Typically used for single-class detectors.
        color (Tuple[int, int, int], optional): Color of the bounding box in BGR format.
            Defaults to (0, 0, 255) (red).
        thickness (int, optional): Line thickness for the bounding box edges.
            Defaults to 2.

    Returns:
        np.ndarray: A copy of the input image with bounding boxes and optional labels 
        drawn on it.
    """
    # Initialize optional parameters
    scores = kwargs.get("scores", None)
    class_name = kwargs.get("class_name", None)
    color = kwargs.get("color", (0, 0, 255))
    thickness = kwargs.get("thickness", 2)

    copied_image = image.copy()

    for i in range(len(bboxes)):
        

        bbox = bboxes[i].tolist()
        x_min, y_min, x_max, y_max = map(int, bbox)

        if color=="randomly":
            bbox_color = tuple(random.randrange(256) for _ in range(3))
        else:
            bbox_color = color

        # Draw bounding box
        cv2.rectangle(copied_image,
                      (x_min, y_min),
                      (x_max, y_max),
                      bbox_color,
                      thickness=thickness)

        if class_name!= None and scores!=None:
            
            label = f"{class_name}: {scores[i].item():.2f}"
            font = cv2.FONT_HERSHEY_SIMPLEX
            font_scale = 0.5
            font_thickness = 1
            text_size, _ = cv2.getTextSize(label, font, font_scale, font_thickness)
            text_w, text_h = text_size

            # Draw filled rectangle for text background
            cv2.rectangle(copied_image,
                          (x_min, y_min - text_h - 5),
                          (x_min + text_w, y_min),
                          (0, 0, 0),
                          thickness=-1)

            # Draw label text
            cv2.putText(copied_image,
                        label,
                        (x_min, y_min - 5),
                        font, font_scale,
                        (255, 255, 255),
                        font_thickness,
                        lineType=cv2.LINE_AA)
            
    return copied_image

def draw_masks(image: np.ndarray,
               masks: torch.Tensor,
               **kwargs) -> np.ndarray:
    """
    Overlay segmentation masks on an image for visualization.

    This function blends binary masks onto the input image using a specified color
    and transparency level (alpha). It creates a semi-transparent overlay for each 
    mask, highlighting detected regions such as text or lines. The result is a 
    visually interpretable image showing the detected areas.

    Args:
        image (np.ndarray): The input image in BGR format (as used by OpenCV).
        masks (torch.Tensor): Tensor of shape (N, H, W), where each mask represents 
            a binary segmentation map for a detected instance. Non-zero pixels are 
            treated as part of the mask.

    Keyword Args:
        color (Tuple[int, int, int] or str, optional): 
            - A BGR tuple (e.g., (0, 0, 255)) to color all masks.
            - Use `"randomly"` to assign a different random BGR color to each mask.
            Defaults to (0, 0, 255) (red).
        alpha (float, optional): Transparency factor for blending the mask overlay with 
            the original image. Must be in the range [0.0, 1.0]. Defaults to 0.4.

    Returns:
        np.ndarray: A copy of the input image with all masks blended as transparent overlays.
    """
  
    # Initialize optional parameters
    color = kwargs.get("color", (0,0,255))
    alpha = kwargs.get("alpha", 0.4)


    copied_image = image.copy()
    masks = masks.numpy()
    
    mask_overlay = image.copy()
    
    for mask in masks:
        
        mask = mask.astype(np.uint8) * 255  # Convert mask to binary (0 or 255)
        
        if color=="randomly":
            mask_color = tuple(random.randrange(256) for _ in range(3))
        else:
            mask_color = color

        # Apply mask with transparency                
        mask_overlay[mask > 0] = mask_color
    
    # Blend original image with mask overlay
    copied_image = cv2.addWeighted(copied_image, 1-alpha, mask_overlay, alpha, 0)
    
    return copied_image
