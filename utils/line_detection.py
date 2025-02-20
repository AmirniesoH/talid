from PIL import Image
import cv2
import numpy as np
import torch

class LineDetector():

    def __init__(self):
        pass

    def run(self, img: Image, bboxes: torch.Tensor, label_indices: torch.Tensor, label_map : dict , rho_resolution : float, theta_resolution: float, accumulator_threshold: int, min_line_length: float, max_line_gap: float, angle_threshold : float) -> Image:
        
        gray_img = img.convert("L")
        width , height = gray_img.size

        # Convet PIL.Image to numnpy
        np_img = np.array(gray_img)

        detected_image_with_line_detections = np.zeros((height, width, 3), dtype=np.uint8)

        if bboxes.numel()==0:
            binarized_img = self.__apply_otsu_binarization(np_img)
            detected_image_with_line_detections = cv2.cvtColor(binarized_img, cv2.COLOR_GRAY2BGR)
        else:
            for i, bbox in enumerate(bboxes):

                label = label_map.get(int(label_indices[i]), "Unkonown")            
                
                if "Text" not in label:
                    continue

                x_min, y_min, x_max, y_max = map(int, bbox)
                
                cropped_img = np_img[y_min:y_max, x_min:x_max]

                # Apply otsu binarization
                binarized_img = self.__apply_otsu_binarization(cropped_img)

                # Apply probabilistic hough transform
                temporary_img = self.__apply_probabilistic_hough_transform(binarized_img, rho_resolution, theta_resolution, accumulator_threshold, min_line_length, max_line_gap, angle_threshold)

                detected_image_with_line_detections[y_min:y_max, x_min:x_max] = temporary_img 
            
        # Convert numpy to PIL.Image
        detected_image_with_line_detections = Image.fromarray(detected_image_with_line_detections)

        return detected_image_with_line_detections



    
    def __apply_otsu_binarization(self, img: np.array) -> np.array:
        
        _, binarized_image = cv2.threshold(src=img, thresh=0, maxval=255, type= cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        
        # Inverse binarized image 
        inverted_binarized_image = cv2.bitwise_not(binarized_image)

        return inverted_binarized_image

    def __apply_probabilistic_hough_transform(self, img: np.array, rho_resolution : float, theta_resolution: float, accumulator_threshold: int, min_line_length: float, max_line_gap: float, angle_threshold: float) -> np.array:
        
        def is_angle_valid(x_start: int, y_start: int, x_end: int, y_end: int, angle_threshold: float) -> bool:
            
            theta = np.arctan2((y_end-y_start), (x_end-x_start))

            # Convert radian to degree
            theta = np.degrees(theta)

            if -angle_threshold<=theta<=angle_threshold:
                return True
            
            return False

    
        color = (0,255,0)
        thickness = 2

        edges = cv2.Canny(img,50,150)

        lines = cv2.HoughLinesP(edges, rho_resolution, theta_resolution * np.pi/180, threshold=accumulator_threshold, minLineLength=min_line_length, maxLineGap=max_line_gap)

        # Convert Gray to BGR        
        bgr_img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
        
        # Check if lines is None or an empty array
        if lines is not None and len(lines) > 0:
            for line in lines:
                x1, y1, x2, y2 = line[0]
                if is_angle_valid(x1, y1, x2, y2, angle_threshold):
                    cv2.line(bgr_img, (x1, y1), (x2, y2), color, thickness)
        
        return bgr_img

