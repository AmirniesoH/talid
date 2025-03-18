from PIL import Image
import cv2
import numpy as np
import torch
from typing import List, Dict
from math import ceil
from .postprocessing import convert_polygon_to_bbox, is_valid_polygon

class LineDetector():

    def __init__(self):
        pass

    def run(self, img: Image, all_polygons: List, label_indices: torch.Tensor, label_map : Dict , rho_resolution : float, theta_resolution: float, accumulator_threshold: int, min_line_length: float, max_line_gap: float, angle_threshold : float) -> Image:
        
        gray_img = img.convert("L")
        width , height = gray_img.size

        # Convet PIL.Image to numnpy
        np_img = np.array(gray_img)

        detected_image_with_line_detections = np.zeros((height, width, 3), dtype=np.uint8)

        if len(all_polygons)==0:
            binarized_img = self.__apply_otsu_binarization(np_img)
            detected_image_with_line_detections = cv2.cvtColor(binarized_img, cv2.COLOR_GRAY2BGR)
        else:
            for i, polygons in enumerate(all_polygons):
                for polygon in polygons:
                    
                    if not is_valid_polygon(polygon):
                        continue

                    label = label_map.get(int(label_indices[i]), "Unkonown")            
                    
                    if "Text" not in label:
                        continue
                    
                    # Create a mask of the same size as the image
                    mask = np.zeros_like(np_img, dtype=np.uint8)

                    # Fill the polygon on the mask
                    cv2.fillPoly(mask, [polygon], 255)

                    # Extract the pixels inside the polygon
                    pixels_in_polygon = cv2.bitwise_and(np_img, np_img, mask=mask)
                    
                    # Get nonzero pixels (inside polygon)
                    nonzero_pixels = pixels_in_polygon[mask == 255]
                    
                    # Apply Otsu's threshold on the extracted pixel
                    if len(nonzero_pixels) > 0:
                            _, binarized_pixels = cv2.threshold(nonzero_pixels, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)

                            # Create an output image with the same shape as the original
                            binarized_image = np.zeros_like(np_img, dtype=np.uint8)
                            binarized_image[mask == 255] = binarized_pixels.flatten()


                            bbox = convert_polygon_to_bbox(polygon)
                            x_min, y_min, x_max, y_max = map(int, bbox)

                            cropped_image = binarized_image[y_min:y_max, x_min:x_max]

                            if cropped_image.size==0:
                                print('...')

                            # Apply probabilistic hough transform
                            temporary_img = self.__apply_probabilistic_hough_transform(cropped_image, rho_resolution, theta_resolution, accumulator_threshold, min_line_length, max_line_gap, angle_threshold)

                            detected_image_with_line_detections[y_min:y_max, x_min:x_max] = temporary_img 

                
        # Convert numpy to PIL.Image
        detected_image_with_line_detections = Image.fromarray(detected_image_with_line_detections)

        return detected_image_with_line_detections
    
    def __apply_otsu_binarization(self, img: np.ndarray) -> np.ndarray:
        
        _, binarized_image = cv2.threshold(src=img, thresh=0, maxval=255, type= cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        
        # Inverse binarized image 
        inverted_binarized_image = cv2.bitwise_not(binarized_image)

        return inverted_binarized_image

    def __apply_probabilistic_hough_transform(self, img: np.ndarray, rho_resolution : float, theta_resolution: float, accumulator_threshold: int, min_line_length: float, max_line_gap: float, angle_threshold: float) -> np.ndarray:

        def compute_angle(line: np.array) -> float:
            
            x_min, y_min, x_max, y_max = line

            theta = np.arctan2((y_max-y_min), (x_max-x_min))

            # Convert radian to degree
            theta = np.degrees(theta)

            return theta
        
        def identify_dominant_histogram_range(angles : List, step: float):
            
            angles = [abs(angle) for angle in angles]

            bins = ceil(90/step)

            # Compute the histogram
            hist, bin_edges = np.histogram(angles, bins=bins, range=(0, 90))

            # Find the bin with the maximum frequency
            index_of_bin_with_highest_frequency = np.argmax(hist)  # Index of the bin with the highest frequency
            range_of_bin_with_highest_frequency = (bin_edges[index_of_bin_with_highest_frequency], bin_edges[index_of_bin_with_highest_frequency + 1])  # Bin range

            return range_of_bin_with_highest_frequency
        
        color = (0,255,0)
        thickness = 1

        edges = cv2.Canny(img,50,150)

        lines = cv2.HoughLinesP(edges, rho_resolution, theta_resolution * np.pi/180, threshold=accumulator_threshold, minLineLength=min_line_length, maxLineGap=max_line_gap)

        # Convert Gray to BGR        
        bgr_img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
        
        # Check if lines is None or an empty array
        if lines is not None and len(lines) > 0:
            angles = []

            for line in lines:
                angle = compute_angle(line[0])
                angles.append(angle)
                
            dominant_historgram_range = identify_dominant_histogram_range(angles, angle_threshold)


            # Filter the line
            for i, angle in enumerate(angles):
                if dominant_historgram_range[0]<=abs(angle)<=dominant_historgram_range[1]:
                    x_min, y_min, x_max, y_max = lines[i][0]
                    cv2.line(bgr_img, (x_min, y_min), (x_max, y_max), color, thickness)

        return bgr_img


