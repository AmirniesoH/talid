import layoutparser as lp
from PIL import Image, ImageDraw, ImageFont
import torch
from pathlib import Path
import os
import sys
from utils.postprocessing import (perform_nms, 
                                  cluster_detections_by_nms, 
                                #   cluster_detections_by_iou,
                                #   identity_common_labels,
                                  aggregate_bboxes, 
                                  identity_high_overlap_bboxes,
                                #   determine_optimal_margin,
                                #   update_bboxes_based_on_margin
                                trim_bboxes)

# https://github.com/Layout-Parser/layout-parser

'''
This code is modified and adapted from the LayoutParser repository for layout detection tasks. 
It processes an input image to produce three outputs:
1. The image with all bounding boxes detected by the layout detection model.
2. The image with bounding boxes filtered using Non-Maximum Suppression (NMS).
3. The image with bounding boxes after additional post-processing steps.

For details, kindly visit the LayoutParser repository.

Kindly read README.md for further explanations and usage instructions.
'''
{1:"Page Frame", 2:"Row", 3:"Title Region", 4:"Text Region", 5:"Title", 6:"Subtitle", 7:"Other"}
LABEL_MAP_CATALOG = {

    "PubLayNet": {
        0: "Text", 
        1: "Title", 
        2: "List", 
        3: "Table", 
        4: "Figure"
    },
    "PrimaLayout": {
        1: "TextRegion",
        2: "ImageRegion",
        3: "TableRegion",
        4: "MathsRegion",
        5: "SeparatorRegion",
        6: "OtherRegion",
        0: "OtherRegion"
        },
    "HJDataset": {
        1: "Page Frame",
        2: "Row",
        3: "Title Region",
        4: "Text Region",
        5: "Title",
        6: "Subtitle",
        7: "Other"
        }
}

COLOR_MAP_CATLOG= {

    "PubLayNet": {
        "Text" : "darkblue",
        "Title" : "darkcyan",
        "List" : "darkgreen", 
        "Table" : "darkmagenta",
        "Figure" : "darkred"
    },

    "PrimaLayout": {
        "TextRegion" : "darkblue",
        "ImageRegion" : "darkred",
        "TableRegion" : "darkmagenta",
        "MathsRegion" : "darkgoldenrod",
        "SeparatorRegion" : "orange",
        "OtherRegion" : "black",
    },
    "HJDataset": {
        "Page Frame" : "orange",
        "Row" : "darkred",
        "Title Region" : "darkmagenta",
        "Text Region" : "darkblue",
        "Title" : "darkcyan",
        "Subtitle" : "darkgoldenrod",
        "Other" : "black"
        }
}

DATASETS = ["PrimaLayout", "PubLayNet", "HJDataset"]

# MODELS = ["faster_rcnn_R_50_FPN_3x", "mask_rcnn_R_50_FPN_3x", "mask_rcnn_X_101_32x8d_FPN_3x"]

CONFIG_PATH_CATLOG={

    "PubLayNet" : "lp://PubLayNet/mask_rcnn_X_101_32x8d_FPN_3x/config",
    "PrimaLayout" : "lp://PrimaLayout/mask_rcnn_R_50_FPN_3x/config",
    "HJDataset" : "lp://HJDataset/faster_rcnn_R_50_FPN_3x/config"
}

class LayoutDetection():

    def __init__(self, 
                 device:str,
                 dataset_name : str, 
                #  config_path : str, 
                 confidence_threshold: float, 
                 nms_threshold: float, 
                 iou_threshold: float, 
                 delta_varience_threshold:float,
                 intersection_threshold:float):
        
        self.nms_threshold = nms_threshold
        
        # iou_threshold to aggregate bboxes
        self.iou_threshold = iou_threshold
        
        # delta varience threshold to determine optimal margin
        self.delta_varience_threshold = delta_varience_threshold
        
        # intersection threshold to indentity high overlap bboxes
        self.intersection_threshold=intersection_threshold

        self.dataset_name = dataset_name

        config_path = CONFIG_PATH_CATLOG[dataset_name]

        self.model = lp.Detectron2LayoutModel(
                                            config_path=config_path,
                                            extra_config=[
                                                        "MODEL.ROI_HEADS.SCORE_THRESH_TEST", confidence_threshold,
                                                        "MODEL.ROI_HEADS.NMS_THRESH_TEST", 1.0,
                                                        "TEST.DETECTIONS_PER_IMAGE", -1
                                                        ],
                                            device=device
                                            )
    def inference_detector(self, image_path, only_text):
        
        image = Image.open(image_path)
        layout_elements = self.model.detect(image) # Predict layout detections
        df_layout_elements = layout_elements.to_dataframe(enforce_same_type=True) # Convert to datframe 

        if df_layout_elements.empty:

            bboxes = torch.tensor([])
            label_indices = torch.tensor([])

            filtered_bboxes_by_nms = bboxes
            filtered_scores_by_nms = torch.tensor([])
            filtered_label_indices_by_nms = label_indices

            postprocessed_bboxes = bboxes
            postprocessed_label_indices = label_indices

            message = "Warning: There are no detections"

        else :

            bboxes = torch.tensor(df_layout_elements[['x_1','y_1','x_2','y_2']].values, dtype=torch.float32)
            scores = torch.tensor(df_layout_elements['score'].values, dtype=torch.float32)
            bboxes = torch.tensor(df_layout_elements[['x_1','y_1','x_2','y_2']].values, dtype=torch.float32)
            label_indices = torch.tensor(df_layout_elements['type'].values, dtype=torch.float32)

            # performing non-max-supression on bboxes
            filtered_idx = perform_nms(bboxes, scores , label_indices, self.nms_threshold)
            filtered_bboxes_by_nms = bboxes[filtered_idx]
            filtered_scores_by_nms = scores[filtered_idx]
            filtered_label_indices_by_nms = label_indices[filtered_idx]
            

            # postprocessing
            # margin_coordinates = determine_optimal_margin(image, self.delta_varience_threshold)


            postprocessed_bboxes = []  
            postprocessed_label_indices = []

            for (label, detections) in df_layout_elements.groupby('type'):
            
                bboxes_per_label = torch.tensor(detections[['x_1','y_1','x_2','y_2']].values, dtype=torch.float32)
                scores_per_label = torch.tensor(detections['score'].values, dtype=torch.float32)
        
                clusters = cluster_detections_by_nms(bboxes_per_label, scores_per_label, self.iou_threshold)            
                
                postprocessed_label_indices_per_label = torch.tensor(detections['type'].values, dtype=torch.float32)
                postprocessed_bboxes_per_label = []

                
                # handling error
                if len(clusters) == 0:
                    continue

                # agregating bboxes in each cluster
                for cluster in clusters:
                    aggregated_bbox = aggregate_bboxes(cluster)
                    postprocessed_bboxes_per_label.append(aggregated_bbox)

                postprocessed_bboxes_per_label = torch.stack(postprocessed_bboxes_per_label)
                        
            # dropping high overlap bboxes per label
                filtered_idx = identity_high_overlap_bboxes(postprocessed_bboxes_per_label, self.intersection_threshold)
                postprocessed_bboxes_per_label= postprocessed_bboxes_per_label[filtered_idx]
                postprocessed_label_indices_per_label=postprocessed_label_indices_per_label[filtered_idx]

                # updating bboxes based on the margin
                # postprocessed_bboxes_per_label = update_bboxes_based_on_margin(postprocessed_bboxes_per_label, margin_coordinates)
                postprocessed_bboxes_per_label = trim_bboxes(image, postprocessed_bboxes_per_label, epsilon=self.delta_varience_threshold)

                for postprocessed_bbox, postprocessed_label_index in zip(postprocessed_bboxes_per_label, postprocessed_label_indices_per_label):
                    postprocessed_bboxes.append(postprocessed_bbox)
                    postprocessed_label_indices.append(postprocessed_label_index)

            if len(postprocessed_bboxes) != 0 and len(postprocessed_label_indices) !=0:
                postprocessed_bboxes = torch.stack(postprocessed_bboxes)
                postprocessed_label_indices= torch.stack(postprocessed_label_indices)
                message="Done successfully"
            else:
                postprocessed_bboxes = torch.tensor([])
                postprocessed_label_indices= torch.tensor([])
                message = "Warning: Postprocessing is not possible."

            
            # validating postprocessed bboxes
            # clusters = cluster_detections_by_iou(torch.stack(postprocessed_bboxes), torch.stack(postprocessed_label_indices), iou_threshold=0.5)
            
            # postprocessed_bboxes = []
            # postprocessed_label_indices = []

            # for cluster in clusters:
            #     filtered_idx = identity_common_labels(cluster[:, 4])

            #     for detection in cluster[filtered_idx,:]:
            #         postprocessed_bboxes.append(detection[:4])
            #         postprocessed_label_indices.append(detection[4])


        # visualization
        detected_image_with_all_bboxes = self.draw_bboxes(image, bboxes,label_indices, show_label=False, only_text=only_text)
        detected_image_with_filtered_bboxes_by_nms = self.draw_bboxes(image, filtered_bboxes_by_nms,filtered_label_indices_by_nms, filtered_scores_by_nms, only_text=only_text)
        detected_image_with_postprocessed_bboxes = self.draw_bboxes(image, postprocessed_bboxes, postprocessed_label_indices, only_text=only_text)


        #saving results
        format='.png'
        # output_path=os.path.join(output_dir, Path(image_path).stem)

        detected_image_with_all_bboxes.save(f"output_with_all_bboxes{format}")
        detected_image_with_filtered_bboxes_by_nms.save(f"output_with_filtered_bboxes_by_nms{format}")
        detected_image_with_postprocessed_bboxes.save(f"output_with_postprocessed_bboxes{format}")

        return message
    
    def draw_bboxes(self, image: Image, bboxes : torch.Tensor, labels_indices : torch.Tensor, scores : torch.Tensor = None, show_label: bool = True, only_text: bool= False):
        """
        Draw bounding boxes with labels on the image and return the image with the drawn bounding boxes.

        This function takes in bounding boxes, associated scores, and label indices. It draws each bounding 
        box on the image with the corresponding label and score. The bounding boxes are drawn as rectangles, 
        and the label with its score is displayed on top of each rectangle.

        Args:
            image (PIL.Image): The input image on which to draw the bounding boxes.
            bboxes (torch.Tensor): A tensor of shape (N, 4), where N is the number of bounding boxes.
                                Each bounding box is in the format (x_min, y_min, x_max, y_max).
            labels_indices (torch.Tensor): A tensor of shape (N), containing the label indices for each bounding box.
            scores (torch.Tensor, optional): A tensor of shape (N), containing the score/confidence values 
                                            for each bounding box. Defaults to None.
            show_label (bool, optional): Whether to display labels alongside bounding boxes. Defaults to True.
            only_text (bool, optional): If True, display labels and scores as textual output only without drawing 
                                        on the image. Defaults to False.

        Returns:
            PIL.Image: The image with the bounding boxes and labels drawn on it.
        """

        copied_image = image.copy()  
        
        _lib_path = os.path.dirname(sys.modules[lp.__package__].__file__)
        _font_path = os.path.join(_lib_path, "misc", "NotoSerifCJKjp-Regular.otf")

        draw = ImageDraw.Draw(copied_image, mode='RGBA')

        thickness = 2
        font_size = 15

        font = ImageFont.truetype(_font_path, font_size)

        
        for i in range(bboxes.size(0)):
            
            label = LABEL_MAP_CATALOG[self.dataset_name].get(int(labels_indices[i]), "Unkonown")   
            
            if only_text and "Text" not in label:
                    continue

            bbox = bboxes[i].tolist()                
            color = COLOR_MAP_CATLOG[self.dataset_name].get(label, "white")
            
            draw.rectangle(bbox, outline=color, width=thickness)


            if show_label:
                if scores!=None:
                    score = scores[i]
                    label = f"{label}: {score:.3f}"
                text = f"{label}"   
                ascent, descent = font.getmetrics()
                text_height = font.getmask(text).getbbox()[3] + descent
                draw.text((bbox[0], bbox[1] - text_height), text, fill=color, font=font)
            
        return copied_image


