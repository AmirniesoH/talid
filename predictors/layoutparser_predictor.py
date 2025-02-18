import layoutparser as lp
from PIL import Image
import torch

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

CONFIG_PATH_CATLOG={

    "PubLayNet" : "lp://PubLayNet/mask_rcnn_X_101_32x8d_FPN_3x/config",
    "PrimaLayout" : "lp://PrimaLayout/mask_rcnn_R_50_FPN_3x/config",
    "HJDataset" : "lp://HJDataset/faster_rcnn_R_50_FPN_3x/config"
}

class LayoutDetection():

    def __init__(self, 
                 device:str,
                 dataset_index : str, 
                 confidence_threshold: float):
        


        self.dataset_name= DATASETS[dataset_index]

        config_path= CONFIG_PATH_CATLOG[self.dataset_name]

        # Load the model
        self.model= lp.Detectron2LayoutModel(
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
            detections = torch.tensor([])
        else :
            detections = torch.tensor(df_layout_elements[['x_1', 'y_1', 'x_2', 'y_2', 'score', 'type']].values, dtype=torch.float32) 

        return detections    


