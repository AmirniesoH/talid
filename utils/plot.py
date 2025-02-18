from PIL import Image, ImageDraw, ImageFont
import torch
import os
import sys
import layoutparser as lp


def draw_bboxes(image: Image, bboxes : torch.Tensor, labels_indices : torch.Tensor, label_map: dict, color_map: dict, scores : torch.Tensor = None,  show_label: bool = True, only_text: bool= False):
        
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
            
            label = label_map.get(int(labels_indices[i]), "Unkonown")   
            
            if only_text and "Text" not in label:
                    continue

            bbox = bboxes[i].tolist()                
            color = color_map.get(label, "white")
            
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