import argparse
import numpy as np

def make_parser():

    parser = argparse.ArgumentParser("TDLD Configuration")

    parser.add_argument("--input", type=str, help="path to image")

    # Layout detection parameters
    parser.add_argument("--text_confidence_threshold", type=float, default=0.3, help="confidence threshold for layout detection")
    
    # Postprocessing parameters for layout detection
    parser.add_argument("--text_nms_threshold", type=float, default=0.5, help="NMS threshold")
    parser.add_argument("--text_iou_threshold", type=float, default=0.4, help="IOU threshold to merge bboxes")
    parser.add_argument("--text_variance_threshold", type=float, default=0.01, help="variance threshold to determine roi")
    parser.add_argument("--text_overlap_threshold", type=float, default=0.85, help="overlap threshold to drop high overlap bboxes")
    
    # Line detection parameters
    parser.add_argument("--line_confidence_threshold", type=float, default=0.1, help="confidence threshold for line detection")
    
    # Postprocessing parameters for layout detection
    parser.add_argument("--line_nms_threshold", type=float, default=0.5, help="NMS threshold")
    parser.add_argument("--line_overlap_threshold", type=float, default=0.8, help="overlap threshold to drop high overlap bboxes")

    parser.add_argument("--device", default="cpu", type=str, help="device to run our model, can either be cpu or gpu",)
    
    return parser.parse_args()