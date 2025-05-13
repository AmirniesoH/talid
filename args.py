import argparse
import numpy as np

def make_parser():

    parser = argparse.ArgumentParser("Layout Detection Configuration")

    parser.add_argument("--input", type=str, help="path to image")

    # Layout detection parameters
    parser.add_argument("--layout_confidence_threshold", type=float, default=0.3, help="confidence threshold for layout detection")
    
    # Postprocessing parameters for layout detection
    parser.add_argument("--layout_nms_threshold", type=float, default=0.5, help="NMS threshold")
    parser.add_argument("--layout_iou_threshold", type=float, default=0.4, help="IOU threshold to aggregate bboxes")
    parser.add_argument("--layout_varience_threshold", type=float, default=0.01, help="varience threshold to determine optimal margin")
    parser.add_argument("--layout_overlap_threshold", type=float, default=0.85, help="overlap threshold to drop high overlap bboxes")
    
    # Line detection parameters
    parser.add_argument("--line_confidence_threshold", type=float, default=0.1, help="confidence threshold for line detection")
    parser.add_argument("--line_nms_threshold", type=float, default=0.5, help="NMS threshold")
    parser.add_argument("--line_overlap_threshold", type=float, default=0.2, help="overlap threshold to drop high overlap bboxes")
    parser.add_argument("--line_trim_threshold", type=float, default=0.7, help="overlap threshold to drop high overlap bboxes")
    
    #vsualization parameters
    parser.add_argument("--text_only", type=lambda x: x.lower() == "true", default=False, help="if True, display only text bounding boxes")

    parser.add_argument("--device", default="cpu", type=str, help="device to run our model, can either be cpu or gpu",)
    
    return parser.parse_args()