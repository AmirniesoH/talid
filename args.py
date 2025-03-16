import argparse
import numpy as np

def make_parser():

    parser = argparse.ArgumentParser("Layout Detection Configuration")

    parser.add_argument("--input", type=str, help="path to image")
    # parser.add_argument("--dataset_index", type=int, help="The index of the dataset on which the model was trained.")
    parser.add_argument("--confidence_threshold", type=float, default=0.3, help="confidence threshold")
    
    # Postprocessing parameters
    parser.add_argument("--nms_threshold", type=float, default=0.5, help="NMS threshold")
    parser.add_argument("--iou_threshold", type=float, default=0.5, help="IOU threshold to aggregate bboxes")
    parser.add_argument("--varience_threshold", type=float, default=0.01, help="varience threshold to determine optimal margin")
    parser.add_argument("--overlap_threshold", type=float, default=0.95, help="overlap threshold to drop high overlap bboxes")
    
    # Line detection parameters
    parser.add_argument("--rho_resolution", type= float, default=1.0, help="distance resolution of the accumulator in pixels.")
    parser.add_argument("--theta_resolution", type= float, default=1.0, help="angle resolution of the accumulator in radians.")
    parser.add_argument("--accumulator_threshold", type= int, default=40, help="accumulator threshold parameter.")
    parser.add_argument("--min_line_length", type= int, default=55, help="minimum line length.")
    parser.add_argument("--max_line_gap", type= int, default=50, help="maximum allowed gap between points on the same line to link them.")
    parser.add_argument("--angle_threshold", type= float, default=2.0, help="angle threshold for line filtering. Lines whose angles are outside the range [-angle_threshold, +angle_threshold] will be removed.")
    
    parser.add_argument("--only_text", type=lambda x: x.lower() == "true", default=False, help="if True, display only text bounding boxes")

    parser.add_argument("--device", default="cpu", type=str, help="device to run our model, can either be cpu or gpu",)
    
    return parser.parse_args()