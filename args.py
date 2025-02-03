import argparse


def make_parser():

    parser = argparse.ArgumentParser("Layout Detection Configuration")

    parser.add_argument("--input", type=str, help="path to image")
    # parser.add_argument("--output_dir", type=str, help="to save the inference result of the image")
    
    # parser.add_argument("--model_index", type=int, help="The index of the model")

    parser.add_argument("--dataset_index", type=int, help="The index of the dataset on which the model was trained.")

    parser.add_argument("--confidence_threshold", type=float, default=0.3, help="confidence threshold")
    
    parser.add_argument("--nms_threshold", type=float, default=0.5, help="nms threshold")

    parser.add_argument("--iou_threshold", type=float, default=0.5, help="iou threshold to aggregate bboxes")
    parser.add_argument("--delta_varience_threshold", type=float, default=0.01, help="delta varience threshold to determine optimal margin")
    parser.add_argument("--intersection_threshold", type=float, default=0.95, help="intersection threshold to drop high overlap bboxes")
    
    parser.add_argument("--only_text", type=lambda x: x.lower() == "true", default=False, help="if True, display only text bounding boxes")

    parser.add_argument("--device", default="cpu", type=str, help="device to run our model, can either be cpu or gpu",)
    
    return parser.parse_args()