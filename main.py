
from args import make_parser
from predictors.layoutparser_predictor import  LayoutDetection, LABEL_MAP_CATALOG, COLOR_MAP_CATLOG, DATASETS
from PIL import Image
import torch
from utils.postprocessing import PostProcessor
from utils.line_detection import LineDetector
from utils.plot import draw_bboxes
from utils.logger_setup import logger

def main(args):

    message = ""
    dataset_name = DATASETS[args.dataset_index]
    label_map = LABEL_MAP_CATALOG[dataset_name]
    color_map = COLOR_MAP_CATLOG[dataset_name]

    layout_detector = LayoutDetection(
                                    args.device,
                                    args.dataset_index, 
                                    args.confidence_threshold)
    
    detections = layout_detector.inference_detector(args.input, args.only_text)
        
    image = Image.open(args.input)        
    line_detector = LineDetector()

    if detections.numel()==0:
        
        bboxes = torch.tensor([])
        label_indices = torch.tensor([])

        filtered_bboxes_by_nms = bboxes
        filtered_scores_by_nms = torch.tensor([])
        filtered_label_indices_by_nms = label_indices

        postprocessed_bboxes = bboxes
        postprocessed_label_indices = label_indices

        # handling the error
        detected_image_with_line_detections = line_detector.run(image,
                                                       bboxes,
                                                       label_indices,
                                                       label_map,
                                                       args.rho_resolution,
                                                       args.theta_resolution,
                                                       args.accumulator_threshold,
                                                       args.min_line_length,
                                                       args.max_line_gap,
                                                       args.angle_threshold)
        message = "Warning: There are no detections."
        logger.warning("There are no detections.")

    else:
        bboxes = detections[:, :4].detach()
        scores = detections[:, 4].detach()
        label_indices = detections[:, 5].detach()

        # Postprocessing
        postprocessor = PostProcessor()

        # performing non-max-supression on bboxes
        filtered_idx = postprocessor.perform_nms(bboxes, scores , label_indices, args.nms_threshold)
        filtered_bboxes_by_nms = bboxes[filtered_idx]
        filtered_scores_by_nms = scores[filtered_idx]
        filtered_label_indices_by_nms = label_indices[filtered_idx]

        postprocessed_bboxes, postprocessed_label_indices = postprocessor.run(image, 
                                                                                bboxes, 
                                                                                scores, 
                                                                                label_indices, 
                                                                                args.iou_threshold,
                                                                                args.overlap_threshold, 
                                                                                args.varience_threshold)

        # Line Detection
        detected_image_with_line_detections = line_detector.run(image,
                                                       postprocessed_bboxes,
                                                       postprocessed_label_indices,
                                                       label_map,
                                                       args.rho_resolution,
                                                       args.theta_resolution,
                                                       args.accumulator_threshold,
                                                       args.min_line_length,
                                                       args.max_line_gap,
                                                       args.angle_threshold)
        
        if postprocessed_bboxes.numel()==0:
            message = """Warning : Postprocessing is not possible. Please change the related parameters to enable postprocessing.
Notice: If postprocessing is not possible, no lines will be detected."""
        else:
            message = "Done successfully"
    
    # visualization
    detected_image_with_all_bboxes = draw_bboxes(image, bboxes,label_indices, show_label=False, label_map= label_map, color_map= color_map, only_text= args.only_text)
    detected_image_with_filtered_bboxes_by_nms = draw_bboxes(image, filtered_bboxes_by_nms,filtered_label_indices_by_nms, scores=filtered_scores_by_nms, label_map= label_map, color_map= color_map, only_text= args.only_text)
    detected_image_with_postprocessed_bboxes = draw_bboxes(image, postprocessed_bboxes, postprocessed_label_indices, label_map= label_map, color_map= color_map, only_text= args.only_text)

    # Saving results
    format='.png'

    detected_image_with_all_bboxes.save(f"output_with_all_bboxes{format}")
    detected_image_with_filtered_bboxes_by_nms.save(f"output_with_filtered_bboxes_by_nms{format}")
    detected_image_with_postprocessed_bboxes.save(f"output_with_postprocessed_bboxes{format}")
    detected_image_with_line_detections.save(f"output_with_line_detections{format}")

    with open("stdout.txt", 'w') as file:
        file.write(message)


if __name__=="__main__":
    args = make_parser()
    main(args)

    