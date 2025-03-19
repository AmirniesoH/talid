
from args import make_parser
from predictors.rtmdet_predictor import LayoutDetection, LABEL_MAP_CATALOG, COLOR_MAP_CATLOG
import torch
from utils.postprocessing import PostProcessor, remove_invalid_bboxes, convert_masks_to_polygons
from utils.line_detection import LineDetector
from utils.plot import draw_bboxes, draw_masks
from utils.logger_setup import logger
import os
import mmcv

def main(args):

    message = ""

    label_map = LABEL_MAP_CATALOG
    color_map = COLOR_MAP_CATLOG

    ROOT = os.path.dirname(os.path.realpath(__file__))
    
    checkpoint_path = os.path.join(ROOT, 'checkpoints/rtmdet_ins_primalayout.pth')
    config_path = os.path.join(ROOT, 'checkpoints/rtmdet_ins_l_1xb4-20e_primalayout.py')

    # Read the image
    image = mmcv.imread(args.input)

    # Initialize the detector
    layout_detector = LayoutDetection(
                                    config_path,
                                    checkpoint_path,
                                    args.confidence_threshold, 
                                    args.device)
    # Predict
    predictions = layout_detector.perdict(image)

    
    line_detector = LineDetector()

    if predictions['bboxes'].numel()==0:
        
        bboxes = torch.tensor([])
        label_indices = torch.tensor([])

        filtered_bboxes_by_nms = bboxes
        filtered_scores_by_nms = torch.tensor([])
        filtered_label_indices_by_nms = label_indices
        filtered_polygons_by_nms = []

        postprocessed_bboxes = bboxes
        postprocessed_label_indices = label_indices

        # handling the error
        detected_image_with_line_detections = line_detector.run(image,
                                                        filtered_polygons_by_nms,
                                                        filtered_label_indices_by_nms,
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
        # Intializing predictions
        bboxes = predictions['bboxes']
        scores = predictions['scores']
        label_indices = predictions['label_indices']
        masks = predictions['masks']

        # Postprocessing


        # Step 1: Removing invalid Predictions
        image_size = image.shape[:2]
        valid_indices = remove_invalid_bboxes(bboxes, image_size)
        valid_bboxes = bboxes[valid_indices]
        valid_scores = scores[valid_indices]
        valid_label_indices = label_indices[valid_indices]
        valid_masks = masks[valid_indices]
        
    
        postprocessor = PostProcessor()


        # Performing non-max-supression on bboxes
        filtered_indices = postprocessor.perform_nms(valid_bboxes, valid_scores , valid_label_indices, args.nms_threshold)
        filtered_bboxes_by_nms = valid_bboxes[filtered_indices]
        filtered_scores_by_nms = valid_scores[filtered_indices]
        filtered_label_indices_by_nms = valid_label_indices[filtered_indices]
        filtered_masks_by_nms = valid_masks[filtered_indices]  
        filtered_polygons_by_nms = convert_masks_to_polygons(filtered_masks_by_nms)
        
      

        postprocessed_bboxes, postprocessed_label_indices = postprocessor.run(image, 
                                                                              valid_bboxes, 
                                                                              valid_scores, 
                                                                              valid_label_indices, 
                                                                              args.iou_threshold,
                                                                              args.overlap_threshold, 
                                                                              args.varience_threshold)
        # Line Detection
        detected_image_with_line_detections = line_detector.run(image,
                                                        filtered_polygons_by_nms,
                                                        filtered_label_indices_by_nms,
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

    # Drawing all bboxes
    detected_image_with_all_bboxes = draw_bboxes(image, valid_bboxes,valid_label_indices, show_label=False, label_map= label_map, color_map= color_map, only_text= args.only_text)
    # Drawing filtered bboxes by nms with their masks
    detected_image_with_filtered_bboxes_by_nms = draw_bboxes(image, filtered_bboxes_by_nms,filtered_label_indices_by_nms, scores=filtered_scores_by_nms, label_map= label_map, color_map= color_map, only_text= args.only_text)
    detected_image_with_filtered_masks_by_nms = draw_masks(detected_image_with_filtered_bboxes_by_nms, filtered_masks_by_nms, filtered_label_indices_by_nms, label_map, color_map, args.only_text)
    # Drawing posprocessed bboxes
    detected_image_with_postprocessed_bboxes = draw_bboxes(image, postprocessed_bboxes, postprocessed_label_indices, label_map= label_map, color_map= color_map, only_text= args.only_text)

    # Saving results
    format='.png'

    mmcv.imwrite(detected_image_with_all_bboxes, f"output_with_all_bboxes{format}")
    mmcv. imwrite(detected_image_with_filtered_masks_by_nms, f"output_with_filtered_bboxes_by_nms{format}")
    mmcv.imwrite(detected_image_with_postprocessed_bboxes, f"output_with_postprocessed_bboxes{format}")
    mmcv.imwrite(detected_image_with_line_detections, f"output_with_line_detections{format}")

    with open("stdout.txt", 'w') as file:
        file.write(message)


if __name__=="__main__":
    args = make_parser()
    main(args)

    