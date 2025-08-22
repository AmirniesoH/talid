
from args import make_parser
from detectors import layout_detection
from utils.plot import draw_bboxes, draw_masks
from utils.logger import setup_logger
import torch
import os
import mmcv

logger = setup_logger(__name__)

def main(args):
    
    message = ""
    logger.info("started LDLD algorithm.")

    # Initialize checkpoints and configs path
    ROOT = os.path.dirname(os.path.realpath(__file__))
    layout_checkpoint_path = os.path.join(ROOT, "checkpoints/TextDetection.pth")
    layout_config_path = os.path.join(ROOT, "configs/TextDetection.py")
    # line_checkpoint_path= os.path.join(ROOT, "checkpoints/LDLD_LineDetection_Model.pt")
    
    # Read the image
    image = mmcv.imread(args.input)
    
    logger.info("Initialized the Model for Layout Detection ... .")   

    # Initialize layout detector
    layout_detector = layout_detection.LayoutDetector(checkpoint_path=layout_checkpoint_path,
                                                     config_path=layout_config_path,
                                                     confidence_threshold=args.layout_confidence_threshold,
                                                     device=args.device)
    
    logger.info("Detecting Layouts in Image ... .")

    # Inference for layout detection on the image
    layout_detections = layout_detector.perdict(image)

    if layout_detections['bboxes'].numel()==0:
        
        layout_bboxes = torch.tensor([])
        layout_masks = torch.tensor([])
        layout_scores = torch.tensor([])
        layout_label_indices = torch.tensor([])

        filtered_layout_bboxes_by_nms = torch.tensor([])
        filtered_layout_masks_by_nms = torch.tensor([])
        filtered_layout_scores_by_nms = torch.tensor([])
        filtered_layout_label_indices_by_nms = torch.tensor([])

        postprocessed_layout_bboxes = torch.tensor([])
        postprocessed_layout_scores = torch.tensor([])
        postprocessed_layout_label_indices = torch.tensor([])

        postprocessed_line_masks = torch.tensor([])

        message = "Warning: There aren't any layout detections."
        logger.warning(message)
    else:
        # Intialize predictions
        layout_bboxes = layout_detections['bboxes']
        layout_masks = layout_detections['masks']
        layout_scores = layout_detections['scores']
        layout_label_indices = layout_detections['label_indices']

        # Perform NMS (Non-Maximum-Supression)
        filtered_indices = layout_detector.perform_nms(layout_bboxes,
                                                       layout_scores,
                                                       layout_label_indices,
                                                       args.layout_nms_threshold)
        
        logger.info("Performing NMS on the Layout Detections ... .")
        
        filtered_layout_bboxes_by_nms = layout_bboxes[filtered_indices]
        filtered_layout_masks_by_nms = layout_masks[filtered_indices]
        filtered_layout_scores_by_nms = layout_scores[filtered_indices]
        filtered_layout_label_indices_by_nms = layout_label_indices[filtered_indices]

        logger.info("Post-processing on the Layout Detections ... .")

        # PostProcess layout detections
        postprocessed_layout_detections= layout_detector.postpocess(image, 
                                                            layout_bboxes, 
                                                            layout_scores, 
                                                            layout_label_indices, 
                                                            args.layout_iou_threshold,
                                                            args.layout_overlap_threshold, 
                                                            args.layout_variance_threshold)
        
        postprocessed_layout_bboxes = postprocessed_layout_detections['bboxes']
        postprocessed_layout_scores = postprocessed_layout_detections['scores']
        postprocessed_layout_label_indices = postprocessed_layout_detections['label_indices']

        if postprocessed_layout_bboxes.numel()==0:
            message = """Warning : Post-processing on the layout detections is not possible. Please change the related parameters to enable the postprocessing.
    Notice: If post-processing on the layout detections is not possible, no lines will be detected."""
            logger.warning(message)
        # else:
        #     logger.info("Initializing the Model for Line Detection ... .")

        #     # Initialize line detector
        #     line_detector = line_detection.LineDetector(checkpoint_path=line_checkpoint_path,
        #                                             confidence_threshold=args.line_confidence_threshold,
        #                                             nms_threshold=args.line_nms_threshold)
            
        #     logger.info("Detecting text lines using layout detection...")

        #     line_detections = line_detector.predict_using_layout_detections(image,
        #                                                                     postprocessed_layout_detections)
            
        #     if len(line_detections)==0:
        #         message = "Warning: There aren't any line detections."
        #         logger.warning(message)
        #     else:
        #         logger.info("Post-processing on the Line Detections ... .")

        #         # PostProcess line detections
        #         postprocessed_line_detections = line_detector.postprocess(image,
        #                                                     line_detections['polygons'],
        #                                                     args.line_overlap_threshold,
        #                                                     args.line_trim_threshold)
            
        #         postprocessed_line_masks = postprocessed_line_detections['masks']

        #         if postprocessed_line_masks.numel()==0:
        #             message = """Warning : Post-processing on the line detections is not possible. Please change the related parameters to enable the postprocessing."""
        #             logger.warning(message)
        #         else :
                    # message = "Done successfully"
        else:
            message = "Done successfully"

    # Visualization 
    image_with_raw_layout_detections = draw_bboxes(image,
                                           layout_bboxes,
                                           layout_label_indices,
                                           layout_detection.LABEL_MAP_CATALOG,
                                           layout_detection.COLOR_MAP_CATALOG,
                                           show_label=False,
                                           text_only=args.text_only)
    
    image_with_filtered_layout_bboxes_by_nms = draw_bboxes(image,
                                                           filtered_layout_bboxes_by_nms,
                                                           filtered_layout_label_indices_by_nms,
                                                           label_map=layout_detection.LABEL_MAP_CATALOG,
                                                           color_map=layout_detection.COLOR_MAP_CATALOG,
                                                           scores=filtered_layout_scores_by_nms,
                                                           show_label=True,
                                                           text_only=args.text_only)
    
    image_with_filtered_layout_detections_by_nms = draw_masks(image_with_filtered_layout_bboxes_by_nms,
                                                             filtered_layout_masks_by_nms,
                                                             filtered_layout_label_indices_by_nms,
                                                             label_map=layout_detection.LABEL_MAP_CATALOG,
                                                             color_map=layout_detection.COLOR_MAP_CATALOG,
                                                             text_only=args.text_only)
    
    image_with_postprocessed_layout_detections = draw_bboxes(image,
                                                           postprocessed_layout_bboxes,
                                                           postprocessed_layout_label_indices,
                                                           label_map=layout_detection.LABEL_MAP_CATALOG,
                                                           color_map=layout_detection.COLOR_MAP_CATALOG,
                                                           scores=postprocessed_layout_scores,
                                                           show_label=True,
                                                           text_only=args.text_only)
    
    # image_with_postprocessed_line_detections = draw_masks(image,
    #                                                       postprocessed_line_masks)
    
    # Save results
    format = '.png'
    mmcv.imwrite(image_with_raw_layout_detections, f"raw_layout_detections{format}")
    mmcv.imwrite(image_with_filtered_layout_detections_by_nms, f"filtered_layout_detections_by_nms{format}")
    mmcv.imwrite(image_with_postprocessed_layout_detections, f"postprocessed_layout_detections{format}")
    # mmcv.imwrite(image_with_postprocessed_line_detections, f"postprocessed_line_detections{format}")

    # Save a log for the user
    with open("stdout.txt", 'w') as file:
        file.write(message)

if __name__=="__main__":
    args = make_parser()
    main(args)

    