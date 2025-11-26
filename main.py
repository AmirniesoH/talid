# Import necessary libraries
import os
import mmcv
from time import time
import numpy as np
from detectors.text_detector import TextDetector
from detectors.line_detector import LineDetector
from args import make_parser
from utils.logger import setup_logger
from utils.plot import draw_bboxes, draw_masks

logger = setup_logger(__name__)

def main(args):
    start_time = time()

    ROOT = os.path.dirname(os.path.realpath(__file__))

    text_detector_path = os.path.join(ROOT, "models/TextDetector.pth")
    line_detector_path= os.path.join(ROOT, "models/LineDetector.pth")
    text_detector_config_path = os.path.join(ROOT, "configs/TextConfig.py")
    line_detector_config_path= os.path.join(ROOT, "configs/LineConfig.py")    
    logger.info("Initialized detectors and their configs path.")

    text_detector = TextDetector(config_path=text_detector_config_path,
                                 model_path=text_detector_path,
                                 confidence_threshold=args.text_confidence_threshold,
                                 nms_threshold=1.0,
                                 device=args.device)
    logger.info("Text Detector is Loaded.")   
    
    line_detector = LineDetector(config_path=line_detector_config_path,
                                 model_path=line_detector_path,
                                 confidence_threshold=args.line_confidence_threshold,
                                 nms_threshold=args.line_nms_threshold,
                                 device=args.device)
    logger.info("Line Detector is Loaded.")


    image = mmcv.imread(args.input)

    text_detections = text_detector.predict(image)
    logger.info("Predicted Text Detections.")

    filtered_detections_by_nms = text_detector.filter_detections_by_nms(text_detections,
                                                                  args.text_nms_threshold)        
    logger.info("Applied NMS for the Text Detections.")

    postprocessed_text_detections= text_detector.postprocess(image, 
                                                            text_detections, 
                                                            iou_threshold = args.text_iou_threshold,
                                                            overlap_threshold = args.text_overlap_threshold, 
                                                            variance_threshold = args.text_variance_threshold)
    logger.info("Postprocessed Text Detections.")

    image_height, image_width = image.shape[:2]
    
    temporary_image = np.full(shape=(image_height, image_width, 3),
                              fill_value=(255,255, 255),
                              dtype=np.uint8)
    
    for postprocessed_text_bbox in postprocessed_text_detections['bboxes']:
        x_min, y_min, x_max, y_max = map(int, postprocessed_text_bbox)
        temporary_image[y_min:y_max, x_min:x_max] =  image[y_min:y_max, x_min:x_max]


    line_detections = line_detector.predict(temporary_image)            
    logger.info("Predicted Line Detections.")

    postprocessed_line_detections = line_detector.postprocess(temporary_image,
                                                              line_detections,
                                                              overlap_threshold = args.line_overlap_threshold)
    logger.info("PostProcessed Line Detections.")

    raw_texts = draw_bboxes(image,
                            text_detections['bboxes'],)                                           

    filtered_texts_by_nms = draw_bboxes(image,
                                        filtered_detections_by_nms['bboxes'],                        
                                        scores = filtered_detections_by_nms['scores'],
                                        class_name = "Text")
    filtered_texts_by_nms = draw_masks(filtered_texts_by_nms,
                                       filtered_detections_by_nms['masks'])
    
    
    postprocessed_texts = draw_bboxes(image,
                                      postprocessed_text_detections['bboxes'],
                                      class_name = "Text")   

    postprocessed_lines_with_masks = draw_masks(image,
                                     postprocessed_line_detections['masks'],
                                     color="randomly")
    
    postprocessed_lines_with_bboxes = draw_bboxes(image,
                                     postprocessed_line_detections['bboxes'],
                                     color="randomly")
    
    # Save results
    format = '.png'
    mmcv.imwrite(raw_texts, f"raw_texts{format}")
    mmcv.imwrite(filtered_texts_by_nms, f"filtered_texts_by_nms{format}")
    mmcv.imwrite(postprocessed_texts, f"postprocessed_texts{format}")
    mmcv.imwrite(postprocessed_lines_with_masks, f"postprocessed_lines_with_masks{format}")
    mmcv.imwrite(postprocessed_lines_with_bboxes, f"postprocessed_lines_with_bboxes{format}")

    end_time = time()

    # Save a log for the user
    with open("stdout.txt", 'w') as file:
        file.write(f"Excution Time is {(end_time - start_time):.2f}s")

if __name__=="__main__":
    args = make_parser()
    main(args)

    