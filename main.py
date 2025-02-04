
from args import make_parser
from predictors.layoutparser_predictor import DATASETS, CONFIG_PATH_CATLOG, LayoutDetection


if __name__=="__main__":

    args = make_parser()

    # if args.dataset_index == 0:
    #     config_path = f"lp://{DATASETS[args.dataset_index]}/{MODELS[1]}/config"
    # else:
    #     config_path = f"lp://{DATASETS[args.dataset_index]}/{MODELS[args.model_index]}/config"

    layout_detector = LayoutDetection(
                                    args.device,
                                    DATASETS[args.dataset_index], 
                                    # config_path, 
                                    args.confidence_threshold, 
                                    args.nms_threshold,
                                    args.iou_threshold,
                                    args.delta_varience_threshold,
                                    args.intersection_threshold
                                    )
    
    message = layout_detector.inference_detector(args.input, args.only_text)

    with open("stdout.txt", 'w') as out_file :
        out_file.write(message)