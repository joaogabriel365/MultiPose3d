import numpy as np
import cv2
import torch
import torchvision
from tqdm import tqdm
import os
import matplotlib.pyplot as plt
import time
import math
from ultralytics import YOLO

# Assuming these imports exist in your local environment
from models.res50_mobilenetv2_rle import Res50_Mobilenetv2_RLE
from utils.transform import ProcessBox, pixel2cam, pre2coord
from utils.REBA import REBA
from utils.utils import Vis_keypoints_2d, Vis_keypoints_3d


# --- Configuration ---
input_size = [192, 256]
input_size_root = [256, 256]
bbox_real = (2000, 2000)
focal = [1500, 1500] 
CTX = torch.device('cuda') if torch.cuda.is_available() else torch.device('cpu')
print("="*30)
print(f"Using device: {CTX}")
print("="*30)

COCO_INSTANCE_CATEGORY_NAMES = [
    '__background__', 'person', 'bicycle', 'car', 'motorcycle', 'airplane', 'bus',
    'train', 'truck', 'boat', 'traffic light', 'fire hydrant', 'N/A', 'stop sign',
    'parking meter', 'bench', 'bird', 'cat', 'dog', 'horse', 'sheep', 'cow',
    'elephant', 'bear', 'zebra', 'giraffe', 'N/A', 'backpack', 'umbrella', 'N/A', 'N/A',
    'handbag', 'tie', 'suitcase', 'frisbee', 'skis', 'snowboard', 'sports ball',
    'kite', 'baseball bat', 'baseball glove', 'skateboard', 'surfboard', 'tennis racket',
    'bottle', 'N/A', 'wine glass', 'cup', 'fork', 'knife', 'spoon', 'bowl',
    'banana', 'apple', 'sandwich', 'orange', 'broccoli', 'carrot', 'hot dog', 'pizza',
    'donut', 'cake', 'chair', 'couch', 'potted plant', 'bed', 'N/A', 'dining table',
    'N/A', 'N/A', 'toilet', 'N/A', 'tv', 'laptop', 'mouse', 'remote', 'keyboard', 'cell phone',
    'microwave', 'oven', 'toaster', 'sink', 'refrigerator', 'N/A', 'book',
    'clock', 'vase', 'scissors', 'teddy bear', 'hair drier', 'toothbrush'
]



def LoadModel(model_path):
    """ Loads the trained pose estimation model from the specified path."""
    m = Res50_Mobilenetv2_RLE()
    m.load_state_dict(torch.load(model_path, weights_only=True), strict=False)
    m.to(CTX)
    m.eval()
    return m


# --- Detection Models ---

def get_person_detection_boxes_rcnn(img_tensor, box_model, threshold=0.7):
    pred = box_model([img_tensor])
    pred_classes = [COCO_INSTANCE_CATEGORY_NAMES[i] for i in list(pred[0]['labels'].cpu().numpy())]
    pred_boxes = [[(i[0], i[1]), (i[2], i[3])]
                  for i in list(pred[0]['boxes'].detach().cpu().numpy())]
    pred_score = list(pred[0]['scores'].detach().cpu().numpy())
    
    if not pred_score or max(pred_score) < threshold:
        return []

    pred_t = [pred_score.index(x) for x in pred_score if x > threshold][-1]
    pred_boxes = pred_boxes[:pred_t+1]
    pred_classes = pred_classes[:pred_t+1]

    person_boxes = []
    for idx, box in enumerate(pred_boxes):
        if pred_classes[idx] == 'person' and (box[1][0] - box[0][0]) * (box[1][1] - box[0][1]) > 100:
            person_boxes.append(box)
    return person_boxes


def get_person_detection_boxes_yolo(img_bgr, yolo_model, threshold=0.3):
    # YOLO expects BGR numpy array directly
    results = yolo_model(img_bgr, verbose=False, classes=[0], conf=threshold) # class 0 is person
    
    person_boxes = []
    for result in results:
        boxes = result.boxes.xyxy.cpu().numpy() # x1, y1, x2, y2
        for box in boxes:
            formatted_box = [(box[0], box[1]), (box[2], box[3])]
            area = (box[2] - box[0]) * (box[3] - box[1])
            if area > 100:
                person_boxes.append(formatted_box)
    return person_boxes


# --- Batch Prediction ---

def Prediction(img_bgr, pose_model, det_model, detector_type='rcnn', person_boxes=None):
    height, width = img_bgr.shape[:2]
    
    # 1. Detection Phase
    if person_boxes is None:
        start_time = time.time()
        if detector_type == 'rcnn':
            img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
            img_tensor = torch.from_numpy(img_rgb/255.).permute(2,0,1).float().to(CTX)
            person_boxes = get_person_detection_boxes_rcnn(img_tensor, det_model)
        elif detector_type == 'yolo':
            person_boxes = get_person_detection_boxes_yolo(img_bgr, det_model)
        end_time = time.time()
        det_time = end_time - start_time
    
    if not person_boxes:
        return None, None, None, None, None, None, []

    # 2. Batch Preparation Phase
    img_batch = []
    k_value_batch = []
    meta_info_batch = [] 

    for box in person_boxes:
        img_crop, bbox = ProcessBox(box, img_bgr, input_size) 
        k_val = np.array([math.sqrt(bbox_real[0]*bbox_real[1]*focal[0]*focal[1]/(bbox[2]*bbox[3]))]).astype(np.float32)
        
        img_batch.append(img_crop)
        k_value_batch.append(torch.FloatTensor(k_val))
        meta_info_batch.append(bbox)

    # 3. Batch Inference Phase (Simultaneous Prediction)
    if len(img_batch) > 0:
        img_tensor_batch = torch.stack(img_batch).to(CTX)
        k_tensor_batch = torch.stack(k_value_batch).to(CTX)
        
        with torch.no_grad():
            output = pose_model(img_tensor_batch, k_tensor_batch)
        
        pred_jts_batch = output.pred_jts.detach().cpu().numpy()     # (B, 18, 3)
        pred_score_batch = output.maxvals.detach().cpu().numpy()    # (B, 18, 1)
        pred_root_batch = output.pred_root.detach().cpu().numpy()   # (B, 1, 3)

        # 4. Post-processing Phase
        preds_jts_2d, preds_jts_3d, preds_score, risks, REBAScores = [], [], [], [], []
        
        for i in range(len(img_batch)):
            pred_jts = pred_jts_batch[i]
            score = pred_score_batch[i]
            root = pred_root_batch[i]
            bbox = meta_info_batch[i]

            risk, REBAScore = REBA(pred_jts)

            pred_jts_real = pre2coord(pred_jts, input_size, bbox, output_3d=True)

            pred_jts_3d_real = pred_jts_real.copy()
            pred_jts_3d_real[:, 2] = pred_jts_3d_real[:, 2]*2000 + root[0, 2]
            pred_jts_3d_real = pixel2cam(pred_jts_3d_real, focal, [width/2, height/2])

            preds_jts_2d.append(pred_jts_real)
            preds_jts_3d.append(pred_jts_3d_real)
            preds_score.append(score)
            risks.append(risk)
            REBAScores.append(REBAScore)

        return preds_jts_2d, preds_jts_3d, preds_score, risks, REBAScores, det_time, person_boxes
    
    return None, None, None, None, None, None, []



# --- Processing Loop (Handles both Speed Test and Visualization) ---

def run_processing(images, pose_model, det_model, detector_type, visualize=False, output_dir=None):
    
    # Create temp folder for frames if visualizing
    if visualize and output_dir:
        os.makedirs(output_dir, exist_ok=True)

    for i, img_bgr in enumerate(tqdm(images, desc=f"Processing ({detector_type}, Vis={visualize})")):
        
        # Run Prediction
        # Note: We are not using tracking here to ensure fair detection speed comparison per frame
        preds_jts_2d, preds_jts_3d, preds_score, risks, REBAScores, det_time, _ = Prediction(
            img_bgr, pose_model, det_model, detector_type=detector_type, person_boxes=None
        )

        if not visualize:
            continue
            
        # --- Visualization Logic (Only runs if visualize=True) ---
        if preds_jts_2d is not None:
            
            # 1. Draw 2D
            for (pred_jts, pred_score, risk, REBAScore) in zip(preds_jts_2d, preds_score, risks, REBAScores):
                pred_2d = np.concatenate([pred_jts[:,:2], pred_score], axis=1)
                img_bgr = Vis_keypoints_2d(img_bgr, pred_2d, r=4, lw=4)
                
                xmin, ymin = np.min(pred_jts[:,:2], axis=0)
                
                # Adaptively adjust text size, line thickness, and gap space between "REBA" and "Risk" based on image size
                scale_factor = max(img_bgr.shape[0], img_bgr.shape[1]) / 1000  # Base scale on a 1000px reference
                font_scale = 0.6 * scale_factor
                line_thickness = int(2 * scale_factor)
                gap = int(30 * scale_factor)
                
                cv2.putText(img_bgr, f'REBA: {REBAScore:d}', (int(xmin), int(0.75*ymin)), cv2.FONT_HERSHEY_SIMPLEX, font_scale, (0, 0, 255), line_thickness, cv2.LINE_AA)
                cv2.putText(img_bgr, f'Risk: {risk}', (int(xmin), int(0.75*ymin) + gap), cv2.FONT_HERSHEY_SIMPLEX, font_scale, (0, 0, 255), line_thickness, cv2.LINE_AA)
            
            cv2.imwrite(os.path.join(output_dir, str(i).zfill(5) + '_2d.jpg'), img_bgr)
            
            # 2. Draw 3D (Matplotlib)
            # Define axis limits (static for stability or dynamic)
            height, width = img_bgr.shape[:2]
            # 3D visualization
            # Calculate the axis limits (you may revise the limits for better visualization based on your dataset)
            x_min, z_min, y_min = np.min(np.array([np.min(np.array(preds_jt_3d).reshape(-1,3), axis = 0) for preds_jt_3d in preds_jts_3d]), axis = 0)
            x_max, z_max, y_max = np.max(np.array([np.max(np.array(preds_jt_3d).reshape(-1,3), axis = 0) for preds_jt_3d in preds_jts_3d]), axis = 0)
            xmin, xmax = x_min-0.2*(x_max-x_min), x_max + 0.2*(x_max-x_min)
            zmin, zmax = 0, 2400
            ymin, ymax = y_min-0.2*(y_max-y_min), y_max + 0.2*(y_max-y_min)
            axis_lim = [[xmin, xmax], [zmin, zmax], [ymin, ymax]]
            
            # Adaptively adjust point size and line width based on image size
            scale_factor = max(img_bgr.shape[0], img_bgr.shape[1]) / 1000  # Base scale on a 1000px reference
            s = 20 * scale_factor
            lw = 5 * scale_factor
            
            fig = plt.figure(dpi=100, figsize=(width/100, height/100))
            ax = plt.axes(projection='3d')
            for pred_3d in preds_jts_3d:
                ax = Vis_keypoints_3d(ax, pred_3d, img_bgr.shape, axis_lim=axis_lim, s=s, lw=lw)
            
            plt.subplots_adjust(left=0, right=1, top=1.2, bottom=-0.2)
            save_path_3d = os.path.join(output_dir, str(i).zfill(5) + '_3d.jpg')
            plt.savefig(save_path_3d)
            plt.close('all')
            
           
    
    

def main(file_path, model_path, det_model_path):
    # Load images
    print("Loading Images...")
    names = sorted(os.listdir(file_path))
    images = []
    for name in names:
        if name.endswith(('.jpg', '.png', '.jpeg')):
            img_path = os.path.join(file_path, name)
            img_bgr = cv2.imread(img_path)
            images.append(img_bgr)
    
    # Load Models
    print("Loading Models...")
    pose_model = LoadModel(model_path)

    # # Faster R-CNN detection model
    # rcnn_model = torchvision.models.detection.fasterrcnn_resnet50_fpn(pretrained=True)
    # rcnn_model.to(CTX)
    # rcnn_model.eval()
    # run_processing(images, pose_model, rcnn_model, 'rcnn', visualize=True, output_dir='output')

    # Yolo detection model
    yolo_model = YOLO(det_model_path)  # Load the YOLO model from the specified path
    yolo_model.to(CTX)
    
    # Test YOLO
    run_processing(images, pose_model, yolo_model, 'yolo', visualize=True, output_dir='output')

   

if __name__ == '__main__':
    model_path = 'checkpoints/final.pth'
    det_model_path = 'checkpoints/yolov8n.pt'
    file_path = 'input' 
    
    if os.path.exists(file_path):
        main(file_path, model_path, det_model_path)
    else:
        print("File not found.")