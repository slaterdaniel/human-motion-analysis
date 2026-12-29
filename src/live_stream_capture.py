import cv2
import numpy as np
import os
import sys
from unittest.mock import MagicMock
from ultralytics import YOLO

def live_video_capture():
    mock_ext = MagicMock()
    mock_ext.__spec__ = MagicMock()
    sys.modules['mmcv._ext'] = mock_ext

    os.environ['TORCH_HOME'] = 'mmpose'

    from mmpose.apis import inference_topdown, init_model

    config_file = "mmpose/configs/wholebody_2d_keypoint/rtmpose/cocktail14/rtmw-l_8xb320-270e_cocktail14-384x288.py"
    checkpoint_file = "https://download.openmmlab.com/mmpose/v1/projects/rtmw/rtmw-dw-x-l_simcc-cocktail14_270e-384x288-20231122.pth"

    # Use YOLO26 model for bounding boxes
    bbox_model = YOLO("assets/yolo26_models/yolo26n-pose.pt")
    bbox_model.fuse()

    # MMPose COCO Wholebody model for pose estimation
    pose_model = init_model(config_file, checkpoint_file, device='mps')
    connections = pose_model.dataset_meta['skeleton_links'][:25]
    connection_colors = pose_model.dataset_meta['skeleton_link_colors'][:25]

    cap = cv2.VideoCapture(0)

    while True:
        ret, frame = cap.read()
        if not ret: break

        bbox_result = bbox_model.track(frame, verbose=False, persist=True)
        if not len(bbox_result[0].keypoints.xy):
            continue

        bbox_data = bbox_result[0].boxes.xyxy.cpu().numpy()
        results = inference_topdown(
            model=pose_model, img=frame,
            bboxes=bbox_data, bbox_format='xyxy')  # Run the pose estimation model

        # Extract data
        keypoints = results[0].pred_instances.keypoints[0].astype(np.float64)  # Array of [x, y]

        for link, color in zip(connections, connection_colors):
            color = tuple(map(int, color))
            cv2.line(frame,
                     (int(keypoints[link[0]][0]), int(keypoints[link[0]][1])),
                     (int(keypoints[link[1]][0]), int(keypoints[link[1]][1])),
                     color, 3)

        cv2.imshow("Live", frame)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cv2.destroyAllWindows()
    cap.release()