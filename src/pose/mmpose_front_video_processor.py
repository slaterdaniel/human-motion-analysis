import cv2
import numpy as np
import os
import sys
from unittest.mock import MagicMock
import time
from src.pose import Engine
from src.main import frame_queue, video_metadata
from src.pose.front_angle_features import *
from ultralytics import YOLO

def get_data(show=False, user_video=None):
    mock_ext = MagicMock()
    mock_ext.__spec__ = MagicMock()
    sys.modules['mmcv._ext'] = mock_ext

    os.environ['TORCH_HOME'] = 'mmpose'

    from mmpose.apis import inference_topdown, init_model

    config_file = "mmpose/configs/wholebody_2d_keypoint/rtmpose/cocktail14/rtmw-l_8xb320-270e_cocktail14-384x288.py"
    checkpoint_file = "https://download.openmmlab.com/mmpose/v1/projects/rtmw/rtmw-dw-x-l_simcc-cocktail14_270e-384x288-20231122.pth"

    # Use YOLO26 model for bounding boxes
    bbox_model = YOLO("assets/yolo26_models/yolo26x-pose.pt")
    bbox_model.fuse()

    # MMPose COCO Wholebody model for pose estimation
    pose_model = init_model(config_file, checkpoint_file, device='mps')
    connections = pose_model.dataset_meta['skeleton_links'][:25]
    connection_colors = pose_model.dataset_meta['skeleton_link_colors'][:25]
    valid_landmarks = [0, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 18, 21]

    # TODO: Add more than just one foot keypoint (include heel and both toes)

    NOSE_KP       = 0
    L_SHOULDER_KP = 5
    R_SHOULDER_KP = 6
    L_ELBOW_KP    = 7
    R_ELBOW_KP    = 8
    L_WRIST_KP    = 9
    R_WRIST_KP    = 10
    L_HIP_KP      = 11
    R_HIP_KP      = 12
    L_KNEE_KP     = 13
    R_KNEE_KP     = 14
    L_ANKLE_KP    = 15
    R_ANKLE_KP    = 16
    L_FOOT_KP     = 20
    R_FOOT_KP     = 21
    L_HEEL_KP     = 24
    R_HEEL_KP     = 25


    all_data = []
    all_raw_data = []

    videos = Engine.find_videos(angle='front', user_video=user_video)

    for video in videos:
        Engine.apply_filters(video)
        cap = cv2.VideoCapture(f'assets/filtered_videos/{os.path.splitext(os.path.basename(video))[0]}.mp4')

        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        fps = int(cap.get(cv2.CAP_PROP_FPS))
        frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

        if user_video:
            user_skeleton, user_overlay = Engine.init_user_videos(width, height, fps)
            feature_coords = np.zeros((frame_count, 58))  # 62 features

        data = np.zeros((frame_count, 58))  # 62 features
        start = time.time()

        video_metadata['frame_count'] = frame_count

        for curr_frame in range(frame_count):
            ret, frame = cap.read()
            if not ret:
                break

            bbox_result = bbox_model.track(frame, verbose=False, persist=True)
            if not len(bbox_result[0].keypoints.xy):
                print(f"Frame: {curr_frame + 1}/{frame_count} Saved - No Person Detected")
                continue

            bbox_data = bbox_result[0].boxes.xyxy.cpu().numpy()
            results = inference_topdown(
                model=pose_model, img=frame,
                bboxes=bbox_data, bbox_format='xyxy')  # Run the pose estimation model

            # Extract data
            keypoints = results[0].pred_instances.keypoints[0].astype(np.float64)  # Array of [x, y]

            # right shoulder angle
            a = keypoints[R_ELBOW_KP]
            b = keypoints[R_SHOULDER_KP]
            c = keypoints[R_HIP_KP]
            data[curr_frame, R_SHOULDER_ANGLE] = Engine.find_angle(a, b, c)

            # left shoulder angle
            a = keypoints[L_ELBOW_KP]
            b = keypoints[L_SHOULDER_KP]
            c = keypoints[L_HIP_KP]
            data[curr_frame, L_SHOULDER_ANGLE] = Engine.find_angle(a, b, c)

            # right elbow angle
            a = keypoints[R_SHOULDER_KP]
            b = keypoints[R_ELBOW_KP]
            c = keypoints[R_WRIST_KP]
            data[curr_frame, R_ELBOW_ANGLE] = Engine.find_angle(a, b, c)

            # left elbow angle
            a = keypoints[L_SHOULDER_KP]
            b = keypoints[L_ELBOW_KP]
            c = keypoints[L_WRIST_KP]
            data[curr_frame, L_ELBOW_ANGLE] = Engine.find_angle(a, b, c)

            # right tibial angle
            a = keypoints[R_KNEE_KP]
            b = keypoints[R_ANKLE_KP]
            c = (keypoints[R_ANKLE_KP, 0], keypoints[R_ANKLE_KP, 1] - 100)
            data[curr_frame, R_TIBIAL_ANGLE] = Engine.find_angle(a, b, c)

            # left tibial angle
            a = keypoints[L_KNEE_KP]
            b = keypoints[L_ANKLE_KP]
            c = (keypoints[L_ANKLE_KP, 0], keypoints[L_ANKLE_KP, 1] - 100)
            data[curr_frame, L_TIBIAL_ANGLE] = Engine.find_angle(a, b, c)

            # Right Hip Adduction Angle
            a = keypoints[L_HIP_KP]
            b = keypoints[R_HIP_KP]
            c = keypoints[R_KNEE_KP]
            data[curr_frame, R_HIP_ADDUCTION_ANGLE] = Engine.find_angle(a, b, c)

            # Left Hip Adduction Angle
            a = keypoints[R_HIP_KP]
            b = keypoints[L_HIP_KP]
            c = keypoints[L_KNEE_KP]
            data[curr_frame, L_HIP_ADDUCTION_ANGLE] = Engine.find_angle(a, b, c)

            # Right Hip Internal Rotation Angle
            a = keypoints[R_ANKLE_KP]
            b = keypoints[R_KNEE_KP]
            c = (keypoints[R_KNEE_KP, 0], keypoints[R_KNEE_KP, 1] + 100)
            data[curr_frame, R_INT_HIP_ROT_ANGLE] = Engine.find_angle(a, b, c)

            # Left Hip Internal Rotation Angle
            a = keypoints[L_ANKLE_KP]
            b = keypoints[L_KNEE_KP]
            c = (keypoints[L_KNEE_KP, 0], keypoints[L_KNEE_KP, 1] + 100)
            data[curr_frame, L_INT_HIP_ROT_ANGLE] = Engine.find_angle(a, b, c)

            # Right Contralateral Pelvic Drop
            a = (keypoints[R_HIP_KP, 0] + 100, keypoints[R_HIP_KP, 1])
            b = keypoints[R_HIP_KP]
            c = keypoints[L_HIP_KP]
            data[curr_frame, R_CONTR_PELVIS_DROP_ANGLE] = Engine.find_angle(a, b, c)

            # Left Contralateral Pelvic Drop
            a = (keypoints[L_HIP_KP, 0] - 100, keypoints[L_HIP_KP, 1])
            b = keypoints[L_HIP_KP]
            c = keypoints[R_HIP_KP]
            data[curr_frame, L_CONTR_PELVIS_DROP_ANGLE] = Engine.find_angle(a, b, c)

            # Right Supination Angle
            a = keypoints[R_HEEL_KP]
            b = keypoints[R_ANKLE_KP]
            c = keypoints[R_KNEE_KP]
            data[curr_frame, R_SUPINATION_ANGLE] = Engine.find_angle(a, b, c)

            # Left Supination Angle
            a = keypoints[L_HEEL_KP]
            b = keypoints[L_ANKLE_KP]
            c = keypoints[L_KNEE_KP]
            data[curr_frame, L_SUPINATION_ANGLE] = Engine.find_angle(a, b, c)

            # center coordinates around waist to normalize data across user_input
            center_x = (keypoints[L_HIP_KP, 0] + keypoints[R_HIP_KP, 0]) / 2
            center_y = (keypoints[L_HIP_KP, 1] + keypoints[R_HIP_KP, 1]) / 2

            # scale by torso length so different size people can be compared
            right_torso = float(np.linalg.norm(keypoints[R_SHOULDER_KP] - keypoints[R_HIP_KP]))
            left_torso = float(np.linalg.norm(keypoints[L_SHOULDER_KP] - keypoints[L_HIP_KP]))

            torso_length = (right_torso + left_torso) / 2
            for i, lm in enumerate(keypoints[valid_landmarks]):
                x = lm[0] - center_x
                y = lm[1] - center_y

                data[curr_frame, NOSE_X + i * 2] = x / torso_length
                data[curr_frame, NOSE_Y + i * 2] = y / torso_length

                if user_video:
                    feature_coords[curr_frame, NOSE_X + i * 2] = x + (width / 2)
                    feature_coords[curr_frame, NOSE_Y + i * 2] = y + (height / 2)

            cv2.circle(frame, keypoints[L_WRIST_KP].astype(int), 5, tuple(map(int, connection_colors[R_WRIST_KP])), -1)
            cv2.circle(frame, keypoints[R_WRIST_KP].astype(int), 5, tuple(map(int, connection_colors[L_HIP_KP])), -1)

            if user_video:
                # Initialize blank canvas
                canvas = np.zeros((height, width, 3), dtype=np.uint8)

                # Draw circles for hands
                rhand = int(keypoints[R_WRIST_KP, 0] - center_x + (width / 2)), int(keypoints[R_WRIST_KP, 1] - center_y + (height / 2))
                lhand = int(keypoints[L_WRIST_KP, 0] - center_x + (width / 2)), int(keypoints[L_WRIST_KP, 1] - center_y + (height / 2))
                cv2.circle(canvas, rhand, 5, (255, 255, 255), -1)
                cv2.circle(canvas, lhand, 5, (255, 255, 255), -1)

            # Draw skeleton connection
            drawn = set()
            for i, (pt1, pt2) in enumerate(connections):
                lm1, lm2 = keypoints[pt1].astype(int), keypoints[pt2].astype(int)
                color = tuple(map(int, connection_colors[i]))
                cv2.line(frame, lm1, lm2, color, 4)

                if user_video:
                    lm1 = int(lm1[0] - center_x + (width / 2)), int(lm1[1] - center_y + (height / 2))
                    lm2 = int(lm2[0] - center_x + (width / 2)), int(lm2[1] - center_y + (height / 2))
                    cv2.line(canvas, lm1, lm2, (255, 255, 255), 5)
                    if lm1 not in drawn:
                        cv2.circle(canvas, lm1, 8, (255, 255, 255), -1)
                        drawn.add(lm1)
                    if lm2 not in drawn:
                        cv2.circle(canvas, lm2, 8, (255, 255, 255), -1)
                        drawn.add(lm2)

                    cv2.circle(canvas, lm2, 10, (255, 255, 255), -1)

            if user_video:
                user_skeleton.write(canvas)
                user_overlay.write(frame)

            if show:
                _, buffer = cv2.imencode(
                    '.jpg',
                    frame,
                    [cv2.IMWRITE_JPEG_QUALITY, 40]
                )

                while frame_queue.full():
                    frame_queue.get_nowait()

                frame_queue.put_nowait(buffer.tobytes())

            print(f"Frame: {curr_frame + 1}/{frame_count} Saved")

        while frame_queue.full():
            frame_queue.get_nowait()

        frame_queue.put_nowait(None)

        cap.release()
        if user_video:
            user_skeleton.release()
            user_overlay.release()

        # smooth angle data to reduce noise
        # smooth_window = 3
        # half_window = smooth_window // 2
        # for i in range(half_window, len(data) - half_window):
        #     data[i, :R_SHOULDER_ANGLE_VEL] = np.mean(data[i - half_window:i + half_window + 1, :R_SHOULDER_ANGLE_VEL], axis=0)

        # find angular velocities from smoothed angles
        for i in range(1, len(data)):
            data[i, R_SHOULDER_ANGLE_VEL:NOSE_X] = data[i, :R_SHOULDER_ANGLE_VEL] - data[i - 1, :R_SHOULDER_ANGLE_VEL]

        window_size, border, step = Engine.get_formatting()
        all_raw_data.append(data[border: -border - 1])

        if user_video:
            feature_coords[:, :NOSE_X] = data[:, :NOSE_X]

        inputs = []
        for i in range(0, len(data) - window_size, step):
            window = data[i:i + window_size]
            inputs.append(window)

        inputs = np.array(inputs)
        print(inputs.shape)

        all_data.append(inputs)
        print('TIME:', time.time() - start)

    all_data = np.concatenate(all_data, axis=0)
    all_raw_data = np.concatenate(all_raw_data, axis=0)

    if user_video:
        return all_data, all_raw_data, np.array(feature_coords).astype(int)

    return all_data, all_raw_data