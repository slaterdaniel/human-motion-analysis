import cv2
import mediapipe as mp
import numpy as np
import src.pose.Engine as Engine
import os
from src.main import frame_queue, video_metadata

def get_data(show=False, user_video=None):
    mp_pose = mp.solutions.pose
    pose = mp_pose.Pose(
        static_image_mode=False,
        model_complexity=2,
        smooth_landmarks=True,
        enable_segmentation=False,
        smooth_segmentation=False,
        min_detection_confidence=0.5,
        min_tracking_confidence=0.99
    )

    valid_landmarks = [0, 11, 12, 13, 14, 15, 16, 23, 24, 25, 26, 27, 28, 31, 32]

    all_data = []
    all_raw_data = []

    videos = Engine.find_videos(angle='side', user_video=user_video)

    for video in videos:
        Engine.apply_filters(video)
        cap = cv2.VideoCapture(f'assets/filtered_videos/{os.path.splitext(os.path.basename(video))[0]}.mp4')

        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        fps = int(cap.get(cv2.CAP_PROP_FPS))
        frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

        if user_video:
            user_skeleton, user_overlay = Engine.init_user_videos(width, height, fps)
            feature_coords = np.zeros((frame_count, 50))

        data = np.zeros((frame_count, 50))  # 50 features

        video_metadata['frame_count'] = frame_count

        for curr_frame in range(frame_count):
            ret, frame = cap.read()
            if not ret:
                break

            image_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            results = pose.process(image_rgb)

            if results.pose_landmarks:
                current_pose = results.pose_landmarks.landmark

                # right shoulder angle
                a = (current_pose[14].x, current_pose[14].y)
                b = (current_pose[12].x, current_pose[12].y)
                c = (current_pose[24].x, current_pose[24].y)
                data[curr_frame, 0] = Engine.find_angle(a, b, c)

                # left shoulder angle
                a = (current_pose[13].x, current_pose[13].y)
                b = (current_pose[11].x, current_pose[11].y)
                c = (current_pose[23].x, current_pose[23].y)
                data[curr_frame, 1] = Engine.find_angle(a, b, c)

                # right elbow angle
                a = (current_pose[12].x, current_pose[12].y)
                b = (current_pose[14].x, current_pose[14].y)
                c = (current_pose[16].x, current_pose[16].y)
                data[curr_frame, 2] = Engine.find_angle(a, b, c)

                # left elbow angle
                a = (current_pose[11].x, current_pose[11].y)
                b = (current_pose[13].x, current_pose[13].y)
                c = (current_pose[15].x, current_pose[15].y)
                data[curr_frame, 3] = Engine.find_angle(a, b, c)

                # right hip angle
                a = (current_pose[12].x, current_pose[12].y)
                b = (current_pose[24].x, current_pose[24].y)
                c = (current_pose[26].x, current_pose[26].y)
                data[curr_frame, 4] = Engine.find_angle(a, b, c)

                # left hip angle
                a = (current_pose[11].x, current_pose[11].y)
                b = (current_pose[23].x, current_pose[23].y)
                c = (current_pose[25].x, current_pose[25].y)
                data[curr_frame, 5] = Engine.find_angle(a, b, c)

                # right knee angle
                a = (current_pose[24].x, current_pose[24].y)
                b = (current_pose[26].x, current_pose[26].y)
                c = (current_pose[28].x, current_pose[28].y)
                data[curr_frame, 6] = Engine.find_angle(a, b, c)

                # left knee angle
                a = (current_pose[23].x, current_pose[23].y)
                b = (current_pose[25].x, current_pose[25].y)
                c = (current_pose[27].x, current_pose[27].y)
                data[curr_frame, 7] = Engine.find_angle(a, b, c)

                # right ankle angle
                a = (current_pose[26].x, current_pose[26].y)
                b = (current_pose[28].x, current_pose[28].y)
                c = (current_pose[32].x, current_pose[32].y)
                data[curr_frame, 8] = Engine.find_angle(a, b, c)

                # left ankle angle
                a = (current_pose[25].x, current_pose[25].y)
                b = (current_pose[27].x, current_pose[27].y)
                c = (current_pose[31].x, current_pose[31].y)
                data[curr_frame, 9] = Engine.find_angle(a, b, c)

                # center coordinates around waist to normalize data across user_input
                center_x = (current_pose[23].x + current_pose[24].x) / 2
                center_y = (current_pose[23].y + current_pose[24].y) / 2

                # scale by torso length so different size people can be compared
                right_torso = float(np.linalg.norm(
                    np.array([current_pose[12].x, current_pose[12].y]) -
                    np.array([current_pose[24].x, current_pose[24].y])))

                left_torso = float(np.linalg.norm(
                    np.array([current_pose[11].x, current_pose[11].y]) -
                    np.array([current_pose[23].x, current_pose[23].y])))

                torso_length = (right_torso + left_torso) / 2
                count = 0

                for i, lm in enumerate(current_pose):
                    if i in valid_landmarks:
                        x = lm.x - center_x
                        y = lm.y - center_y

                        data[curr_frame, 20 + count * 2] = x / torso_length
                        data[curr_frame, 21 + count * 2] = y / torso_length

                        if user_video:
                            feature_coords[curr_frame, 20 + count * 2] = (x + 0.5) * width
                            feature_coords[curr_frame, 21 + count * 2] = (y + 0.5) * height

                        count += 1


                if user_video:
                    canvas = np.zeros((height, width, 3), dtype=np.uint8)
                    drawn = set()

                for connection in mp_pose.POSE_CONNECTIONS:
                    start = connection[0]
                    end = connection[1]

                    lm1 = results.pose_landmarks.landmark[start]
                    lm2 = results.pose_landmarks.landmark[end]

                    raw_lm1 = int(lm1.x * width), int(lm1.y * height)
                    raw_lm2 = int(lm2.x * width), int(lm2.y * height)
                    cv2.line(frame, raw_lm1, raw_lm2, (255, 255, 255), 4)

                    if user_video:
                        x1 = int((lm1.x - center_x + 0.5) * width)
                        y1 = int((lm1.y - center_y + 0.5) * height)

                        x2 = int((lm2.x - center_x + 0.5) * width)
                        y2 = int((lm2.y - center_y + 0.5) * height)

                        # x1 = (lm1.x - center_x) / torso_length
                        # y1 = (lm1.y - center_y) / torso_length
                        #
                        # x1 = int((x1 / 3 + 0.5) * width)
                        # y1 = int((y1 / 3 + 0.5) * height)
                        #
                        # x2 = (lm2.x - center_x) / torso_length
                        # y2 = (lm2.y - center_y) / torso_length
                        #
                        # x2 = int((x2 / 3 + 0.5) * width)
                        # y2 = int((y2 / 3 + 0.5) * height)

                        cv2.line(canvas, (x1, y1), (x2, y2), (255, 255, 255), 5)
                        if (x1, y1) not in drawn:
                            cv2.circle(canvas, (x1, y1), 8, (255, 255, 255), -1)
                            drawn.add((x1, y1))
                        if (x2, y2) not in drawn:
                            cv2.circle(canvas, (x2, y2), 8, (255, 255, 255), -1)
                            drawn.add((x2, y2))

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
        smooth_window = 3
        half_window = smooth_window // 2
        for i in range(half_window, len(data) - half_window):
            data[i, :10] = np.mean(data[i - half_window:i + half_window + 1, :10], axis=0)

        # find angular velocities from smoothed angles
        for i in range(1, len(data)):
            data[i, 10:20] = data[i, :10] - data[i - 1, :10]

        window_size, border, step = Engine.get_formatting()

        all_raw_data.append(data[border: -border - 1])

        if user_video:
            feature_coords[:, :20] = data[:, :20]

        inputs = []
        for i in range(0, len(data) - window_size, step):
            window = data[i:i + window_size]
            inputs.append(window)

        inputs = np.array(inputs)
        print(inputs.shape)

        all_data.append(inputs)

    all_data = np.concatenate(all_data, axis=0)
    all_raw_data = np.concatenate(all_raw_data, axis=0)

    if user_video:
        return all_data, all_raw_data, np.array(feature_coords).astype(int)

    return all_data, all_raw_data

