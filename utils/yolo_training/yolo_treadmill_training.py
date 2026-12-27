from ultralytics import YOLO
import os
import cv2
import numpy as np

def draw_skeletons(image, keypoints):
    annotated = image.copy()

    # COCO-17 skeleton connections
    skeleton = (
        (5, 6),
        (5, 7), (7, 9),
        (6, 8), (8, 10),
        (5, 11), (6, 12),
        (11, 12),
        #(11, 13), #(13, 15),
        #(12, 14), #(14, 16)
    )
    # Draw skeleton connection
    for start, end in skeleton:
        x1, y1 = keypoints[start]
        x2, y2 = keypoints[end]

        cv2.line(
            annotated,
            (int(x1), int(y1)),
            (int(x2), int(y2)),
            (255, 0, 0),
            2
        )

        # Draw keypoints
        for x, y in keypoints:
            cv2.circle(annotated, (int(x), int(y)), 3, (0, 255, 0), -1)

    return annotated

def click_event(event, x, y, flags, params):
    if event == cv2.EVENT_LBUTTONDOWN or event == cv2.EVENT_RBUTTONDOWN:
        if event == cv2.EVENT_RBUTTONDOWN:
            params['kpt_i'] -= 1
            if params['kpt_i'] < 0: params['kpt_i'] = 0
            params['img'] = params['last_frame']
            print("back ", params['kpt_i'])
            cv2.imshow("Image", params['img'])

            if params['kpt_i'] == 0:
                params['anchor'] = params['Left Hip']
            elif params['kpt_i'] == 1:
                params['anchor'] = params['Left Knee']
            elif params['kpt_i'] < 5:
                params['anchor'] = params['Left Ankle']
            elif params['kpt_i'] == 5:
                params['anchor'] = params['Right Hip']
            elif params['kpt_i'] == 6:
                params['anchor'] = params['Right Knee']
            else:
                params['anchor'] = params['Right Ankle']

        if event == cv2.EVENT_LBUTTONDOWN:
            if params['kpt_i'] > 9:
                print('Frame Complete.\npress any key to move on\n')
                return
            kpt_strings = params['kpt_strings']
            x, y = int(x), int(y)
            i = params['kpt_i']
            current_anchor = params['anchor']
            params['last_frame'] = params['img'].copy()

            cv2.line(params['img'], (x, y), (int(current_anchor[0]), int(current_anchor[1])), (0, 0, 255), 2)
            cv2.circle(params['img'], (x, y), 3, (0, 255, 0), -1)
            cv2.imshow("Image", params['img'])
            cv2.setMouseCallback("Image", lambda _, __, ___, ____, _____: None)

            print("Visibility = ", end='')
            vis = float(chr(cv2.waitKey(0)))
            print(vis, '\n')
            params[kpt_strings[i]] = (x, y, vis)

            params['kpt_i'] += 1

            if params['kpt_i'] == 0:
                params['anchor'] = params['Left Hip']
            elif params['kpt_i'] == 1:
                params['anchor'] = params['Left Knee']
            elif params['kpt_i'] < 5:
                params['anchor'] = params['Left Ankle']
            elif params['kpt_i'] == 5:
                params['anchor'] = params['Right Hip']
            elif params['kpt_i'] == 6:
                params['anchor'] = params['Right Knee']
            else:
                params['anchor'] = params['Right Ankle']

            if params['kpt_i'] < 10:
                print("Click: ", kpt_strings[params['kpt_i']])

            cv2.setMouseCallback("Image", click_event, params)


def main():
    starting_video = "SHU-vsl-bounce-6.6mph.mp4" # Enter Video To Start On Here
    starting_frame = 0
    folder_dir = '../../assets/filtered_videos'
    training_videos = os.listdir(folder_dir)
    valid_filetypes = {'mp4', 'mov'}
    model = YOLO('../../assets/yolo26_models/yolo26x-pose.pt')
    kpt_strings = ('Left Knee', 'Left Ankle', 'Left Heel', 'Left Big Toe', 'Left Small Toe',
                   'Right Knee', 'Right Ankle', 'Right Heel', 'Right Big Toe', 'Right Small Toe')

    for video in training_videos:
        if video[-3:].lower() not in valid_filetypes: continue
        if starting_video and starting_video != video:
            continue

        starting_video = ""
        video_str = os.path.join(folder_dir, video)
        cap = cv2.VideoCapture(video_str)
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        frame_count = starting_frame
        cap.set(cv2.CAP_PROP_POS_FRAMES, starting_frame)

        while True:
            ret, frame = cap.read()
            if not ret: break
            frame_copy = frame.copy()

            result = model.predict(frame)[0]
            keypoints = result.keypoints.data.cpu().numpy()[0, :13]
            normalized_keypoints = result.keypoints.xyn.cpu().numpy()[0, :13]
            bounding_box_dims = result.boxes.xywhn.cpu().numpy()[0]

            image = draw_skeletons(frame, keypoints[:, :-1])
            cv2.imshow("Image", image)
            data = {
                'img': image,
                'anchor': tuple(keypoints[-2, :-1]),
                'Left Hip': tuple(keypoints[-2, :-1]),
                'Right Hip': tuple(keypoints[-1, :-1]),
                'kpt_i': 0,
                'kpt_strings': kpt_strings,
                'last_frame': None
            }
            cv2.setMouseCallback("Image", click_event, data)
            print('Click:  Left Knee')
            cv2.waitKey(0)

            for kpt in kpt_strings:
                data[kpt] = data[kpt][0] / width, data[kpt][1] / height, data[kpt][2]

            visibilities = [2.0 if x > 0.7 else 1.0 for x in keypoints[:, -1]]
            print(visibilities)

            normalized_keypoints = np.column_stack([normalized_keypoints, visibilities])
            print(normalized_keypoints)

            new_frame_kpts = np.array([
                *normalized_keypoints,
                data['Left Knee'], data['Right Knee'],
                data['Left Ankle'], data['Right Ankle'],
                data['Left Heel'], data['Right Heel'],
                data['Left Big Toe'], data['Right Big Toe'],
                data['Left Small Toe'], data['Right Small Toe'],
            ]).flatten()
            label_frame = np.concatenate([bounding_box_dims, new_frame_kpts])

            n_zeros = 6 - len(str(frame_count))
            labels_file_path = f"treadmill_pose_dataset/labels/train/{video}"
            images_file_path = f"treadmill_pose_dataset/images/train/{video}"
            os.makedirs(labels_file_path, exist_ok=True)
            os.makedirs(images_file_path, exist_ok=True)
            file_name = f"{'0' * n_zeros}{frame_count}"
            cv2.imwrite(f"{images_file_path}/{file_name}.jpg", frame_copy)

            with open(f"{labels_file_path}/{file_name}.txt", "w") as f:
                data = "0 " + " ".join(f"{x:.6f}" for x in label_frame)
                print(data)
                f.write(data)

            frame_count += 1
            print(f'\nNEXT FRAME: {frame_count}')

main()