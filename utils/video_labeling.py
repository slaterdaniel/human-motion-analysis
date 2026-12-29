import cv2
import numpy as np
import os
from src.pose import Engine
import pandas as pd
import ast

# Column  Content            Coding
# 1       sequence instance  0..1919
# 2       frame number       A..B
# 3       weight class       0:no weights 1:left leg 2:both legs
# 4       has gait freeze    0:no 1:yes
# 5       has obstacle       0:no 1:yes
# 6       person ID          0..31
# 7-23    17 joint positions "[image-col image-row depth]"

def organize_weightgait_videos():
    data_csv = pd.read_csv('data/WeightGait/Absolute_Data.csv').to_numpy()
    valid_index = ~data_csv[:, 2:5].any(axis=1)
    valid_data = data_csv[valid_index]
    valid_video_ids = set(valid_data[:, 0])
    fourcc = cv2.VideoWriter_fourcc(*'avc1')

    for video_id in valid_video_ids:
        video_str = f'data/WeightGait/RGB_videos/Instance_{video_id}.0.mp4'
        cap = cv2.VideoCapture(video_str)
        width, height = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        output_str = f'data/training/side_angle/WeightGait_{video_id}.mp4'
        out = cv2.VideoWriter(output_str,
                              fourcc, int(cap.get(cv2.CAP_PROP_FPS)),
                              (width, height))
        frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))-1

        first_frame = True
        for frame_n in range(frame_count):
            ret, frame = cap.read()
            if not ret: break
            keypoint1 = data_csv[data_csv[:, 0] == video_id][frame_n, 6]
            if keypoint1 == '[0, 0, 0]':
                continue

            if first_frame:
                first_frame = False
                x_location = ast.literal_eval(keypoint1)[1]
                if x_location > width / 2:
                    os.remove(output_str)
                    break

            out.write(frame)

        out.release()
        cap.release()


def label():
    file_path = 'data/training/side_angle'
    for video in os.listdir(file_path):
        full_path = f'{file_path}/{video}'
        if full_path[:-3] + 'npy' in os.listdir('assets/training_video_labels'):
            print(f"{video} already has been labeled. If you would like to replace this file delete iit from assets/training_video/labels")
            continue

        cap = cv2.VideoCapture(full_path)
        frame_num = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        border = Engine.get_formatting()[1]

        print(f'NEW VIDEO: {video}')
        print('FRAMES:', frame_num)
        print('WINDOWS:', frame_num - 1 - border * 2)
        print('BORDER:', border)
        print('Input Phase of Currently Displayed Phase\n\n')

        phase_labels = []
        curr_frame = border
        cap.set(cv2.CAP_PROP_POS_FRAMES, curr_frame)

        PHASE_STRINGS = ('Right Ground Contact',
                         'Right Propulsion',
                         'Right Flight',
                         'Left Ground Contact',
                         'Left Propulsion',
                         'Left Flight')

        while True:
            ret, frame = cap.read()
            if curr_frame >= frame_num - border - 1:
                break

            cv2.imshow('Labeling Utility', frame)

            key = cv2.waitKey(0) & 0xFF # Wait for keypress per frame

            if curr_frame == border:
                while True:
                    print('Starting Phase:')
                    if key == ord('0'):
                        label = 0
                        break
                    elif key == ord('1'):
                        label = 1
                        break
                    elif key == ord('2'):
                        label = 2
                        break
                    elif key == ord('3'):
                        label = 3
                        break
                    elif key == ord('4'):
                        label = 4
                        break
                    elif key == ord('5'):
                        label = 5
                        break

                phase_labels.append(label)
                print(f'Labeled Frame {curr_frame} as "{PHASE_STRINGS[label]}"')
                curr_frame += 1

            elif key == ord('1'):
                label += 1
                if label > 5:
                    label = 0
                phase_labels.append(label)
                print(f'Labeled Frame {curr_frame} as "{PHASE_STRINGS[label]}"')
                curr_frame += 1

            elif key == ord('0'):
                phase_labels.append(label)
                print(f'Labeled Frame {curr_frame} as "{PHASE_STRINGS[label]}"')
                curr_frame += 1

            elif key == ord('s'):
                print(f'\nFrame {curr_frame}: {phase_labels}\n')
                cap.set(cv2.CAP_PROP_POS_FRAMES, curr_frame)

            else:
                curr_frame -= 1
                print(f'Removed Label "{PHASE_STRINGS[phase_labels.pop()]}" from frame {curr_frame}')
                cap.set(cv2.CAP_PROP_POS_FRAMES, curr_frame)

        cv2.destroyAllWindows()
        np.save(f'assets/training_video_labels/{os.path.splitext(os.path.basename(video))[0]}.npy', phase_labels)
        print(f'\nFinal Labels:\n{np.array(phase_labels)}')
        print(f'Length = {len(phase_labels)}/{frame_num - 1 - border * 2}')


