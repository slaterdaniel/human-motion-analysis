from Cython.Shadow import returns
from ultralytics import YOLO
import cv2
import os
import numpy as np

images_path  = "../data/user_input/coco8-pose/images/train"
dataset_path = "../data/user_input/coco8-pose/labels/train"
first_video  = ""

model = YOLO('../assets/yolo26_models/yolo26x-pose.pt')

i = 0
person = 0
kpt_strings = ('Left Heel', 'Left Big Toe', 'Left Small Toe', 'Right Heel', 'Right Big Toe', 'Right Small Toe')

def draw_skeletons(image, result, people_locations, dims):
    annotated = image.copy()

    # COCO-17 skeleton connections
    skeleton = (
        (5, 6),
        (5, 7), (7, 9),
        (6, 8), (8, 10),
        (5, 11), (6, 12),
        (11, 12),
        (11, 13), (13, 15),
        (12, 14), (14, 16)
    )

    if result.keypoints is None:
        return annotated

    keypoints = result.keypoints.xy.cpu().numpy()
    box_coords = result.boxes.xywhn
    print(box_coords)

    for person in keypoints:
        # Draw skeleton connection
        for start, end in skeleton:
            x1, y1 = person[start]
            x2, y2 = person[end]

            cv2.line(
                annotated,
                (int(x1), int(y1)),
                (int(x2), int(y2)),
                (255, 0, 0),
                1
            )

        # Draw keypoints
        for x, y in person:
            cv2.circle(annotated, (int(x), int(y)), 2, (0, 255, 0), -1)
    print("\n\nFINDING ORDER...")
    people_order = []
    for i, (location_x, location_y) in enumerate(people_locations):
        cv2.putText(annotated, f'Person {i}', (int(location_x * dims[1]) - 20, int(location_y * dims[0]) - 20),
                cv2.FONT_HERSHEY_SIMPLEX, 0.3, (255, 255, 255), 1, cv2.LINE_AA)

        find_diff = lambda coords, people_coords: abs(coords[0] - people_coords[0]) + abs(coords[1] - people_coords[1])
        lowest_diff = (1, 1, 0)
        for i, box in enumerate(box_coords):
            if find_diff(box, (location_x, location_y)) < find_diff(lowest_diff, (location_x, location_y)):
                lowest_diff = *box, i
        people_order.append(lowest_diff[-1])

    print(f'Order = {people_order}')
    return annotated, people_order

def click_event(event, x, y, flags, params):
    if event == cv2.EVENT_LBUTTONDOWN or event == cv2.EVENT_RBUTTONDOWN:
        if params['status'] == 'done': return

        elif event == cv2.EVENT_RBUTTONDOWN:
            params['foot_kpts'][params['person']][params['i']] = (0.0, 0.0, 0.0)
            print(f"{kpt_strings[params['i']]} NOT PRESENT")

        elif event == cv2.EVENT_LBUTTONDOWN:
            # Mark the clicked location
            cv2.circle(params['img'], (x, y), 2, (0, 0, 255), -1)
            ankle_index = 15 if params['i'] < 3 else 16
            ankle_coords = params['results'][0].keypoints.xy[params['people_order'][params['person']]][ankle_index]
            cv2.line(params['img'],
                     (int(ankle_coords[0]), int(ankle_coords[1])),
                     (x, y), (0, 0, 255), 1)

            cv2.imshow("Image", params['img'])
            print("Visibility = ", end='')
            cv2.setMouseCallback("Image", lambda event, x, y, flags, params: None)
            visibility = chr(cv2.waitKey(0))
            cv2.setMouseCallback("Image", click_event, params)
            print(visibility)

            params['foot_kpts'][params['people_order'][params['person']]][params['i']] = (x / params['dims'][1], y / params['dims'][0], float(visibility))
        params['i'] += 1

        if params['i'] >= len(params['foot_kpts'][0]):
            params['i'] = 0
            params['person'] += 1

        if params['person'] >= params['n_people']:
            params['status'] = 'done'
            print("Image Landmarks Complete.\nPress 'Space' to move to the next image.\n\n")
            return

        print(f"\nClick: Person: {params['person']}, Keypoint: {kpt_strings[params['i']]}")

for image in os.listdir(images_path):
    if first_video and first_video != image:
        continue
    else:
        first_video = ""

    img = cv2.imread(os.path.join(images_path, image))
    results = model.predict(img)

    people_locations = []
    n_people = 0
    with open(f"{os.path.join(dataset_path, os.path.splitext(image)[0])}.txt", 'r') as f:
        for line in f:
            line = line.split()
            locations = (float(line[1]), float(line[2]))
            people_locations.append(locations)
            n_people += 1

    height, width = img.shape[:2]
    img, people_order = draw_skeletons(img, results[0], people_locations, (height, width))

    print("\nNEW IMAGE: ", image)
    print("# PEOPLE: ", n_people)
    cv2.imshow("Image", img)
    print("press any key when ready\n")
    ready = cv2.waitKey(0)

    foot_keypoints = {x: [() for _ in range(6)] for x in range(n_people)}

    data = {
        'img': img,
        'dims': (height, width),
        'foot_kpts': foot_keypoints,
        'i': i,
        'person': person,
        'n_people': n_people,
        'status': 'working',
        'results': results,
        'people_order': people_order
    }
    cv2.setMouseCallback("Image", click_event, data)
    print(f"Click: Person: {person}, Keypoint: {kpt_strings[i]}")
    while True:
        key = cv2.waitKey(0)
        if key == ord(" "):
            break

    with open(f"{os.path.join(dataset_path, os.path.splitext(image)[0])}.txt", 'r+') as f:
        lines = f.readlines()
        new_lines = []
        for i, line in enumerate(lines):
            new_lines.append(f"{line[:-1]} {' '.join(f'{x:.6f}' for pair in foot_keypoints[i] for x in pair)}\n")

        f.seek(0)
        f.truncate()
        f.writelines(new_lines)

    i = 0

    cv2.destroyAllWindows()