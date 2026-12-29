
FEATURE_STRINGS = [

    # First 16 Values = Body Angles
    'RIGHT SHOULDER ANGLE',
    'LEFT SHOULDER ANGLE',
    'RIGHT ELBOW ANGLE',
    'LEFT ELBOW ANGLE',
    'RIGHT TIBIAL ANGLE',
    'LEFT TIBIAL ANGLE',
    'RIGHT HIP ADDUCTION ANGLE',
    'LEFT HIP ADDUCTION ANGLE',
    'RIGHT HIP INTERNAL ROTATION ANGLE',
    'LEFT HIP INTERNAL ROTATION ANGLE',
    'RIGHT CONTRALATERAL PELVIS DROP ANGLE',
    'LEFT CONTRALATERAL PELVIS DROP ANGLE',
    'RIGHT FOOT SUPINATION ANGLE',
    'LEFT FOOT SUPINATION ANGLE',

    # Next 16 Values = Body Angle Velocities
    'RIGHT SHOULDER ANGLE VELOCITY',
    'LEFT SHOULDER ANGLE VELOCITY',
    'RIGHT ELBOW ANGLE VELOCITY',
    'LEFT ELBOW ANGLE VELOCITY',
    'RIGHT TIBIAL ANGLE VELOCITY',
    'LEFT TIBIAL ANGLE VELOCITY',
    'RIGHT HIP ADDUCTION ANGLE VELOCITY',
    'LEFT HIP ADDUCTION ANGLE VELOCITY',
    'RIGHT HIP INTERNAL ROTATION ANGLE VELOCITY',
    'LEFT HIP INTERNAL ROTATION ANGLE VELOCITY',
    'RIGHT CONTRALATERAL PELVIS DROP ANGLE VELOCITY',
    'LEFT CONTRALATERAL PELVIS DROP ANGLE VELOCITY',
    'RIGHT FOOT SUPINATION ANGLE VELOCITY',
    'LEFT FOOT SUPINATION ANGLE VELOCITY',

    # Final 30 = mediapipe landmark coordinates
    'NOSE X',
    'NOSE Y',
    'LEFT SHOULDER X',
    'LEFT SHOULDER Y',
    'RIGHT SHOULDER X',
    'RIGHT SHOULDER Y',
    'LEFT ELBOW X',
    'LEFT ELBOW Y',
    'RIGHT ELBOW X',
    'RIGHT ELBOW Y',
    'LEFT WRIST X',
    'LEFT WRIST Y',
    'RIGHT WRIST X',
    'RIGHT WRIST Y',
    'LEFT HIP X',
    'LEFT HIP Y',
    'RIGHT HIP X',
    'RIGHT HIP Y',
    'LEFT KNEE X',
    'LEFT KNEE Y',
    'RIGHT KNEE X',
    'RIGHT KNEE Y',
    'LEFT ANKLE X',
    'LEFT ANKLE Y',
    'RIGHT ANKLE X',
    'RIGHT ANKLE Y',
    'LEFT FOOT X',
    'LEFT FOOT Y',
    'RIGHT FOOT X',
    'RIGHT FOOT Y',
]

COORDINATE_PAIRS = {
    # First 14: Body angles
    0:  (4, 5),    # Right Shoulder Angle
    1:  (2, 3),    # Left Shoulder Angle
    2:  (8, 9),    # Right Elbow Angle
    3:  (6, 7),    # Left Elbow Angle
    4:  (24, 25),  # Right Tibial Angle
    5:  (22, 23),  # Left Tibial Angle
    6:  (16, 17),  # Right Hip Adduction Angle
    7:  (14, 15),  # Left Hip Adduction Angle
    8:  (16, 17),  # Right Hip Internal Rotation Angle
    9:  (14, 15),  # Left Hip Internal Rotation Angle
    10: (16, 17),  # Right Contralateral Pelvis Drop Angle
    11: (14, 15),  # Left Contralateral Pelvis Drop Angle
    12: (28, 29),  # Right Foot Supination Angle
    13: (26, 27),  # Left Foot Supination Angle

    # Next 14: Body angle velocities
    14: (4, 5),    # Right Shoulder Angle Velocity
    15: (2, 3),    # Left Shoulder Angle Velocity
    16: (8, 9),    # Right Elbow Angle Velocity
    17: (6, 7),    # Left Elbow Angle Velocity
    18: (24, 25),  # Right Tibial Angle Velocity
    19: (22, 23),  # Left Tibial Angle Velocity
    20: (16, 17),  # Right Hip Adduction Angle Velocity
    21: (14, 15),  # Left Hip Adduction Angle Velocity
    22: (16, 17),  # Right Hip Internal Rotation Angle Velocity
    23: (14, 15),  # Left Hip Internal Rotation Angle Velocity
    24: (16, 17),  # Right Contralateral Pelvis Drop Angle Velocity
    25: (14, 15),  # Left Contralateral Pelvis Drop Angle Velocity
    26: (28, 29),  # Right Foot Supination Angle Velocity
    27: (26, 27),  # Left Foot Supination Angle Velocity

    # Final 30: MediaPipe landmark coordinates
    28: (0, 1),    # Nose X
    29: (0, 1),    # Nose Y
    30: (2, 3),    # Left Shoulder X
    31: (2, 3),    # Left Shoulder Y
    32: (4, 5),    # Right Shoulder X
    33: (4, 5),    # Right Shoulder Y
    34: (6, 7),    # Left Elbow X
    35: (6, 7),    # Left Elbow Y
    36: (8, 9),    # Right Elbow X
    37: (8, 9),    # Right Elbow Y
    38: (10, 11),  # Left Wrist X
    39: (10, 11),  # Left Wrist Y
    40: (12, 13),  # Right Wrist X
    41: (12, 13),  # Right Wrist Y
    42: (14, 15),  # Left Hip X
    43: (14, 15),  # Left Hip Y
    44: (16, 17),  # Right Hip X
    45: (16, 17),  # Right Hip Y
    46: (18, 19),  # Left Knee X
    47: (18, 19),  # Left Knee Y
    48: (20, 21),  # Right Knee X
    49: (20, 21),  # Right Knee Y
    50: (22, 23),  # Left Ankle X
    51: (22, 23),  # Left Ankle Y
    52: (24, 25),  # Right Ankle X
    53: (24, 25),  # Right Ankle Y
    54: (26, 27),  # Left Foot X
    55: (26, 27),  # Left Foot Y
    56: (28, 29),  # Right Foot X
    57: (28, 29),  # Right Foot Y
}

running_phase_strings = [
        "rgc",
        "rp",
        "rf",
        "lgc",
        "lp",
        "lf"
    ]

R_SHOULDER_ANGLE = 0
L_SHOULDER_ANGLE = 1
R_ELBOW_ANGLE    = 2
L_ELBOW_ANGLE    = 3
R_TIBIAL_ANGLE   = 4
L_TIBIAL_ANGLE   = 5
R_HIP_ADDUCTION_ANGLE = 6
L_HIP_ADDUCTION_ANGLE = 7
R_INT_HIP_ROT_ANGLE   = 8
L_INT_HIP_ROT_ANGLE   = 9
R_CONTR_PELVIS_DROP_ANGLE = 10
L_CONTR_PELVIS_DROP_ANGLE = 11
R_SUPINATION_ANGLE        = 12
L_SUPINATION_ANGLE        = 13

R_SHOULDER_ANGLE_VEL = 14
L_SHOULDER_ANGLE_VEL = 15
R_ELBOW_ANGLE_VEL    = 16
L_ELBOW_ANGLE_VEL    = 17
R_TIBIAL_ANGLE_VEL   = 18
L_TIBIAL_ANGLE_VEL   = 19
R_HIP_ADDUCTION_ANGLE_VEL = 20
L_HIP_ADDUCTION_ANGLE_VEL = 21
R_INT_HIP_ROT_ANGLE_VEL   = 22
L_INT_HIP_ROT_ANGLE_VEL   = 23
R_CONTR_PELVIS_DROP_ANGLE_VEL = 24
L_CONTR_PELVIS_DROP_ANGLE_VEL = 25
R_SUPINATION_ANGLE_VEL        = 26
L_SUPINATION_ANGLE_VEL        = 27

NOSE_X       = 28
NOSE_Y       = 29
L_SHOULDER_X = 30
L_SHOULDER_Y = 31
R_SHOULDER_X = 32
R_SHOULDER_Y = 33
L_ELBOW_X    = 34
L_ELBOW_Y    = 35
R_ELBOW_X    = 36
R_ELBOW_Y    = 37
L_WRIST_X    = 38
L_WRIST_Y    = 39
R_WRIST_X    = 40
R_WRIST_Y    = 41
L_HIP_X      = 42
L_HIP_Y      = 43
R_HIP_X      = 44
R_HIP_Y      = 45
L_KNEE_X     = 46
L_KNEE_Y     = 47
R_KNEE_X     = 48
R_KNEE_Y     = 49
L_ANKLE_X    = 50
L_ANKLE_Y    = 51
R_ANKLE_X    = 52
R_ANKLE_Y    = 53
L_FOOT_X     = 54
L_FOOT_Y     = 55
R_FOOT_X     = 56
R_FOOT_Y     = 57