from dataclasses import dataclass

@dataclass
class Action:
    engine: str
    phase_names: list[str]
    phases: list
    phase_stats = {}

empty = (None, None, None, None)

angle_averages_table = {
    # First 16 Values = Body Angles
    "": ("LEFT", "AVERAGE", "RIGHT", "DIFFERENCE"),
    'STANCE-SIDE SHOULDER ANGLE': (0, 0, 0, 0),
    'SWING-SIDE SHOULDER ANGLE': (0, 0, 0, 0),
    'STANCE-SIDE ELBOW ANGLE': (0, 0, 0, 0),
    'SWING-SIDE ELBOW ANGLE': (0, 0, 0, 0),
    'STANCE-SIDE HIP ANGLE': (0, 0, 0, 0),
    'SWING-SIDE HIP ANGLE': (0, 0, 0, 0),
    'STANCE-SIDE KNEE ANGLE': (0, 0, 0, 0),
    'SWING-SIDE KNEE ANGLE': (0, 0, 0, 0),
    'STANCE-SIDE ANKLE ANGLE': (0, 0, 0, 0),
    'SWING-SIDE ANKLE ANGLE': (0, 0, 0, 0),
    'STANCE-SIDE TIBIAL ANGLE': (0, 0, 0, 0),
    'SWING-SIDE TIBIAL ANGLE': (0, 0, 0, 0),
    'STANCE-SIDE FOOT INCLINATION ANGLE': (0, 0, 0, 0),
    'SWING-SIDE FOOT INCLINATION ANGLE': (0, 0, 0, 0),
    'STANCE-SIDE FORWARD LEAN ANGLE': (0, 0, 0, 0),
    'SWING-SIDE FORWARD LEAN ANGLE': (0, 0, 0, 0),

    # Next 16 Values = Body Angle Velocities
    'STANCE-SIDE SHOULDER ANGLE VELOCITY': (0, 0, 0, 0),
    'SWING-SIDE SHOULDER ANGLE VELOCITY': (0, 0, 0, 0),
    'STANCE-SIDE ELBOW ANGLE VELOCITY': (0, 0, 0, 0),
    'SWING-SIDE ELBOW ANGLE VELOCITY': (0, 0, 0, 0),
    'STANCE-SIDE HIP ANGLE VELOCITY': (0, 0, 0, 0),
    'SWING-SIDE HIP ANGLE VELOCITY': (0, 0, 0, 0),
    'STANCE-SIDE KNEE ANGLE VELOCITY': (0, 0, 0, 0),
    'SWING-SIDE KNEE ANGLE VELOCITY': (0, 0, 0, 0),
    'STANCE-SIDE ANKLE ANGLE VELOCITY': (0, 0, 0, 0),
    'SWING-SIDE ANKLE ANGLE VELOCITY': (0, 0, 0, 0),
    'STANCE-SIDE TIBIAL ANGLE VELOCITY': (0, 0, 0, 0),
    'SWING-SIDE TIBIAL ANGLE VELOCITY': (0, 0, 0, 0),
    'STANCE-SIDE FOOT INCLINATION ANGLE VELOCITY': (0, 0, 0, 0),
    'SWING-SIDE FOOT INCLINATION ANGLE VELOCITY': (0, 0, 0, 0),
    'STANCE-SIDE FORWARD LEAN ANGLE VELO': (0, 0, 0, 0),
    'SWING-SIDE FORWARD LEAN ANGLE VELO': (0, 0, 0, 0),
}

summary_data = {
    "": ('Right', 'All', 'Left', 'Optimal'),

    "General Parameters": empty,
    "Cadence": empty,
    "Vertical Oscillation": empty,
    "GCT": empty,
    "    ": empty,

    "Initial Contact Phase": empty,
    "Foot Inclination Angle at IC": empty,
    "Tibial Inclination Angle at IC": empty,
    "Distance Heelstrike to COM at IC": empty,
    "Knee Flexion Angle at IC": empty,
    "Hip Separation Angle at IC": empty,
    " ": empty,

    "Midstance Phase": empty,
    "Ant Pelvic Tilt": empty,
    "Pelvis Rotation": empty,
    "Ankle Dorsiflex at Midstance": empty,
    "Foot Pronation at Midstance": empty,
    "Peak hip adduction angle": empty,
    "Peak hip Internal rotation angle": empty,
    "Contralateral Pelvic drop": empty,
    "Forward lean angle": empty,
    "Knee Window": empty,
    "Knee flexion angle at midstance": empty,
    "  ": empty,

    "Terminal Stance": empty,
    "Hip extension": empty,
    "Ankle supination": empty,
    "   ": empty,

    "Swing Phase": empty,
    "Hip Flexion": empty,
}
