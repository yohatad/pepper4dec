"""gesture_generator_application.py

ROS2 node making co-speech gestures from the speech audio.

The gesture_generator node serves text_to_speech's gesture_mode
"generated" and "hybrid": for each sentence text_to_speech sends the
synthesised audio, and the node returns Pepper's arm and hip motion for
it, made by a pretrained co-speech gesture model (EMAGE) and retargeted
onto Pepper's joints, to play from when the audio starts.

Services:
    /gesture_generator/generate   (dec_interfaces/srv/GenerateGesture)
        Server: a sentence's mono audio and its sample rate in; the joints
        moved, the frame rate and their angles frame by frame out
        (ShoulderPitch, ShoulderRoll, ElbowYaw, ElbowRoll per arm, and
        HipPitch, HipRoll). Offered while the node is active.

Parameters (declared as ROS2 parameters in the constructor;
overridable via gesture_generator_configuration.yaml at launch or
`ros2 param set` at runtime; read in on_configure(), the motion ones
per request):
    pantomatrix_dir      (str,   default: '~/ros2_ws/.venvs/gesture_generator/PantoMatrix')
        The PantoMatrix code (EMAGE's model classes).
    weights              (str,   default: 'haiyangliu0/emage_audio')
        Hugging Face model id of the released audio-only weights.
    device               (str,   default: 'cuda')
        'cuda' (the CPU when there is no GPU) or 'cpu'.
    gesture_config       (str,   default: 'data/co_speech_gestures.yaml')
        Its home_pose: where the motion starts and ends (relative paths are in
        text_to_speech's share, the file its co-speech gestures use).
    amplitude            (float, default: 0.4)
        The arms' motion about the home pose, scaled: a person's gestures
        are larger than Pepper's own.
    smoothing_frames     (int,   default: 9)
        The arms' frames averaged, at 30 fps.
    max_speed            (float, default: 1.2)
        rad/s, no arm joint faster.
    hip_smoothing_frames (int,   default: 31)
    hip_max_speed        (float, default: 0.25)
        The hips' sway, slower than the arms: the hip carries the upper body.
    blend_s              (float, default: 0.5)
        Seconds to come from and go back to the home pose.

Author:      Yohannes Tadesse Haile
Affiliation: Carnegie Mellon University Africa
Email:       dec-pepper-tour@andrew.cmu.edu
Date:        January 1, 2027
Version:     v1.0

Copyright (C) 2027 Carnegie Mellon University Africa
This software is provided 'as-is' for research and
educational purposes within the DEC project.
"""

# Standard library
from typing import List, Optional

# ROS2
import rclpy

# Local (relative)
from .gesture_generator_implementation import GestureGeneratorNode

SOFTWARE_VERSION = "v1.0"


def main(args: Optional[List[str]] = None) -> None:
    """Entry point for the gesture_generator ROS2 node.

    Initializes rclpy, instantiates the GestureGeneratorNode, and spins
    until shutdown. The node starts in the UNCONFIGURED lifecycle state;
    on_configure() loads the model and on_activate() offers the service,
    driven by a lifecycle manager or gesture_generator.launch.py's autostart.
    """
    rclpy.init(args=args)
    node = None
    try:
        node = GestureGeneratorNode()
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        if node is not None:
            node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
