"""gesture_generator.py

Co-speech gestures made for the speech itself: the /gesture_generator/generate
service (dec_interfaces/GenerateGesture) takes a sentence's audio and returns
Pepper's arm motion for it, for text_to_speech's gesture_mode "generated".

A pretrained model, EMAGE (Liu et al., CVPR 2024; PantoMatrix, Apache-2.0,
weights haiyangliu0/emage_audio), moves a speaking person's body to the audio
alone; gesture_retarget puts the person's arms on Pepper's shoulder and
elbow joints, within their limits, from and back to the co-speech home pose.
The head is left to overt_attention. No training: the released weights only.

Runs in its own virtual environment (PyTorch; VENV_GESTURE_GENERATOR in
venv_map.sh), with the PantoMatrix code in that venv's folder (see the
README). On an RTX 4070 laptop GPU: about 0.2 s for a 3 s sentence, 0.3 s for
6 s, 0.7 to 1.2 GB of memory; on the CPU about 0.9 and 1.3 s.

Parameters:
    pantomatrix_dir (str, default: "~/ros2_ws/.venvs/gesture_generator/PantoMatrix")
    weights (str, default: "haiyangliu0/emage_audio"): Hugging Face model
    device (str, default: "cuda"): "cuda" (the CPU if there is none) or "cpu"
    gesture_config (str, default: "data/co_speech_gestures.yaml"): its home_pose
    amplitude (float, default: 1.0): the arms' motion about the home pose, scaled
    smoothing_frames (int, default: 5): frames averaged (30 fps)
    max_speed (float, default: 2.0): rad/s, no joint faster
    blend_s (float, default: 0.5): from and back to the home pose, s

Author: Yohannes Tadesse Haile
Affiliation: Carnegie Mellon University Africa
Email: yohatad123@gmail.com
Date: January 1, 2027
Version: v1.0

Copyright (C) 2027 Carnegie Mellon University Africa
This software is provided 'as-is' for research and educational purposes
within the DEC project.
"""

import os
import sys
import threading
import time

from ament_index_python.packages import get_package_share_directory
from dec_interfaces.srv import GenerateGesture
import numpy as np
import rclpy
from rclpy.node import Node
import yaml

from text_to_speech.gesture_retarget import FPS, retarget

MODEL_RATE = 16000       # EMAGE's audio rate


def resample(audio, rate, target=MODEL_RATE):
    """Audio at target Hz (polyphase, as librosa would)."""
    if rate == target:
        return np.asarray(audio, dtype=np.float32)
    from math import gcd
    from scipy.signal import resample_poly
    g = gcd(int(rate), target)
    return resample_poly(np.asarray(audio, dtype=np.float32), target // g,
                         int(rate) // g).astype(np.float32)


class Emage:
    """The pretrained EMAGE audio model: 16 kHz speech to SMPL-X poses at 30 fps."""

    def __init__(self, code_dir, weights, device):
        os.environ.setdefault('HF_HUB_DISABLE_XET', '1')   # xet stalls downloads
        sys.path.insert(0, os.path.expanduser(code_dir))
        import torch
        from models.emage_audio import (EmageAudioModel, EmageVAEConv, EmageVQModel,
                                        EmageVQVAEConv)
        self.torch = torch
        if device == 'cuda' and not torch.cuda.is_available():
            device = 'cpu'
        self.device = device
        parts = {name: EmageVQVAEConv.from_pretrained(weights, subfolder=f'emage_vq/{name}')
                 .to(device) for name in ('face', 'upper', 'lower', 'hands')}
        self.motion_vq = EmageVQModel(
            face_model=parts['face'], upper_model=parts['upper'], lower_model=parts['lower'],
            hands_model=parts['hands'],
            global_model=EmageVAEConv.from_pretrained(weights, subfolder='emage_vq/global')
            .to(device)).to(device).eval()
        self.model = EmageAudioModel.from_pretrained(weights).to(device).eval()

    def poses(self, audio):
        """(T, 165) SMPL-X axis-angle poses at 30 fps for 16 kHz mono speech."""
        torch, cfg = self.torch, self.model.cfg
        audio = torch.from_numpy(np.asarray(audio, dtype=np.float32)).to(self.device)[None]
        with torch.no_grad():
            latent = self.model.inference(audio, torch.zeros(1, 1).long().to(self.device),
                                          self.motion_vq, masked_motion=None, mask=None)

            def part(name, short):
                rec = latent[f'rec_{name}'] if getattr(cfg, 'l' + short) > 0 and \
                    getattr(cfg, 'c' + short) == 0 else None
                index = torch.max(torch.nn.functional.log_softmax(
                    latent[f'cls_{name}'], dim=2), dim=2)[1] \
                    if getattr(cfg, 'c' + short) > 0 else None
                return rec, index

            face, face_i = part('face', 'f')
            upper, upper_i = part('upper', 'u')
            hands, hands_i = part('hands', 'h')
            lower, lower_i = part('lower', 'l')
            out = self.motion_vq.decode(
                face_latent=face, upper_latent=upper, lower_latent=lower,
                hands_latent=hands, face_index=face_i, upper_index=upper_i,
                lower_index=lower_i, hands_index=hands_i, get_global_motion=True,
                ref_trans=torch.zeros(1, 3).to(self.device))
        poses = out['motion_axis_angle'].cpu().numpy()
        poses = poses.reshape(poses.shape[1], -1)
        return np.repeat(poses, FPS // cfg.pose_fps, axis=0)


class GestureGenerator(Node):
    """The /gesture_generator/generate service around the EMAGE model."""

    def __init__(self):
        super().__init__('gesture_generator')
        p = self.declare_parameter
        p('pantomatrix_dir', '~/ros2_ws/.venvs/gesture_generator/PantoMatrix')
        p('weights', 'haiyangliu0/emage_audio')
        p('device', 'cuda')
        p('gesture_config', 'data/co_speech_gestures.yaml')
        p('amplitude', 1.0)
        p('smoothing_frames', 5)
        p('max_speed', 2.0)
        p('blend_s', 0.5)
        get = self.get_parameter
        path = get('gesture_config').value
        if not os.path.isabs(path):
            path = os.path.join(get_package_share_directory('text_to_speech'), path)
        with open(path) as f:
            self.home = {str(k): float(v) for k, v in yaml.safe_load(f)['home_pose'].items()}
        started = time.monotonic()
        self.model = Emage(get('pantomatrix_dir').value, get('weights').value,
                           get('device').value)
        self.model.poses(np.zeros(MODEL_RATE, dtype=np.float32))    # warm-up
        self.lock = threading.Lock()
        self.create_service(GenerateGesture, '/gesture_generator/generate', self.generate)
        self.get_logger().info(
            f'gesture_generator: EMAGE ready on {self.model.device} in '
            f'{time.monotonic() - started:.1f} s; /gesture_generator/generate')

    def generate(self, request, response):
        """Audio in, Pepper's arm motion out."""
        started = time.monotonic()
        audio = np.asarray(request.audio, dtype=np.float32)
        if audio.size == 0 or request.sample_rate == 0:
            response.success, response.message = False, 'no audio'
            return response
        try:
            with self.lock:
                poses = self.model.poses(resample(audio, request.sample_rate))
            get = self.get_parameter
            names, angles = retarget(poses, amplitude=float(get('amplitude').value),
                                     window=int(get('smoothing_frames').value),
                                     max_speed=float(get('max_speed').value), home=self.home,
                                     blend_s=float(get('blend_s').value))
        except Exception as e:     # a bad input must not stop the service
            self.get_logger().error(f'gesture_generator: {e}')
            response.success, response.message = False, str(e)
            return response
        response.success, response.message = True, 'OK'
        response.joint_names = names
        response.fps = float(FPS)
        response.angles = angles.astype(np.float32).ravel().tolist()
        self.get_logger().info(
            f'gesture_generator: {audio.size / request.sample_rate:.1f} s of speech, '
            f'{len(angles) / FPS:.1f} s of motion in {time.monotonic() - started:.2f} s')
        return response


def main(args=None):
    rclpy.init(args=args)
    node = GestureGenerator()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
