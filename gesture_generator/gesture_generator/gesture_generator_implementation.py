"""gesture_generator_implementation.py

Co-speech gestures made from the speech: the gesture_generator node.

A pretrained model, EMAGE (Liu et al., CVPR 2024; PantoMatrix, Apache-2.0,
weights haiyangliu0/emage_audio), moves a speaking person's body to a
sentence's audio alone; gesture_generator_utilities puts the person's arms
and torso sway on Pepper's shoulder, elbow and hip joints, within their
limits, from and back to the co-speech home pose. The head is left to
overt_attention. The released weights are used as they are.

The model needs PyTorch and the PantoMatrix code, so the node runs in its
own virtual environment (VENV_GESTURE_GENERATOR in venv_map.sh); the
package README says how to set it up. The co-speech home pose comes from
text_to_speech's data/co_speech_gestures.yaml, shared with its gestures.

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
from math import gcd
import os
import sys
import threading
import time
from typing import Any, Dict, Optional, Tuple

# Third-party
import numpy as np
from scipy.signal import resample_poly
import yaml

# ROS2
from ament_index_python.packages import get_package_share_directory
from dec_interfaces.srv import GenerateGesture
from rclpy.lifecycle import LifecycleNode, State, TransitionCallbackReturn

# Local (relative)
from .gesture_generator_utilities import FPS, retarget

MODEL_RATE = 16000       # Hz, EMAGE's audio rate


def resample(audio: np.ndarray, rate: int, target: int = MODEL_RATE) -> np.ndarray:
    """Return mono audio at rate Hz resampled to target Hz (polyphase, as librosa would)."""
    audio = np.asarray(audio, dtype=np.float32)
    if int(rate) == target:
        return audio
    g = gcd(int(rate), target)
    return resample_poly(audio, target // g, int(rate) // g).astype(np.float32)


class Emage:
    """The pretrained EMAGE audio model: 16 kHz speech to SMPL-X poses at 30 fps.

    Attributes:
        device (str): 'cuda', or 'cpu' when there is no GPU.
        model: EmageAudioModel, the audio to motion-code network.
        motion_vq: EmageVQModel, the body part decoders.
    """

    def __init__(self, code_dir: str, weights: str, device: str) -> None:
        """Load the weights (downloaded once into the Hugging Face cache).

        Args:
            code_dir (str): The PantoMatrix checkout holding models/emage_audio.
            weights (str): Hugging Face model id.
            device (str): 'cuda' or 'cpu'.
        """
        os.environ.setdefault('HF_HUB_DISABLE_XET', '1')   # xet stalls downloads
        code_dir = os.path.expanduser(code_dir)
        if code_dir not in sys.path:     # once, not on every configure
            sys.path.insert(0, code_dir)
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

    def poses(self, audio: np.ndarray) -> np.ndarray:
        """Return (T, 165) SMPL-X axis-angle poses at 30 fps for 16 kHz mono speech."""
        torch, cfg = self.torch, self.model.cfg
        audio = torch.from_numpy(np.asarray(audio, dtype=np.float32)).to(self.device)[None]
        with torch.no_grad():
            latent = self.model.inference(audio, torch.zeros(1, 1).long().to(self.device),
                                          self.motion_vq, masked_motion=None, mask=None)

            def part(name: str, short: str) -> Tuple[Any, Any]:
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

    def release(self) -> None:
        """Free the model and its GPU memory."""
        self.model = self.motion_vq = None
        if self.device == 'cuda':
            self.torch.cuda.empty_cache()


class GestureGeneratorNode(LifecycleNode):
    """ROS2 lifecycle node serving /gesture_generator/generate around the EMAGE model.

    Attributes:
        _model (Emage): The loaded model (from on_configure to on_cleanup).
        _home (dict): Pepper's co-speech home pose, joint name to angle in rad.
        _service: The /gesture_generator/generate service (while active).
        _lock (threading.Lock): One generation at a time on the model.
    """

    def __init__(self) -> None:
        """Declare parameters only; the model is loaded in on_configure()."""
        super().__init__('gesture_generator')
        self.declare_parameter('pantomatrix_dir', '~/ros2_ws/.venvs/gesture_generator/PantoMatrix')
        self.declare_parameter('weights', 'haiyangliu0/emage_audio')
        self.declare_parameter('device', 'cuda')
        self.declare_parameter('gesture_config', 'data/co_speech_gestures.yaml')
        self.declare_parameter('amplitude', 0.4)
        self.declare_parameter('smoothing_frames', 9)
        self.declare_parameter('max_speed', 1.2)
        self.declare_parameter('hip_smoothing_frames', 31)
        self.declare_parameter('hip_max_speed', 0.25)
        self.declare_parameter('blend_s', 0.5)
        self._model: Optional[Emage] = None
        self._home: Dict[str, float] = {}
        self._service = None
        self._lock = threading.Lock()

    def on_configure(self, state: State) -> TransitionCallbackReturn:
        """Read the home pose and load the model (about 15 s, downloads it the first time).

        Args:
            state (rclpy.lifecycle.State): The prior lifecycle state.
        """
        path = self.get_parameter('gesture_config').value
        if not os.path.isabs(path):     # text_to_speech's, shared with its gestures
            path = os.path.join(get_package_share_directory('text_to_speech'), path)
        try:
            with open(path) as f:
                self._home = {str(k): float(v)
                              for k, v in yaml.safe_load(f)['home_pose'].items()}
            started = time.monotonic()
            self._model = Emage(self.get_parameter('pantomatrix_dir').value,
                                self.get_parameter('weights').value,
                                self.get_parameter('device').value)
            self._model.poses(np.zeros(MODEL_RATE, dtype=np.float32))    # warm-up
        except Exception as e:     # a missing model or venv must not crash the system
            self.get_logger().error(f'gesture_generator: cannot load EMAGE: {e}')
            return TransitionCallbackReturn.FAILURE
        self.get_logger().info(
            f'gesture_generator: EMAGE loaded on {self._model.device} in '
            f'{time.monotonic() - started:.1f} s')
        return TransitionCallbackReturn.SUCCESS

    def on_activate(self, state: State) -> TransitionCallbackReturn:
        """Offer /gesture_generator/generate.

        Args:
            state (rclpy.lifecycle.State): The prior lifecycle state.
        """
        self._service = self.create_service(GenerateGesture, '/gesture_generator/generate',
                                            self.generate_callback)
        self.get_logger().info('gesture_generator: /gesture_generator/generate ready')
        return super().on_activate(state)

    def on_deactivate(self, state: State) -> TransitionCallbackReturn:
        """Withdraw the service; the model stays loaded.

        Args:
            state (rclpy.lifecycle.State): The prior lifecycle state.
        """
        if self._service is not None:
            self.destroy_service(self._service)
            self._service = None
        return super().on_deactivate(state)

    def on_cleanup(self, state: State) -> TransitionCallbackReturn:
        """Release the model and its GPU memory.

        Args:
            state (rclpy.lifecycle.State): The prior lifecycle state.
        """
        with self._lock:
            if self._model is not None:
                self._model.release()
                self._model = None
        return TransitionCallbackReturn.SUCCESS

    def on_shutdown(self, state: State) -> TransitionCallbackReturn:
        """Release everything on the way out.

        Args:
            state (rclpy.lifecycle.State): The prior lifecycle state.
        """
        self.on_deactivate(state)
        return self.on_cleanup(state)

    def generate_callback(self, request: GenerateGesture.Request,
                          response: GenerateGesture.Response) -> GenerateGesture.Response:
        """Turn a sentence's audio into Pepper's arm and hip motion for it.

        Args:
            request (dec_interfaces/srv/GenerateGesture.Request): Mono audio and its rate.
            response (dec_interfaces/srv/GenerateGesture.Response): Filled in and returned.
        """
        started = time.monotonic()
        audio = np.asarray(request.audio, dtype=np.float32)
        if audio.size == 0 or request.sample_rate == 0:
            response.success, response.message = False, 'no audio'
            return response
        try:
            with self._lock:
                if self._model is None:
                    raise RuntimeError('the model is not loaded')
                poses = self._model.poses(resample(audio, request.sample_rate))
            get = self.get_parameter
            names, angles = retarget(
                poses, amplitude=float(get('amplitude').value),
                window=int(get('smoothing_frames').value),
                max_speed=float(get('max_speed').value), home=self._home,
                blend_s=float(get('blend_s').value),
                hip_window=int(get('hip_smoothing_frames').value),
                hip_max_speed=float(get('hip_max_speed').value))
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
