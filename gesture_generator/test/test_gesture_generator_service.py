"""gesture_generator_implementation: the GenerateGesture service, with a stand-in model."""

from typing import Iterator

import numpy as np
import pytest

import rclpy
from dec_interfaces.srv import GenerateGesture

from gesture_generator.gesture_generator_implementation import GestureGeneratorNode, resample


class StandInModel:
    """Returns a still person (rest pose) for any 16 kHz audio: 30 frames a second."""

    device = 'cpu'

    def __init__(self) -> None:
        self.seen = []

    def poses(self, audio: np.ndarray) -> np.ndarray:
        self.seen.append(len(audio))
        return np.zeros((max(1, int(len(audio) / 16000 * 30)), 165))


@pytest.fixture
def node() -> Iterator[GestureGeneratorNode]:
    rclpy.init()
    n = GestureGeneratorNode()
    n._model = StandInModel()
    n._home = {'LShoulderPitch': 1.7, 'RShoulderPitch': 1.7}
    yield n
    n.destroy_node()
    rclpy.shutdown()


def request(seconds: float, rate: int) -> GenerateGesture.Request:
    r = GenerateGesture.Request()
    r.audio = np.zeros(int(seconds * rate), dtype=np.float32).tolist()
    r.sample_rate = rate
    return r


def test_audio_in_pepper_motion_out(node: GestureGeneratorNode) -> None:
    response = node.generate_callback(request(2.0, 24000), GenerateGesture.Response())
    assert response.success and response.message == 'OK'
    assert response.fps == 30.0
    assert 'LShoulderPitch' in response.joint_names and 'HipPitch' in response.joint_names
    frames = len(response.angles) / len(response.joint_names)
    assert frames == int(frames) and frames >= 60            # at least the 2 s of speech
    assert node._model.seen == [32000]                       # resampled to 16 kHz first


def test_no_audio_is_refused(node: GestureGeneratorNode) -> None:
    response = node.generate_callback(request(0.0, 24000), GenerateGesture.Response())
    assert not response.success and response.message == 'no audio'


def test_no_model_is_a_failure_not_a_crash(node: GestureGeneratorNode) -> None:
    node._model = None
    response = node.generate_callback(request(1.0, 16000), GenerateGesture.Response())
    assert not response.success and 'not loaded' in response.message


def test_resample_keeps_the_duration() -> None:
    assert len(resample(np.zeros(24000), 24000)) == 16000
    assert len(resample(np.zeros(16000), 16000)) == 16000
