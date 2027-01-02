<div align="center">
<h1>Gesture Generator</h1>
</div>

Co-speech gestures made from the speech itself. For each sentence,
text_to_speech (`gesture_mode: generated` or `hybrid`) sends the synthesised audio
to `/gesture_generator/generate`; this node returns Pepper's arm and hip motion
for it, to play from when the audio starts.

- **Model:** EMAGE (Liu et al., CVPR 2024), the released audio-only weights
  (`haiyangliu0/emage_audio`, Apache-2.0), used as they are. It moves a speaking
  person's whole body to the audio.
- **Retargeting** (`gesture_generator_utilities.py`): the person's upper-arm and
  forearm directions give Pepper's ShoulderPitch, ShoulderRoll, ElbowYaw and
  ElbowRoll; the torso's sway gives HipPitch and HipRoll. Kept in Pepper's joint
  limits, smoothed, speed-limited, scaled to the size of Pepper's own gestures,
  from and back to the co-speech home pose (text_to_speech's
  `data/co_speech_gestures.yaml`). The head is left to overt_attention.

## Setup

The node runs in its own virtual environment (`VENV_GESTURE_GENERATOR` in
`~/ros2_ws/.venvs/venv_map.sh`), with the PantoMatrix code inside it. It needs
about 1.2 GB of GPU memory (it also runs on the CPU, slower). The weights
download on the first start.

```bash
python3.10 -m venv ~/ros2_ws/.venvs/gesture_generator
cd ~/ros2_ws/.venvs/gesture_generator
git clone https://github.com/PantoMatrix/PantoMatrix.git   # tested at c46b17d
bin/pip install "setuptools<70" "numpy<1.24" torch==2.5.1 torchaudio==2.5.1 torchvision==0.20.1 \
    --index-url https://download.pytorch.org/whl/cu121 --extra-index-url https://pypi.org/simple
bin/pip install "numpy<1.24" "setuptools<70" torch==2.5.1 librosa==0.9.2 soundfile scipy \
    scikit-learn tqdm pyyaml transformers==4.46.3 huggingface_hub "accelerate<1.3" einops timm \
    omegaconf smplx==0.1.28
echo 'VENV_GESTURE_GENERATOR="$HOME/ros2_ws/.venvs/gesture_generator/bin/python3"' \
    >> ~/ros2_ws/.venvs/venv_map.sh

cd ~/ros2_ws && colcon build --symlink-install --packages-select gesture_generator
```

Keep the pins: a newer torch pulled in by another package brings CUDA 13
libraries, which Pepper's laptop and the 550 driver cannot run.

## Running

```bash
ros2 launch gesture_generator gesture_generator.launch.py      # ~15 s to load the model
ros2 param set /text_to_speech gesture_mode generated           # or hybrid
```

`gesture_generator.launch.py` configures and activates the lifecycle node itself
(`autostart:=false` when a lifecycle manager does it). Settings:
`config/gesture_generator_configuration.yaml`; every parameter, and the service,
are documented in `gesture_generator/gesture_generator_application.py`.

## ROS interface

| Service | Type | |
|---|---|---|
| `/gesture_generator/generate` | `dec_interfaces/srv/GenerateGesture` | a sentence's mono audio and rate in; joint names, fps and angles (frame by frame) out |

## Package structure

```
gesture_generator/
├── config/gesture_generator_configuration.yaml
├── launch/gesture_generator.launch.py
├── scripts/gesture_generator                  # venv launcher for ros2 run / launch
├── gesture_generator/
│   ├── gesture_generator_application.py       # entry point, interface documentation
│   ├── gesture_generator_implementation.py    # lifecycle node, EMAGE
│   └── gesture_generator_utilities.py         # retargeting onto Pepper's joints
├── test/                                       # retargeting and service tests, lint
├── package.xml
├── setup.py
└── setup.cfg
```

## Testing

```bash
colcon test --packages-select gesture_generator && colcon test-result --verbose
```

The tests need no GPU and no PyTorch: the service test uses a stand-in model.
