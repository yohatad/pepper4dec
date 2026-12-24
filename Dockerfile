# syntax=docker/dockerfile:1.7
# =============================================================================
# Pepper4DEC Docker Image
# Digital Experience Center - Autonomous Pepper Robot Tour System
# =============================================================================
#
# The dec_system nodes CANNOT share one Python environment: speech_event needs
# numpy 2.2.6 while conversation_manager needs numpy 1.24.4, and each pulls a
# different torch/CUDA build. Each node therefore gets its own venv, built in
# its own stage from a lockfile, and they are assembled into the final image.
#
# The venvs land at $HOME/ros2_ws/.venvs -- the same layout as the host -- so
# the */scripts/ launchers, which source
# "$HOME/ros2_ws/.venvs/venv_map.sh", work unchanged in both places.
#
# Usage:
#   docker compose build && docker compose up
#   docker build -t pepper4dec:latest .            # full image
#   docker build --target venv-sound -t x .        # single-venv slim image
# =============================================================================

ARG ROS_DISTRO=humble
ARG PYTHON_VERSION=3.10
ARG WS=/home/pepper/ros2_ws

# -----------------------------------------------------------------------------
# base - system deps shared by every stage
# -----------------------------------------------------------------------------
FROM ros:humble-perception-jammy AS base

ARG WS
ENV DEBIAN_FRONTEND=noninteractive \
    ROS_DISTRO=humble \
    LANG=C.UTF-8 \
    LC_ALL=C.UTF-8 \
    # The torch/CUDA wheels are 300-800MB each and the connection drops
    # mid-stream often enough to fail a build. --retries only covers
    # establishing a connection, so it does NOT help with a truncated
    # response (IncompleteRead); --resume-retries is what resumes a partial
    # download. Set as env vars so all three venv stages inherit them;
    # the venv's bundled older pip ignores names it does not recognise.
    PIP_RESUME_RETRIES=5 \
    PIP_RETRIES=10 \
    PIP_DEFAULT_TIMEOUT=60

RUN apt-get update && apt-get install -y --no-install-recommends \
      build-essential cmake git wget curl vim tmux htop \
      python3-colcon-common-extensions python3-vcstool python3-rosdep python3-pip \
      python3-dev python3-venv python3-setuptools \
      ros-humble-nav2-bringup ros-humble-nav2-map-server ros-humble-nav2-amcl \
      ros-humble-nav2-controller ros-humble-nav2-planner ros-humble-nav2-behaviors \
      ros-humble-nav2-bt-navigator ros-humble-nav2-lifecycle-manager \
      ros-humble-nav2-costmap-2d ros-humble-nav2-msgs \
      ros-humble-spatio-temporal-voxel-layer \
      ros-humble-slam-toolbox ros-humble-realsense2-camera \
      ros-humble-message-filters ros-humble-cv-bridge ros-humble-image-transport \
      ros-humble-geometry-msgs ros-humble-sensor-msgs ros-humble-std-msgs \
      ros-humble-std-srvs ros-humble-robot-state-publisher \
      ros-humble-joint-state-publisher \
      ros-humble-naoqi-libqi ros-humble-naoqi-libqicore \
      ros-humble-pepper-meshes ros-humble-nao-meshes \
      libyaml-cpp-dev libopencv-dev libomp-dev libeigen3-dev libboost-all-dev \
      libgl1-mesa-glx libglib2.0-0 libudev-dev libusb-1.0-0 \
      libportaudio2 libsndfile1 espeak-ng \
    && rm -rf /var/lib/apt/lists/*

# Create the user early: the launcher scripts resolve venvs via $HOME, so the
# venv paths baked in below must match the runtime user's home.
RUN useradd -m -s /bin/bash pepper && mkdir -p ${WS} && chown -R pepper:pepper /home/pepper

# -----------------------------------------------------------------------------
# venv stages - one per node, built in parallel, each from its own lockfile.
# Locks were frozen from the known-good host venvs; the per-package
# requirements.txt files are NOT used (they under-specify torch and list two
# conflicting onnxruntime distributions).
#
# The three stages share one pip cache with sharing=shared. sharing=locked
# made them take turns -- a cold build ran ~32 + 28 + 43 min one after another
# instead of side by side. pip writes its cache entries atomically, so
# concurrent installs are safe, and one cache lets sound and conversation reuse
# the wheels they have in common (nvidia-cudnn-cu12 alone is 707 MB).
# -----------------------------------------------------------------------------
FROM base AS venv-sound
ARG WS

# PyAudio publishes no wheel, so pip compiles it and needs portaudio.h.
# base carries only libportaudio2, the runtime library. Kept in this stage
# rather than base so it does not invalidate the workspace build cache; the
# compiled _portaudio.so links against libportaudio2, which base already has,
# so the headers are not needed in the final image.
RUN apt-get update && apt-get install -y --no-install-recommends \
      portaudio19-dev \
    && rm -rf /var/lib/apt/lists/*

COPY docker/requirements/sound.lock.txt /tmp/
# torch 2.9.1+cu126 / torchvision 0.24.1+cu126 are not on PyPI.
RUN --mount=type=cache,target=/root/.cache/pip,sharing=shared \
    python3 -m venv ${WS}/.venvs/sound && \
    ${WS}/.venvs/sound/bin/pip install --upgrade pip setuptools wheel && \
    ${WS}/.venvs/sound/bin/pip install \
      --extra-index-url https://download.pytorch.org/whl/cu126 \
      -r /tmp/sound.lock.txt

FROM base AS venv-conversation
ARG WS
COPY docker/requirements/conversation.lock.txt /tmp/
RUN --mount=type=cache,target=/root/.cache/pip,sharing=shared \
    python3 -m venv ${WS}/.venvs/conversation && \
    ${WS}/.venvs/conversation/bin/pip install --upgrade pip setuptools wheel && \
    ${WS}/.venvs/conversation/bin/pip install -r /tmp/conversation.lock.txt

FROM base AS venv-tts
ARG WS
COPY docker/requirements/tts.lock.txt /tmp/
RUN --mount=type=cache,target=/root/.cache/pip,sharing=shared \
    python3 -m venv ${WS}/.venvs/tts_virtual_env && \
    ${WS}/.venvs/tts_virtual_env/bin/pip install --upgrade pip setuptools wheel && \
    ${WS}/.venvs/tts_virtual_env/bin/pip install -r /tmp/tts.lock.txt

# -----------------------------------------------------------------------------
# workspace - clone third-party sources and colcon build.
# Runs in parallel with the venv stages; pepper4dec itself is COPYed from the
# build context (not cloned) so the image matches the checked-out branch.
# -----------------------------------------------------------------------------
FROM base AS workspace
ARG WS
WORKDIR ${WS}

# GPU build of ONNX Runtime for face_detection and person_detection. ROS's
# onnxruntime_vendor (installed by rosdep) is CPU-only; dec_common's
# dec_find_onnxruntime() prefers this release in ${WS}/.deps and gives the
# nodes an RPATH to the CUDA 12 / cuDNN 9 libraries in the sound venv, which
# the runtime stage copies in. Without a GPU the nodes fall back to the CPU.
# Its own layer before the sources, so source changes do not re-download it.
COPY scripts/install_onnxruntime_gpu.sh /tmp/
RUN /tmp/install_onnxruntime_gpu.sh ${WS}/.deps && rm /tmp/install_onnxruntime_gpu.sh

# ONNX models from huggingface.co/cssr4africa/dec_models (SHA-256 checked).
# .dockerignore keeps the host's models/ out of the build context, so they
# are fetched here, into /tmp/models/<package>/models, and copied into the
# sources below; colcon then installs them to share/<package>/models. Also a
# layer of its own, ahead of the sources.
COPY scripts/fetch_models.sh /tmp/models/scripts/
RUN /tmp/models/scripts/fetch_models.sh

# naoqi_libqi / naoqi_libqicore / nao_meshes / pepper_meshes are NOT
# cloned/built from source here -- they come from the pinned
# ros-humble-naoqi-libqi / ros-humble-naoqi-libqicore / ros-humble-nao-meshes /
# ros-humble-pepper-meshes apt packages installed in the `base` stage above.
# These are stable/data packages that don't change per-project, so tracking
# an upstream git ref and recompiling them on every build was pure waste.
#
# BehaviorTree.CPP is not cloned either: rosdep installs
# ros-humble-behaviortree-cpp. It used to be source-built because the 4.9.1
# apt package installed its library under lib/x86_64-linux-gnu/ while its own
# CMake config looked in lib/, so find_package(behaviortree_cpp) failed for
# BehaviorTree.ROS2. 4.10.0 installs to lib/ (checked with dpkg -c), and
# BehaviorTree.ROS2 plus behavior_controller build and pass their tests on it.
#
# The sources are fetched with ADD <git url>#<branch>, not RUN git clone. A
# RUN line's cache key is its text, so a clone layer was reused even after its
# branch moved, and only --no-cache picked up new commits (rebuilding the
# multi-GB venvs too). ADD resolves the branch to its commit on every build and
# re-fetches only when that commit changed; submodules come along.
ADD https://github.com/yohatad/naoqi_driver2.git#master src/naoqi_driver2
ADD https://github.com/yohatad/FAST_LIO_ROS2.git#ros2 src/fast_lio
ADD https://github.com/yohatad/point_lio_ros2.git#main src/point_lio
ADD https://github.com/yohatad/fastlio_lc_pgo.git#main src/fastlio_lc_pgo
ADD https://github.com/yohatad/l2lidar_node.git#main src/l2lidar_node
ADD https://github.com/yohatad/BehaviorTree.ROS2.git#pepper4dec src/BehaviorTree.ROS2

# BehaviorTree.ROS2 is cloned from a fork: its pepper4dec branch is upstream
# humble plus one commit fixing a crash when an action node is halted before
# the server answers its second goal (see that commit's message). Return to
# upstream once they fix it.
#
# naoqi_bridge_msgs2 is a fork carrying the custom srv definitions
# (SetAudioVolume, StopAudio, UnloadAudioFile) that dec_system depends on;
# ros-naoqi upstream does not have them. Public, so a plain HTTPS clone works
# with no credentials or forwarded SSH agent needed.
ADD https://github.com/yohatad/naoqi_bridge_msgs2.git#main src/naoqi_bridge_msgs

# opennav_docking for pepper_navigation's docking, pinned on its humble branch:
# the apt release (0.0.2) predates rotate_to_dock, which docking backwards with
# forward-only sensors needs. rosdep below pulls in nav2_graceful_controller.
# The opennav_following packages are not used.
RUN git clone -b humble https://github.com/open-navigation/opennav_docking.git src/opennav_docking && \
    git -C src/opennav_docking checkout 9d7819a214495f395f5a06244129728cbaed2bc8 && \
    touch src/opennav_docking/opennav_following/COLCON_IGNORE \
          src/opennav_docking/opennav_following_bt/COLCON_IGNORE \
          src/opennav_docking/opennav_following_demo/COLCON_IGNORE

COPY . src/pepper4dec
RUN for d in /tmp/models/*/models; do \
      pkg=$(basename "$(dirname "$d")"); \
      mkdir -p "src/pepper4dec/$pkg/models" && cp "$d"/* "src/pepper4dec/$pkg/models/"; \
    done && rm -rf /tmp/models

RUN apt-get update && \
    apt-get install -y --no-install-recommends ros-humble-gtsam net-tools && \
    rosdep install --from-paths src --ignore-src -r -y --skip-keys "python3-pip" && \
    rm -rf /var/lib/apt/lists/*

# Parallelism is capped deliberately. naoqi_libqi is boost template-heavy and
# each cc1plus can peak past 1GB; uncapped colcon fans out to nproc (28 here)
# while the venv stages are concurrently resolving multi-GB torch wheels, which
# exhausts RAM and gets the desktop OOM-killed. --parallel-workers caps
# concurrent *packages*; MAKEFLAGS is needed as well to cap make's fan-out
# within each. BUILD_TESTING=OFF skips naoqi_libqi's test suite, whose
# translation units are the largest in the tree and are not needed in the image.
ARG COLCON_JOBS=4
RUN . /opt/ros/humble/setup.sh && \
    I_AGREE_TO_NAO_MESHES_LICENSE=1 I_AGREE_TO_PEPPER_MESHES_LICENSE=1 \
    MAKEFLAGS="-j${COLCON_JOBS}" \
    colcon build --parallel-workers ${COLCON_JOBS} \
      --cmake-args -DCMAKE_BUILD_TYPE=Release -DBUILD_TESTING=OFF

# -----------------------------------------------------------------------------
# runtime - workspace + all three venvs
# -----------------------------------------------------------------------------
FROM workspace AS runtime
ARG WS

# --chown here, not a chown -R at the end: chown rewrites every file it touches
# into a new layer, and the venvs are ~21 GB, so that doubled the image size.
COPY --chown=pepper:pepper --from=venv-sound        ${WS}/.venvs/sound           ${WS}/.venvs/sound
COPY --chown=pepper:pepper --from=venv-conversation ${WS}/.venvs/conversation    ${WS}/.venvs/conversation
COPY --chown=pepper:pepper --from=venv-tts          ${WS}/.venvs/tts_virtual_env ${WS}/.venvs/tts_virtual_env
COPY --chown=pepper:pepper docker/venv_map.sh ${WS}/.venvs/venv_map.sh

# Put ROS2 + the built workspace on each venv's path. The host venvs achieve
# this with editable installs into the colcon build tree; a .pth is the
# container-appropriate equivalent and does not depend on inherited PYTHONPATH.
RUN set -eux; \
    for v in sound conversation tts_virtual_env; do \
      sp="${WS}/.venvs/${v}/lib/python3.10/site-packages"; \
      { echo /opt/ros/humble/lib/python3.10/site-packages; \
        echo /opt/ros/humble/local/lib/python3.10/dist-packages; \
        for d in ${WS}/install/*/local/lib/python3.10/dist-packages; do \
          [ -d "$d" ] && echo "$d"; \
        done; \
      } > "${sp}/ros2_paths.pth"; \
    done

RUN printf '%s\n' \
      '#!/bin/bash' \
      'source /opt/ros/humble/setup.bash' \
      "source ${WS}/install/setup.bash" \
      'export LANG=C.UTF-8 LC_ALL=C.UTF-8' \
      'export ROS_DOMAIN_ID=${ROS_DOMAIN_ID:-42}' \
      '# NOTE: no venv is activated here on purpose -- each node selects its own' \
      '# interpreter through .venvs/venv_map.sh in its launcher script.' \
      > /opt/pepper4dec_setup.sh && chmod +x /opt/pepper4dec_setup.sh

# Hand the colcon tree (~1 GB) to pepper; .venvs is already owned by pepper.
RUN find /home/pepper -path ${WS}/.venvs -prune -o -exec chown pepper:pepper {} + && \
    chown pepper:pepper ${WS}/.venvs ${WS}/.venvs/*/lib/python3.10/site-packages/ros2_paths.pth

USER pepper
ENV HOME=/home/pepper
WORKDIR ${WS}
ENV BASH_ENV=/opt/pepper4dec_setup.sh
CMD ["/bin/bash"]
