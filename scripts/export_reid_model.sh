#!/usr/bin/env bash
# export_reid_model.sh
#
# Build person_detection's re-identification model,
# person_detection/models/person_reid_osnet_x1_0_msmt17.onnx, from the
# original torchreid checkpoint (OSNet x1_0 trained on MSMT17), for machines
# where scripts/fetch_models.sh does not provide it yet.
#
# In a throwaway virtual environment (CPU-only PyTorch, about 1 GB of
# downloads) it fetches the torchreid 0.2.5 source from PyPI and the
# checkpoint from the torchreid model zoo (Google Drive), checks the
# checkpoint's SHA-256, loads it with weights_only=True (tensors only, no
# code from the file is run), exports ONNX opset 17 with a variable batch
# size, and checks the ONNX output against PyTorch.
#
# The weights are research-only (MSMT17 terms); see MODELS.md.
#
# Usage: scripts/export_reid_model.sh
#
# Author: Yohannes Tadesse Haile
# Affiliation: Carnegie Mellon University Africa
# Date: December 21, 2026
# Version: v1.0
#
# Copyright (C) 2025 Carnegie Mellon University Africa

set -euo pipefail

ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
OUT="$ROOT/person_detection/models/person_reid_osnet_x1_0_msmt17.onnx"
CKPT_ID=1IosIFlLiulGIjwW3H8uMRmx3MzPwf86x  # torchreid model zoo: osnet_x1_0 MSMT17
CKPT_SHA=48df972f72887b95cf3b43b3a07c3a7d2398381aea0f9cae64a7ef11d512b727
SRC_SHA=bc1055c6fb8444968798708dd13fdad00148e9d7cf3cb18cf52f4b949857fe08  # torchreid-0.2.5.tar.gz

WORK=$(mktemp -d)
trap 'rm -rf "$WORK"' EXIT
cd "$WORK"

echo "Creating a virtual environment in $WORK"
python3 -m venv venv
venv/bin/pip install -q --upgrade pip
venv/bin/pip install -q --index-url https://download.pytorch.org/whl/cpu torch==2.4.1
venv/bin/pip install -q numpy onnx onnxruntime gdown

echo "Fetching the torchreid 0.2.5 source"
# The source tarball itself, not `pip download`, which would run its setup.py.
mkdir src
URL=$(curl -fsSL https://pypi.org/pypi/torchreid/0.2.5/json | python3 -c '
import json, sys
print(next(u["url"] for u in json.load(sys.stdin)["urls"] if u["packagetype"] == "sdist"))')
curl -fsSL -o src/torchreid-0.2.5.tar.gz "$URL"
echo "$SRC_SHA  src/torchreid-0.2.5.tar.gz" | sha256sum -c -
tar xzf src/torchreid-0.2.5.tar.gz -C src
OSNET="$WORK/src/torchreid-0.2.5/torchreid/reid/models/osnet.py"

echo "Fetching the checkpoint"
venv/bin/gdown -q "https://drive.google.com/uc?id=$CKPT_ID" -O osnet_x1_0_msmt17.pt
echo "$CKPT_SHA  osnet_x1_0_msmt17.pt" | sha256sum -c -

echo "Exporting"
mkdir -p "$(dirname "$OUT")"
venv/bin/python -I - "$OSNET" osnet_x1_0_msmt17.pt "$OUT" <<'EOF'
import importlib.util
import sys

import numpy as np
import onnxruntime as ort
import torch

osnet_py, ckpt, out = sys.argv[1:4]
spec = importlib.util.spec_from_file_location('osnet', osnet_py)
osnet = importlib.util.module_from_spec(spec)
spec.loader.exec_module(osnet)

sd = torch.load(ckpt, map_location='cpu', weights_only=True)
sd = sd.get('state_dict', sd)
sd = {k.replace('module.', '', 1): v for k, v in sd.items()}
model = osnet.osnet_x1_0(num_classes=sd['classifier.weight'].shape[0],
                         pretrained=False, loss='softmax')
missing, unexpected = model.load_state_dict(sd, strict=False)
assert not missing and not unexpected, (missing, unexpected)
model.eval()

x = torch.randn(3, 3, 256, 128)
with torch.no_grad():
    ref = model(x).numpy()
torch.onnx.export(model, x, out, input_names=['images'], output_names=['features'],
                  dynamic_axes={'images': {0: 'batch'}, 'features': {0: 'batch'}},
                  opset_version=17)
sess = ort.InferenceSession(out, providers=['CPUExecutionProvider'])
diff = float(np.abs(sess.run(None, {'images': x.numpy()})[0] - ref).max())
diff1 = float(np.abs(sess.run(None, {'images': x[:1].numpy()})[0] - ref[:1]).max())
print(f'ONNX vs PyTorch: max difference {diff:.1e} (batch 3), {diff1:.1e} (batch 1)')
assert diff < 1e-3 and diff1 < 1e-3, 'ONNX output does not match PyTorch'
EOF
sha256sum "$OUT"
echo "Model ready: $OUT"
