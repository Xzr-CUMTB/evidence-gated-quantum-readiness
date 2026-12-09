"""Execute recovered fixed circuits and independent PennyLane reference without loading experimental records."""

import argparse, json, platform
from pathlib import Path

p = argparse.ArgumentParser()
p.add_argument("--output", type=Path, required=True)
a = p.parse_args()
a.output.mkdir(parents=True, exist_ok=True)
from models import online as s
import pennylane as qml

s.RESULTS = a.output
s.validate_quantum_backend()
(a.output / "environment.json").write_text(
    json.dumps(
        {
            "torch": s.torch.__version__,
            "pennylane": qml.__version__,
            "threads": s.torch.get_num_threads(),
            "processor": platform.processor(),
            "device": str(s.DEVICE),
            "gpu": s.torch.cuda.get_device_name(0) if s.torch.cuda.is_available() else None,
        },
        indent=2,
    )
)
