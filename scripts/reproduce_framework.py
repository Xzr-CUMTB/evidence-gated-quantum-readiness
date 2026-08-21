from pathlib import Path
import argparse, json, sys
import pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from quantum_readiness import validate_gate_row

def run(data_dir, output_dir):
    data_dir, output_dir = Path(data_dir), Path(output_dir)
    matrix = pd.read_csv(data_dir / "01_FRAMEWORK" / "final_readiness_gate_matrix.csv")
    checks = matrix.apply(validate_gate_row, axis=1)
    result = {"task_count": int(len(matrix)), "qrd_rows_valid": int(checks.sum()), "all_valid": bool(checks.all())}
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "framework_verification.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    if not result["all_valid"]: raise SystemExit("QRD validation failed")
    return result

if __name__ == "__main__":
    p=argparse.ArgumentParser(); p.add_argument("--data-dir", required=True); p.add_argument("--output-dir", required=True); a=p.parse_args(); print(json.dumps(run(a.data_dir,a.output_dir),indent=2))
