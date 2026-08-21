from pathlib import Path
import argparse, json
import pandas as pd

def run(data_dir, output_dir):
    data_dir, output_dir = Path(data_dir), Path(output_dir)
    tasks = pd.read_csv(data_dir / "02_BATTERY_EVIDENCE" / "battery_task_registry.csv")
    quantum = pd.read_csv(data_dir / "02_BATTERY_EVIDENCE" / "quantum_execution_ledger.csv")
    result={"battery_task_count":int(len(tasks)),"simulator_quantum_tasks":int((tasks.quantum_test_status=="QUANTUM_TESTED_NEGATIVE").sum()),"quantum_optimization_executions":int(quantum.quantum_optimization.astype(str).str.lower().eq("true").sum())}
    output_dir.mkdir(parents=True,exist_ok=True); (output_dir/"battery_evidence_summary.json").write_text(json.dumps(result,indent=2),encoding="utf-8"); return result

if __name__=="__main__":
    p=argparse.ArgumentParser(); p.add_argument("--data-dir",required=True); p.add_argument("--output-dir",required=True); a=p.parse_args(); print(json.dumps(run(a.data_dir,a.output_dir),indent=2))
