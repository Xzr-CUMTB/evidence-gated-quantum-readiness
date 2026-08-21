from pathlib import Path
import argparse, json
import pandas as pd

def run(data_dir, output_dir):
    data_dir, output_dir=Path(data_dir),Path(output_dir); d=pd.read_csv(data_dir/"05_THRESHOLD_ROBUSTNESS"/"decision_stability.csv")
    stable=d.primary_decision_stable.astype(str).str.lower().eq("true")
    result={"task_count":int(len(d)),"stable_decisions":int(stable.sum()),"all_stable":bool(stable.all())}
    output_dir.mkdir(parents=True,exist_ok=True); (output_dir/"threshold_stability_summary.json").write_text(json.dumps(result,indent=2),encoding="utf-8"); return result

if __name__=="__main__":
    p=argparse.ArgumentParser(); p.add_argument("--data-dir",required=True); p.add_argument("--output-dir",required=True); a=p.parse_args(); print(json.dumps(run(a.data_dir,a.output_dir),indent=2))
