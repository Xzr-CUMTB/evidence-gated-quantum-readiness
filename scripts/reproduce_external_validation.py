from pathlib import Path
import argparse, json
import pandas as pd

def run(data_dir, output_dir):
    data_dir, output_dir=Path(data_dir),Path(output_dir)
    x=pd.read_csv(data_dir/"03_EXTERNAL_VALIDATION"/"xjtu_gate_evidence.csv"); r=pd.read_csv(data_dir/"03_EXTERNAL_VALIDATION"/"rts_gate_evidence.csv")
    result={"xjtu_first_failure":x.loc[x.status.eq("FAIL"),"gate_id"].iloc[0],"rts_first_failure":r.loc[r.status.eq("FAIL"),"gate_id"].iloc[0],"quantum_experiments":int(pd.concat([x,r]).quantum_experiment_run.astype(bool).sum())}
    output_dir.mkdir(parents=True,exist_ok=True); (output_dir/"external_validation_summary.json").write_text(json.dumps(result,indent=2),encoding="utf-8"); return result

if __name__=="__main__":
    p=argparse.ArgumentParser(); p.add_argument("--data-dir",required=True); p.add_argument("--output-dir",required=True); a=p.parse_args(); print(json.dumps(run(a.data_dir,a.output_dir),indent=2))
