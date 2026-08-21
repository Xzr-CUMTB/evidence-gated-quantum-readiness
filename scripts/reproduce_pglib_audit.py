from pathlib import Path
import argparse, json
import pandas as pd

def run(data_dir, output_dir):
    data_dir, output_dir=Path(data_dir),Path(output_dir); base=data_dir/"04_PGLIB_OTS"
    inst=pd.read_csv(base/"instance_gate_matrix.csv"); enc=pd.read_csv(base/"encoding_scaling.csv"); fid=pd.read_csv(base/"r1_grid_fidelity_audit.csv"); pairs=pd.read_csv(base/"pair_switch_summary.csv")
    challenging=inst[inst.G2_classical_challenge.astype(bool)]
    result={"classically_challenging_instances":int(len(challenging)),"challenging_native_binary_min":int(challenging.binary_count.min()),"challenging_native_binary_max":int(challenging.binary_count.max()),"pair_synergy_instances":int(pairs.pair_synergy_instance.astype(bool).sum()),"minimum_r1_overhead":float(enc.R1_logical_native_ratio_8bit.min()),"r1_fidelity_pass":int(fid.grid_equivalent_fidelity_status.eq("FIDELITY_PASS").sum())}
    output_dir.mkdir(parents=True,exist_ok=True); (output_dir/"pglib_audit_summary.json").write_text(json.dumps(result,indent=2),encoding="utf-8"); return result

if __name__=="__main__":
    p=argparse.ArgumentParser(); p.add_argument("--data-dir",required=True); p.add_argument("--output-dir",required=True); a=p.parse_args(); print(json.dumps(run(a.data_dir,a.output_dir),indent=2))
