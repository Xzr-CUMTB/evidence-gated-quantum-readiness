from pathlib import Path
import argparse, json, sys
sys.path.insert(0, str(Path(__file__).resolve().parent))
from reproduce_framework import run as framework
from reproduce_battery_evidence import run as battery
from reproduce_external_validation import run as external
from reproduce_pglib_audit import run as pglib
from reproduce_threshold_robustness import run as thresholds
from reproduce_main_figures import run as figures

def main():
    p=argparse.ArgumentParser(); p.add_argument("--data-dir",required=True); p.add_argument("--output-dir",required=True); a=p.parse_args(); out=Path(a.output_dir)
    report={"framework":framework(a.data_dir,out),"battery":battery(a.data_dir,out),"external":external(a.data_dir,out),"pglib":pglib(a.data_dir,out),"thresholds":thresholds(a.data_dir,out),"figures":figures(a.data_dir,out/"figures")}
    (out/"reproduction_report.json").write_text(json.dumps(report,indent=2),encoding="utf-8"); print(json.dumps(report,indent=2))

if __name__=="__main__": main()
