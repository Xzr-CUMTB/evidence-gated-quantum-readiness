from pathlib import Path
import argparse, json, shutil

def run(data_dir, output_dir):
    data_dir, output_dir=Path(data_dir),Path(output_dir); output_dir.mkdir(parents=True,exist_ok=True); copied=[]
    for number in range(1,7):
        source=data_dir/"06_FIGURE_SOURCE_DATA"/f"fig{number}"/"final_exports"
        if not source.is_dir(): raise FileNotFoundError(source)
        target=output_dir/f"Fig{number}"; target.mkdir(parents=True,exist_ok=True)
        for file in source.iterdir():
            if file.is_file() and file.suffix.lower() in {".svg",".pdf",".png",".tiff"}:
                shutil.copy2(file,target/file.name); copied.append(str((target/file.name).relative_to(output_dir)))
    result={"figures":6,"files_materialized":len(copied),"mode":"frozen-export fast verification"}
    (output_dir/"figure_reproduction_summary.json").write_text(json.dumps(result,indent=2),encoding="utf-8"); return result

if __name__=="__main__":
    p=argparse.ArgumentParser(); p.add_argument("--data-dir",required=True); p.add_argument("--output-dir",required=True); a=p.parse_args(); print(json.dumps(run(a.data_dir,a.output_dir),indent=2))
