"""Run remaining ALLIE campaign sequentially, with stage-level resumability."""
import argparse,json,os,subprocess,sys
from pathlib import Path
from experiments.checkpoint_study import sha,dump

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--output",default="results/human-fidelity")
    p.add_argument("--cache",default="results/cah-shared/cache")
    p.add_argument("--threads",type=int,default=4)
    args=p.parse_args()
    if args.threads<1:p.error("positive threads required")
    root=Path(args.output).resolve()
    for name in ("distribution_audit.json","allie_history_alignment.json","reference_exact_pilot.json",
                 "streaming_s1_summary.json","behavior_s2_summary.json","error_s2_summary.json"):
        if not (root/name).is_file():raise FileNotFoundError(root/name)
    common=["--output",str(root),"--threads",str(args.threads)]
    stages=[
        ("experiments.allie_remaining_diagnostics",common,["skill_s2_summary.json","mechanism_s3_summary.json"]),
        ("experiments.allie_temporal",common,["temporal_s2_summary.json"]),
        ("experiments.allie_joint_scale",common+["--cache",str(Path(args.cache).resolve()),"--stage","all"],
         ["joint_s4_summary.json","scaling_s4_summary.json"]),
    ]
    env=dict(os.environ,HF_HUB_OFFLINE="1",CUDA_VISIBLE_DEVICES="",OMP_NUM_THREADS=str(args.threads),
             MKL_NUM_THREADS=str(args.threads),OPENBLAS_NUM_THREADS="1")
    for mod,flags,outputs in stages:
        print("campaign_stage",mod,flush=True)
        subprocess.run([sys.executable,"-u","-m",mod,*flags],env=env,check=True)
        for name in outputs:
            if not (root/name).is_file():raise FileNotFoundError(root/name)
            json.loads((root/name).read_text())
    files=["streaming_s1_summary.json","behavior_s2_summary.json","error_s2_summary.json"]+[name for _,_,outputs in stages for name in outputs]
    # One uploadable summary; retain original reports with all provenance.
    report={"protocol":"remaining_human_fidelity_v1",
            "reports":{name:{"sha256":sha(root/name),"data":json.loads((root/name).read_text())} for name in files},
            "scope":"Completed configured experiments only; no claim of full multitask retraining, full-game rollouts or model-size scaling."}
    dump(root/"complete_human_fidelity_summary.json",report)
    print("completed",root/"complete_human_fidelity_summary.json",flush=True)
if __name__=="__main__":main()
