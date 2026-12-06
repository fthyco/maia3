"""S0: audit actual training sample versus untouched ALLIE benchmark.

No model inference or training. Matching uses pre-decision covariates only.
Run from repository root in the existing study environment.
"""
import argparse
from collections import Counter
from pathlib import Path
import json
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from huggingface_hub import hf_hub_download
from experiments.checkpoint_study import (
    COLS, REPO, SIZES, VOCAB, sha, dump, history_orientation, check_legal,
)

ALLIE_ROWS = 884049
ALLIE_PATH = "allie_data/test_precomputed.parquet"
# Fixed before inspecting model scores. Last bins are open-ended.
EDGES = {
    "self_elo": [1000, 1200, 1400, 1600, 1800, 2000, 2200, 2400, 2600],
    "oppo_elo": [1000, 1200, 1400, 1600, 1800, 2000, 2200, 2400, 2600],
    "piece_count": [12, 20, 28],
    "legal_count": [15, 25, 35],
}
# Coarser joint strata to avoid sparse cells in importance weighting.
MATCH_EDGES = {
    "self_elo": [1200, 1500, 1800, 2100, 2400],
    "oppo_elo": [1200, 1500, 1800, 2100, 2400],
    "piece_count": [12, 20, 28],
    "legal_count": [15, 25, 35],
}
MIN_TEST_CELL = 20
NAMES = tuple(MATCH_EDGES)
SHAPE = tuple(len(MATCH_EDGES[k])+1 for k in NAMES)
N_CELLS = int(np.prod(SHAPE))
SRC = np.asarray([int(m[0],36)-10+8*(int(m[1])-1) for m in VOCAB])
DST = np.asarray([int(m[2],36)-10+8*(int(m[3])-1) for m in VOCAB])
PROMO = np.asarray([len(m)==5 for m in VOCAB])

def js(a,b):
    a=np.asarray(a,dtype=np.float64); b=np.asarray(b,dtype=np.float64)
    a=a/a.sum(); b=b/b.sum(); m=(a+b)/2
    def kl(p):
        ix=p>0
        return float(np.sum(p[ix]*np.log2(p[ix]/m[ix])))
    return (kl(a)+kl(b))/2

def histogram_comparison(a,b,numeric):
    keys=sorted(set(a)|set(b))
    x=np.array([a[k] for k in keys],float)
    y=np.array([b[k] for k in keys],float)
    p=x/x.sum(); q=y/y.sum()
    out={"js_divergence_bits":js(x,y),"total_variation":float(abs(p-q).sum()/2),
         "train":{str(k):int(a[k]) for k in keys},
         "comparison":{str(k):int(b[k]) for k in keys}}
    if numeric:
        v=np.asarray(keys,float)
        out["wasserstein_1"]=float(np.sum(abs(np.cumsum(p-q)[:-1])*np.diff(v)))
        out["train_mean"]=float(p@v)
        out["comparison_mean"]=float(q@v)
    return out

def cell_ids(values):
    return np.ravel_multi_index(tuple(np.searchsorted(MATCH_EDGES[k],values[k],side="right") for k in NAMES),SHAPE)

def scan(path,expected_rows,train_keys=None,expected_orientation=None):
    f=pq.ParquetFile(path)
    if f.metadata.num_rows!=expected_rows:
        raise ValueError(f"row count mismatch: {path}: {f.metadata.num_rows} vs {expected_rows}")
    if not set(COLS).issubset(f.schema_arrow.names):
        raise ValueError("unexpected columns")
    if (f.schema_arrow.metadata or {}).get(b"maia3_history")!=b"7":
        raise ValueError("unexpected history metadata")
    gate=next(f.iter_batches(batch_size=256,columns=COLS)).to_pylist()
    orientation,votes=history_orientation(gate)
    if expected_orientation is not None and orientation!=expected_orientation:
        raise ValueError("history orientation differs from training manifest")
    for row in gate:
        check_legal(row)
    print("encoding_gate",path,orientation,votes,flush=True)
    hist={k:Counter() for k in (*NAMES,"material_balance","piece_type","move_type","capture","promotion","value_target","joint_elo_bin")}
    cells=np.empty(expected_rows,np.int32)
    placement=set(); state=set()
    match_placement=set(); match_state=set()
    placement_rows=state_rows=0
    offset=0
    for rb in f.iter_batches(batch_size=4096,columns=COLS):
        rows=rb.to_pylist()
        n=len(rows)
        boards=np.asarray([r["piece_ids"] for r in rows],dtype=np.int16)
        rights=np.asarray([r["castling"] for r in rows],dtype=np.int16)
        ep=np.asarray([r["ep_square"] for r in rows],dtype=np.int16)
        if boards.shape!=(n,7,64) or boards.min()<0 or boards.max()>12 or rights.shape!=(n,7) or ep.shape!=(n,7):
            raise ValueError("invalid stored board/history")
        if rights.min()<0 or rights.max()>255 or ep.min()<-1 or ep.max()>63:
            raise ValueError("invalid stored rights/ep")
        b=boards[:,-1].astype(np.uint8)
        m=np.asarray([r["move_idx"] for r in rows],dtype=np.int64)
        if m.min()<0 or m.max()>=len(VOCAB):
            raise ValueError("invalid played-move index")
        counts=np.asarray([len(r["legal_idx"]) for r in rows])
        for r in rows:
            a=r["legal_idx"]
            if not 1<=len(a)<=256 or len(set(a))!=len(a) or min(a)<0 or max(a)>=len(VOCAB) or r["move_idx"] not in a:
                raise ValueError(f"invalid legal action row near {offset}")
        own=np.asarray([r["self_elo"] for r in rows])
        opp=np.asarray([r["oppo_elo"] for r in rows])
        val=np.asarray([r["value_target"] for r in rows])
        if not np.isin(val,[0,1,2]).all():
            raise ValueError("invalid outcome target")
        src=b[np.arange(n),SRC[m]]
        dst=b[np.arange(n),DST[m]]
        if not ((src>=1)&(src<=6)).all():
            raise ValueError("played move source is not mover's piece")
        castle=(src==6)&(np.abs(SRC[m]-DST[m])==2)
        enpassant=(src==1)&(dst==0)&(SRC[m]%8!=DST[m]%8)&(DST[m]==ep[:,-1])
        cap=(dst!=0)|enpassant
        pro=PROMO[m]
        # Mutually exclusive categories; promotion-captures also counted in binary capture.
        typ=np.where(pro,"promotion",np.where(castle,"castling",np.where(enpassant,"en_passant",np.where(cap,"capture","quiet"))))
        values={"self_elo":own,"oppo_elo":opp,"piece_count":(b!=0).sum(1),"legal_count":counts}
        cells[offset:offset+n]=cell_ids(values)
        for k,v in values.items():
            hist[k].update(v.tolist())
        material=np.array([0,1,3,3,5,9,0,-1,-3,-3,-5,-9,0],dtype=int)
        hist["material_balance"].update(material[b].sum(1).tolist())
        hist["piece_type"].update(src.tolist())
        hist["move_type"].update(typ.tolist())
        hist["capture"].update(cap.astype(int).tolist())
        hist["promotion"].update(pro.astype(int).tolist())
        hist["value_target"].update(val.tolist())
        hist["joint_elo_bin"].update(f"{a}:{c}" for a,c in zip(np.searchsorted(EDGES["self_elo"],own,side="right"),np.searchsorted(EDGES["oppo_elo"],opp,side="right")))
        # Exact byte equality for stored, side-normalized board state.
        # Not a claim of absolute FEN, game identity or repetition-state equality.
        for i in range(n):
            p=b[i].tobytes()
            s=p+bytes((int(rights[i,-1]),int(ep[i,-1])+1))
            if train_keys is None:
                placement.add(p); state.add(s)
            else:
                if p in train_keys[0]:
                    placement_rows+=1; match_placement.add(p)
                if s in train_keys[1]:
                    state_rows+=1; match_state.add(s)
        offset+=n
        if offset%65536==0 or offset==expected_rows:
            print("audit",path.name,offset,"/",expected_rows,flush=True)
    overlap=None if train_keys is None else {
        "placement_rows":placement_rows,"placement_fraction":placement_rows/expected_rows,
        "stored_state_rows":state_rows,"stored_state_fraction":state_rows/expected_rows,
        "distinct_training_placements_found":len(match_placement),
        "distinct_training_states_found":len(match_state)}
    return {"hist":hist,"cells":cells,"keys":(placement,state),"overlap":overlap,
            "orientation":orientation,"orientation_votes":votes,"rows":expected_rows}

def matched_weights(train,test):
    t=np.bincount(train,minlength=N_CELLS)
    q=np.bincount(test,minlength=N_CELLS)
    supported=(t>0)&(q>=MIN_TEST_CELL)
    coverage=float(t[supported].sum()/t.sum())
    if not supported.any():
        raise ValueError("no common support")
    # Match conditional training mass on supported cells. Mean test weight = 1.
    target=np.zeros(N_CELLS,float)
    target[supported]=t[supported]/t[supported].sum()
    weights=np.zeros(N_CELLS,float)
    weights[supported]=target[supported]/(q[supported]/q.sum())
    w=weights[test]
    observed=np.bincount(test,weights=w,minlength=N_CELLS)/w.sum()
    if not np.allclose(observed,target,atol=1e-12):
        raise RuntimeError("joint mass matching failed")
    return w,{"train_mass_covered":coverage,"test_rows_with_nonzero_weight":int((w>0).sum()),
              "test_mass_covered":float(q[supported].sum()/q.sum()),
              "effective_sample_size":float(w.sum()**2/(w@w)),
              "max_weight":float(w.max()),"mean_weight":float(w.mean()),
              "supported_cells":int(supported.sum()),"min_test_cell":MIN_TEST_CELL,
              "joint_js_before_bits":js(t,q),
              "joint_js_after_to_supported_train_bits":js(target,observed),
              "train_cell_counts":t.tolist(),"test_cell_counts":q.tolist(),
              "weight_by_cell":weights.tolist(),"target_cell_mass":target.tolist(),
              "stratum_order":list(NAMES),"stratum_shape":list(SHAPE),"bin_edges":MATCH_EDGES}

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--cache",default="results/cah-shared/cache")
    p.add_argument("--output",default="results/human-fidelity")
    args=p.parse_args()
    cache=Path(args.cache).resolve(); out=Path(args.output).resolve()
    out.mkdir(parents=True,exist_ok=True)
    manifest=json.loads((cache/"manifest.json").read_text())
    if manifest["dataset"]!=REPO:
        raise ValueError("unexpected training source")
    paths={s:cache/s/"sample.parquet" for s in ("train","val")}
    for s,path in paths.items():
        if sha(path)!=manifest["splits"][s]["sample_sha256"]:
            raise ValueError("training/validation sample checksum mismatch")
    # Same repository revision as actual training; reuse local HF files if present.
    paths["allie"]=Path(hf_hub_download(REPO,ALLIE_PATH,repo_type="dataset",
                      revision=manifest["revision"],local_dir=out/"data"))
    hashes={s:sha(path) for s,path in paths.items()}
    orient=manifest["splits"]["train"]["orientation"]
    train=scan(paths["train"],SIZES["train"],expected_orientation=orient)
    val=scan(paths["val"],SIZES["val"],train["keys"],orient)
    allie=scan(paths["allie"],ALLIE_ROWS,train["keys"],orient)
    compare={}
    for name,d in (("validation",val),("allie",allie)):
        compare[name]={k:histogram_comparison(train["hist"][k],d["hist"][k],k in (*NAMES,"material_balance"))
                       for k in train["hist"]}
    w,match=matched_weights(train["cells"],allie["cells"])
    weight_path=out/"allie_matching_weights.parquet"
    tmp=weight_path.with_suffix(".tmp")
    table=pa.table({"row_index":np.arange(ALLIE_ROWS,dtype=np.int64),"stratum":allie["cells"],"weight":w})
    table=table.replace_schema_metadata({b"allie_sha256":hashes["allie"].encode(),
                                        b"train_sha256":hashes["train"].encode(),
                                        b"protocol":b"joint_common_support_v1"})
    pq.write_table(table,tmp); tmp.replace(weight_path)
    report={"protocol":"S0_distribution_audit_v1","dataset":REPO,"dataset_revision":manifest["revision"],
            "inputs":{s:{"path":str(path),"sha256":hashes[s],"rows":n} for (s,path),n in zip(paths.items(),(SIZES["train"],SIZES["val"],ALLIE_ROWS))},
            "encoding":{"train":train["orientation"],"validation":val["orientation"],"allie":allie["orientation"],
                        "legal_gate_rows_per_split":256,"history_boards_stored":7},
            "marginal_comparison":compare,"elo_bin_edges":EDGES,
            "overlap":{"validation_vs_train":val["overlap"],"allie_vs_train":allie["overlap"],
                       "unique_train_placements":len(train["keys"][0]),"unique_train_stored_states":len(train["keys"][1])},
            "matching":match,"weights_sha256":sha(weight_path),
            "limitations":["Matching only observed pre-decision covariates, not conditional move distribution.",
                           "Common support restriction changes the estimand; report coverage and ESS.",
                           "Piece count is a material-stage proxy, not actual ply or game phase.",
                           "No clock, game IDs or absolute FEN in this Parquet; exact stored-state overlap is not game overlap.",
                           "Played move and game outcome are audited descriptively, never used to construct weights.",
                           "No model predictions were used to choose strata. No claim of IID or original Maia benchmark parity."]}
    dump(out/"distribution_audit.json",report)
    print("matching",json.dumps({k:v for k,v in match.items() if not isinstance(v,(list,dict))}),flush=True)
    print("completed",out/"distribution_audit.json",flush=True)

if __name__=="__main__":
    main()
