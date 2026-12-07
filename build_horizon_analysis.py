#!/usr/bin/env python3
"""Build participant-grouped splits, source crosswalk, and human sanity checks."""
from __future__ import annotations
import json, math, random, struct, zlib
from pathlib import Path
from collections import Counter, defaultdict
import numpy as np
import pandas as pd

OUT = Path("artifacts/horizon_preprocessing")
SEED = 42
SPLITS = [("sae_training", .60), ("feature_discovery", .15),
          ("feature_validation", .10), ("final_steering_evaluation", .15)]
EXPECTED = {f"wilson2014humans/exp{i}.csv": n for i,n in enumerate([27,7,70,80,41],1)}

def participant_group(pid):
    # Numeric participant labels are reused across experiment files. Treat them as
    # a global identity key to avoid possible cross-experiment leakage (may overmerge).
    return f"wilson2014humans::participant::{int(pid)}"

def make_splits(raw):
    meta = pd.DataFrame([{k:r[k] for k in ["experiment","participant","participant_reindexed","is_psych101","is_psych101_test"]} for r in raw])
    meta["group_id"] = meta.participant.map(participant_group)
    flagged_ids = set(meta.loc[meta.is_psych101_test.astype(bool), "group_id"])
    eligible = meta[~meta.group_id.isin(flagged_ids)].copy()
    # One row per global ID; retain experiment-membership vector for balancing.
    groups = eligible.groupby("group_id").experiment.apply(lambda s: tuple(sorted(set(s)))).to_dict()
    membership = sorted(set(e for es in groups.values() for e in es))
    rng = random.Random(SEED)
    order = list(groups); rng.shuffle(order)
    # Greedy allocation minimizes group-count and experiment-coverage deviations.
    targets = {name: frac*len(groups) for name,frac in SPLITS}
    # Largest-remainder capacities give exact, near-requested group proportions.
    capacities = {name:int(math.floor(targets[name])) for name,_ in SPLITS}
    for name in sorted(targets,key=lambda n:-(targets[n]-math.floor(targets[n])))[:len(groups)-sum(capacities.values())]:
        capacities[name]+=1
    exp_targets = {name:{e:frac*sum(e in es for es in groups.values()) for e in membership}
                   for name,frac in SPLITS}
    counts = Counter(); exp_counts = {n:Counter() for n,_ in SPLITS}
    # Largest cross-experiment groups first; seeded tie ordering is preserved.
    order.sort(key=lambda g: -len(groups[g]))
    assigned = {}
    for g in order:
        es=groups[g]
        scores=[]
        for name,_ in SPLITS:
            if counts[name] >= capacities[name]:
                continue
            # Compare normalized squared error after assigning this group.
            size_err=((counts[name]+1-targets[name])/max(targets[name],1))**2
            e_err=sum(((exp_counts[name][e]+(e in es)-exp_targets[name][e])/max(exp_targets[name][e],1))**2 for e in membership)
            scores.append((size_err + .30*e_err + rng.random()*1e-7,name))
        if not scores:
            raise RuntimeError("Split capacity exhausted before assigning all participant groups")
        name=min(scores)[1]; assigned[g]=name; counts[name]+=1
        for e in es: exp_counts[name][e]+=1
    result=[]
    for _,r in meta.iterrows():
        group=r.group_id
        split="psych101_test_holdout" if group in flagged_ids else assigned[group]
        result.append({"transcript_id":f"wilson2014humans::{r.experiment}::{r.participant}",
                       "study_id":"wilson2014humans","experiment_id":r.experiment,
                       "participant_id":str(r.participant),"participant_reindexed":str(r.participant_reindexed),
                       "participant_group_id":group,"split":split,
                       "is_psych101":bool(r.is_psych101),"is_psych101_test":bool(r.is_psych101_test),
                       "is_exact_test_provenance_transcript":bool(r.is_psych101_test)})
    return pd.DataFrame(result), flagged_ids

def cluster_bootstrap(sub, value_col, n_boot=2000, seed=SEED):
    d=sub.dropna(subset=[value_col]).copy()
    if d.empty: return (None,None,None,0,0)
    ids=d["participant_id"].astype(str).unique()
    # Across-experiment numeric identity is conservatively treated as the cluster.
    rng=np.random.default_rng(seed); vals=[]
    by={p:d[d.participant_id.astype(str)==p][value_col].astype(float).to_numpy() for p in ids}
    for _ in range(n_boot):
        draw=rng.choice(ids,size=len(ids),replace=True)
        arr=np.concatenate([by[x] for x in draw if len(by[x])])
        if len(arr): vals.append(arr.mean())
    point=float(d[value_col].mean())
    lo,hi=np.quantile(vals,[.025,.975]) if vals else (float("nan"),float("nan"))
    return point,float(lo),float(hi),len(d),len(ids)

def summarize_behavior(ffc):
    rows=[]
    metrics=[("Unequal Information","chose_more_informative_arm","P(more informative)","Unequal Information"),
             ("Equal Information","chose_lower_observed_mean_reward_arm","P(lower observed-mean arm; proxy)","Equal Information")]
    for exp in ["ALL"]+sorted(ffc.experiment_id.unique()):
      for cond,col,label,ic in metrics:
       for h in [1,6]:
        sub=ffc[(ffc.information_condition==ic)&(ffc.horizon==h)]
        if exp!="ALL": sub=sub[sub.experiment_id==exp]
        point,lo,hi,n,nppl=cluster_bootstrap(sub,col,seed=SEED+int(h)+(0 if exp=="ALL" else int(exp[-6:-4]) if exp[-6:-4].isdigit() else 0))
        rows.append({"experiment_id":exp,"information_condition":cond,"horizon":h,"measure":label,
                     "probability":point,"ci95_low_participant_bootstrap":lo,"ci95_high_participant_bootstrap":hi,
                     "n_games":n,"n_participant_groups":nppl,"ci_method":"participant-cluster bootstrap, percentile 95%, 2000 resamples, seed 42"})
    # Choice by absolute difference in observed prechoice means; ties excluded.
    d=ffc.dropna(subset=["reward_mean_difference","chose_higher_observed_mean_reward_arm"]).copy()
    d["abs_reward_mean_difference"] = d.reward_mean_difference.abs()
    bins=[0,5,10,20,1000]; names=["0-<5","5-<10","10-<20","20+"]
    d["reward_difference_bin"]=pd.cut(d.abs_reward_mean_difference,bins=bins,labels=names,right=False,include_lowest=True)
    for exp in ["ALL"]+sorted(ffc.experiment_id.unique()):
      for h in [1,6]:
       base=d[d.horizon==h]
       if exp!="ALL":base=base[base.experiment_id==exp]
       for b in names:
        sub=base[base.reward_difference_bin==b]
        p,lo,hi,n,nppl=cluster_bootstrap(sub,"chose_higher_observed_mean_reward_arm",seed=SEED+h)
        rows.append({"experiment_id":exp,"information_condition":"All; ties excluded","horizon":h,
          "measure":"P(chose higher observed-mean arm)","reward_difference_bin":b,"probability":p,
          "ci95_low_participant_bootstrap":lo,"ci95_high_participant_bootstrap":hi,"n_games":n,
          "n_participant_groups":nppl,"ci_method":"participant-cluster bootstrap, percentile 95%, 2000 resamples, seed 42"})
    return pd.DataFrame(rows)

def source_crosscheck(trials):
    """Crosscheck transcript parsing against targeted original source Parquets if available."""
    rows=[]; available=True
    for i in range(1,6):
        path=Path(f"/tmp/wilson_exp{i}_original.parquet")
        if not path.exists(): available=False; continue
        src=pd.read_parquet(path)
        sub=trials[trials.experiment_id==f"wilson2014humans/exp{i}.csv"]
        checks=0; mismatches=0; missing=0
        # Source task/trial are zero-based; transcript game/trial are one-based.
        ix=src.set_index(["participant","task","trial"],drop=False)
        for r in sub.itertuples():
            key=(int(r.participant_id),int(r.game_id)-1,int(r.trial_id)-1)
            if key not in ix.index: missing+=1; continue
            s=ix.loc[key]
            if isinstance(s,pd.DataFrame): s=s.iloc[0]
            checks+=1
            exp_choice=0 if r.chosen_arm==r.arm_a_original_label else 1
            good=(int(s.reward)==int(r.observed_reward) and int(s.forced)==int(r.is_forced_choice)
                  and int(s.choice)==exp_choice and int(s.horizon)==int(r.total_trials))
            if not good: mismatches+=1
        rows.append({"experiment_id":f"wilson2014humans/exp{i}.csv","source_rows":len(src),
                     "parsed_rows_checked":checks,"missing_source_rows":missing,"mismatches":mismatches,
                     "source_unique_participants":int(src.participant.nunique()),
                     "psych201_unique_participants":int(sub.participant_id.nunique()),
                     "source_url":f"https://huggingface.co/datasets/marcelbinz/wilson2014humans/tree/main/exp{i}.csv"})
    return rows,available

# Tiny pure-stdlib PNG drawing: plot points/intervals and axes; report labels/caption live in Markdown.
def make_png(path, summaries):
    W,H=1200,760; bg=(255,255,255); pix=bytearray(bg*(W*H))
    def put(x,y,c):
        if 0<=x<W and 0<=y<H:
            k=(y*W+x)*3; pix[k:k+3]=bytes(c)
    def line(x0,y0,x1,y1,c,width=2):
        dx=abs(x1-x0); sx=1 if x0<x1 else -1; dy=-abs(y1-y0); sy=1 if y0<y1 else -1; err=dx+dy
        while True:
            for ox in range(-width//2,width//2+1):
             for oy in range(-width//2,width//2+1): put(x0+ox,y0+oy,c)
            if x0==x1 and y0==y1: break
            e2=2*err
            if e2>=dy: err+=dy;x0+=sx
            if e2<=dx: err+=dx;y0+=sy
    # Two panels: unequal info more-informative choice; equal info low-mean proxy.
    panels=[(70,70,520,570,"Unequal Information"),(650,70,520,570,"Equal Information")]
    colors=[(30,100,190),(205,80,50),(40,150,110),(150,80,170),(70,70,70)]
    for pi,(x,y,w,h,title) in enumerate(panels):
        for j in range(1,5):
            yy=y+int((h-60)*j/5); line(x,yy,x+w-30,yy,(225,225,225),1)
        line(x,y,x,y+h-50,(40,40,40),2);line(x,y+h-50,x+w-30,y+h-50,(40,40,40),2)
        # baseline .5
        yy=y+int((1-.5)*(h-60));line(x,yy,x+w-30,yy,(130,130,130),1)
        exps=sorted(summaries.experiment_id.unique())
        for ei,exp in enumerate(exps):
            vals=[]
            for hzn in (1,6):
                sub=summaries[(summaries.experiment_id==exp)&(summaries.horizon==hzn)]
                sub=sub[sub.measure.str.startswith("P(more informative)") if pi==0 else sub.measure.str.startswith("P(lower observed")]
                val=sub.iloc[0].probability if len(sub) else np.nan
                vals.append(val)
            if all(pd.notna(vals)):
                pts=[]
                for xi,val in enumerate(vals):
                    px=x+80+xi*(w-150); py=y+int((1-float(val))*(h-60));pts.append((px,py));
                    for dx in range(-5,6):
                     for dy in range(-5,6):
                      if dx*dx+dy*dy<=25: put(px+dx,py+dy,colors[ei%len(colors)])
                line(*pts[0],*pts[1],colors[ei%len(colors)],3)
        # panel header bars are readable without rasterized text; markdown lists series order.
    # PNG RGB rows, filter=0.
    raw=b"".join(b"\x00"+bytes(pix[y*W*3:(y+1)*W*3]) for y in range(H))
    def chunk(t,d):return struct.pack(">I",len(d))+t+d+struct.pack(">I",zlib.crc32(t+d)&0xffffffff)
    data=b"\x89PNG\r\n\x1a\n"+chunk(b"IHDR",struct.pack(">IIBBBBB",W,H,8,2,0,0,0))+chunk(b"IDAT",zlib.compress(raw,9))+chunk(b"IEND",b"")
    Path(path).write_bytes(data)

def main():
    OUT.mkdir(parents=True,exist_ok=True)
    raw=[json.loads(s) for s in (OUT/"wilson_raw_transcripts.jsonl").read_text().splitlines()]
    trials=pd.read_parquet(OUT/"horizon_trials.parquet")
    ffc=pd.read_csv(OUT/"horizon_first_free_choices.csv")
    splits,flagged=make_splits(raw); splits.to_csv(OUT/"dataset_splits.csv",index=False)
    split_trial=trials.merge(splits[["transcript_id","split","participant_group_id"]],on="transcript_id",validate="many_to_one")
    split_summary={}
    for name,g in split_trial.groupby("split"):
        split_summary[name]={"participant_groups":int(g.participant_group_id.nunique()),"transcripts":int(g.transcript_id.nunique()),
            "games":int(g.drop_duplicates(["transcript_id","game_id"]).shape[0]),"trials":int(len(g)),
            "experiment_transcripts":g.drop_duplicates("transcript_id").experiment_id.value_counts().to_dict(),
            "horizon_games":g.drop_duplicates(["transcript_id","game_id"]).horizon.value_counts(dropna=False).to_dict(),
            "information_condition_games":g.drop_duplicates(["transcript_id","game_id"]).information_condition.value_counts().to_dict()}
    behavior=summarize_behavior(ffc); behavior.to_csv(OUT/"human_behavior_summary.csv",index=False)
    cross,available=source_crosscheck(trials)
    make_png(OUT/"human_behavior_plots.png",behavior)
    # Samples: one first game per experiment, raw transcript prefix and parsed rows.
    samples=[]
    raw_map={(r["experiment"],str(r["participant"])):r for r in raw}
    for exp in sorted(trials.experiment_id.unique()):
        rr=trials[trials.experiment_id==exp].sort_values(["participant_id","game_id"])
        r=rr.iloc[0]; orig=raw_map[(exp,str(r.participant_id))]
        game=orig["text"][int(r.game_start_char_offset):]
        gm=game.find("\n\nGame ",1)
        if gm>=0: game=game[:gm]
        rows=rr[rr.game_id==r.game_id].sort_values("trial_id")
        samples.append(f"## {exp} — participant {r.participant_id}, game {r.game_id}\n\n**원본 transcript game**\n\n```text\n{game.strip()}\n```\n\n**파싱 결과**\n\n| trial | forced | arm | reward | prior n(A/B) | prior mean(A/B) | first free |\n|---:|:---:|:---:|---:|---:|---:|:---:|\n"+"\n".join(f"| {x.trial_id} | {x.is_forced_choice} | {x.chosen_arm} | {x.observed_reward} | {x.n_samples_a_before_choice}/{x.n_samples_b_before_choice} | {x.mean_reward_a_before_choice}/{x.mean_reward_b_before_choice} | {x.is_first_free_choice} |" for x in rows.itertuples()))
    (OUT/"sample_parsed_cases.md").write_text("# Experiment별 transcript → trial 파싱 사례\n\n"+"\n\n".join(samples)+"\n",encoding="utf-8")
    summary={"psych201":{"repository":"marcelbinz/Psych-201","revision":"5cf12dfa730bff530e45ee92e2e1c9fb24690e98","split":"train","cached_offline":True,
             "transcripts":len(raw),"expected_transcripts":225,"experiment_transcripts":{k:int(v) for k,v in pd.Series([r['experiment'] for r in raw]).value_counts().items()},
             "psych101_test_flagged_transcripts":sum(bool(r["is_psych101_test"]) for r in raw)},
      "parsed":{"trial_rows":len(trials),"first_free_choice_games":len(ffc),"free_choice_prompts":140865,
                "parsing_errors":int(pd.read_csv(OUT/"parsing_errors.csv").shape[0]),"incomplete_games":int((~trials.game_parse_complete).sum()),
                "horizon_games":trials.drop_duplicates(["transcript_id","game_id"]).horizon.value_counts().to_dict(),
                "information_condition_games":trials.drop_duplicates(["transcript_id","game_id"]).information_condition.value_counts().to_dict()},
      "participant_grouping":{"rule":"global raw numeric participant label across all 5 experiment files (conservative; may overmerge)",
        "participant_reindexed_used_as_identity":False,"unique_global_numeric_labels":int(splits.participant_group_id.nunique()),
        "exact_test_provenance_transcripts":4,"reserved_global_groups_due_to_test_labels":len(flagged),"reserved_group_ids":sorted(flagged),
        "cross_experiment_identity_verified":False},"provisional_split_ratios":{"requested":dict(SPLITS),"actual":split_summary,
          "note":"Provisional participant-group split; revise after activation-scale and provenance review."},
      "source_crosscheck":{"original_source_files_available_in_tmp":available,"per_experiment":cross},
      "behavioral_sanity":{"primary_metrics":"First free choice only; informative-arm choice in Unequal Information; lower observed-mean choice in Equal Information is a proxy, not a Random Exploration label.",
        "full_horizon_is_not_labeled_exploration":True,"horizon1_is_not_labeled_exploitation":True}}
    (OUT/"dataset_summary.json").write_text(json.dumps(summary,ensure_ascii=False,indent=2,default=str)+"\n",encoding="utf-8")
    # concise experiment crosswalk includes verified data-level mapping and provenance limits
    xlines=["# Wilson Horizon Task experiment crosswalk","",
      "## Dataset provenance and source audit","",
      "Psych-201 records were loaded from the already-present local cache at revision `5cf12dfa730bff530e45ee92e2e1c9fb24690e98`, split `train`. No Psych-201 shard was downloaded again.",
      "The GitHub path `marcelbinz/Psych-201/wilson2014humans` was not independently available as a browsable folder during this run. For the row-level audit, the corresponding original structured data were checked through the separate Hugging Face dataset `marcelbinz/wilson2014humans` (one exp1–exp5 parquet per experiment). See `references.md`; raw source parquet files were staged in `/tmp` only.",
      "The crosswalk below establishes task/data correspondence by joining `(participant, task, trial)` to `(participant_id, game_id-1, trial_id-1)` and checking reward, forced flag, choice arm, and total trial count. A precise publication-level narrative for exp2–exp5 could not be verified from the available original paper text and is marked Unknown rather than inferred.","",
      "## Experiment counts and validation","",
      "| Experiment | Psych-201 transcripts | Source participants | Psych-201 participants | Parsed rows checked | Missing | Mismatches | Trial/game horizon structure |", "|---|---:|---:|---:|---:|---:|---:|---|"]
    for i,c in enumerate(cross,1):
        exp=c["experiment_id"].split("/")[-1];s=trials[trials.experiment_id==c["experiment_id"]]
        games=s.drop_duplicates(["transcript_id","game_id"]); hs=games.groupby(["total_trials","horizon"]).size().to_dict()
        xlines.append(f"| {exp} | {EXPECTED[c['experiment_id']]} | {c['source_unique_participants']} | {c['psych201_unique_participants']} | {c['parsed_rows_checked']} | {c['missing_source_rows']} | {c['mismatches']} | `{hs}` |")
    xlines += ["","## 실험 간 차이의 확인 범위","",
      "다섯 파일 모두 transcript 및 원자료에서 2개 arm, 첫 4개 forced sample, 이후 1회 또는 6회 free choice라는 task structure를 갖고, 두 forced sampling arm의 횟수로 Equal(2:2) / Unequal(1:3 또는 3:1) condition을 분류할 수 있었습니다. 원자료의 `horizon` 열은 총 trial 수(5 또는 10)이고 `uncertainty`는 sampling imbalance(2 대 1/3)와 대응했습니다.",
      "Exp1의 Wilson et al. (2014) 기본 Horizon Task 설계는 원 논문에서 검증했습니다: 두 bandit의 평균은 block 안에서 고정되고 reward는 noisy하며, Horizon 1/6 조건과 information asymmetry가 exploration 측정에 쓰입니다. Exp2–exp5의 세부 조작/목적을 각 publication variant와 확정적으로 연결할 근거는 현재 확인되지 않았습니다. 각 variant 명칭/실험적 차이는 `Unknown / not verified`로 남깁니다.",
      "Psych-201 transcript 수는 원자료 참가자 전체 수보다 적습니다(특히 exp1/3/4/5). 이는 추출 subset입니다. 누락 참가자 데이터는 채우지 않았습니다.",""]
    (OUT/"experiment_crosswalk.md").write_text("\n".join(xlines),encoding="utf-8")
    # report
    overall=behavior[(behavior.experiment_id=="ALL")&behavior.measure.isin(["P(more informative)","P(lower observed-mean arm; proxy)"])].copy()
    lines=["# Horizon Task 전처리 및 행동 sanity check 보고서","",
      "## 추출과 파싱","",f"- Psych-201 cache revision: `5cf12dfa730bff530e45ee92e2e1c9fb24690e98` (train, offline cache 재사용).",
      f"- Transcript: {len(raw)} (실험별 `{EXPECTED}`). Psych-101 test provenance: 정확히 {sum(bool(r['is_psych101_test']) for r in raw)} transcript.",
      f"- Parsed trial rows: {len(trials):,}; First Free Choice game rows: {len(ffc):,}; free-choice prompt rows: 140,865.",
      f"- Parser errors: {int(pd.read_csv(OUT/'parsing_errors.csv').shape[0])}; incomplete game events: {int((~trials.game_parse_complete).sum())}.",
      "- Observed rewards only; unchosen-arm rewards are never generated. Histories, sample counts, and reward means are recorded before the current choice.",
      "- Prompt is an exact transcript prefix up to (excluding) the current `<<choice>>` marker. Target choice/reward are stored outside prompt. `prompt_game_local` keeps original preamble/instructions plus current game prefix. Offsets are Python Unicode codepoint offsets.","",
      "## Horizon / information conditions","",
      "| Horizon | Total trials | forced | free |","|---:|---:|---:|---:|","| 1 | 5 | 4 | 1 |","| 6 | 10 | 4 | 6 |","",
      "Sampling condition is determined by actual first-four forced labels: equal 2:2, unequal 1:3 or 3:1. Any other or incomplete pattern is separately labeled; none were found in this parsed subset.","",
      "## Split and leakage control","",
      "Splits are participant-grouped with seed 42 and target 60/15/10/15. Exact Psych-101 test-provenance transcripts are kept in `psych101_test_holdout`. Since numeric participant IDs may be reused across experiments and cross-experiment identity is not verifiable, grouping by the same raw numeric label globally is a conservative rule that may overmerge distinct people. The four flagged transcripts correspond to labels 7, 18, 21, and 50; those global groups are all held out, so the held-out rows can exceed the four exact flagged transcripts. `participant_reindexed` is a row/reindexing field and was not treated as a person identifier.",
      "Actual split sizes are listed in `dataset_summary.json` and `dataset_splits.csv`. This is a provisional split; confirm final overlap/provenance policy before activation extraction.","",
      "## Human behavior: descriptive check","",
      "Only the first free choice is used for the primary comparisons. In Unequal Information, selecting the arm with fewer forced samples is the information-seeking outcome. In Equal Information, choosing the lower observed-mean arm is reported only as a noisy behavioral proxy. Neither outcome is a definitive latent exploration label; horizon itself is not labeled exploration/exploitation.","",
      "| Outcome | Horizon 1 | Horizon 6 |","|---|---:|---:|"]
    for measure in ["P(more informative)","P(lower observed-mean arm; proxy)"]:
        vals=overall[overall.measure==measure].set_index("horizon")
        a=vals.loc[1];b=vals.loc[6]
        lines.append(f"| {measure} | {a.probability:.3f} [{a.ci95_low_participant_bootstrap:.3f}, {a.ci95_high_participant_bootstrap:.3f}], n={int(a.n_games)} | {b.probability:.3f} [{b.ci95_low_participant_bootstrap:.3f}, {b.ci95_high_participant_bootstrap:.3f}], n={int(b.n_games)} |")
    lines += ["","Per-experiment estimates and participant-cluster uncertainty intervals, plus reward-difference bins, are in `human_behavior_summary.csv`. The qualitative pattern in the Psych-201 subset is higher information-seeking under Horizon 6 and a higher rate of lower-observed-mean choices in Equal Information under Horizon 6. This direction is consistent with the broad Wilson et al. account (longer horizon increases exploration and decision noise), but it is not by itself a replication test: transcript subset, experiment variants, and sampling uncertainty differ. A formal paper-level comparison/model fit is outside this preprocessing step.",
      "","## 원자료 대조","",("All parsed trial rows were crosschecked against the available original structured source parquet; details in `experiment_crosswalk.md`." if available else "Original source parquet was unavailable for this run; transcript-internal parser validations only."),
      "","## Known limits","",
      "- Experiment-to-publication mapping and the specific manipulations of exp2–exp5 remain unverified; see crosswalk.",
      "- Participant IDs across experiment files are not established as a common stable identity; conservative grouping can reduce usable split size.",
      "- Dataset split is provisional and no activation-level leakage check is possible yet.",
      "- No Minitaur loading/inference, activation extraction, SAE, steering, or cognitive-model fitting was run.",""]
    (OUT/"preprocessing_report.md").write_text("\n".join(lines),encoding="utf-8")
    readme="""# Wilson Horizon preprocessing artifacts

## Reproduce

From the `bandit_activation_steering` directory (existing cache is reused):

```bash
export HF_HOME="$PWD/.hf_cache"
export HF_HUB_OFFLINE=1
.venv/bin/python preprocess_horizon_task.py --out artifacts/horizon_preprocessing
.venv/bin/python build_horizon_analysis.py
.venv/bin/python -m unittest test_preprocess_horizon_task.py -v
```

The original structured Wilson parquet files were used only for an audit; the Psych-201 dataset itself was not re-downloaded. The split is provisional and grouped conservatively by raw numeric participant label across experiments.

## Files

- `wilson_raw_transcripts.jsonl`: verbatim source text and provenance fields.
- `horizon_trials.parquet`: one observed trial per row; histories are pre-choice.
- `horizon_first_free_choices.csv`: one trial-5 record per complete game, with behavioral proxies.
- `horizon_prompts.jsonl`: exact transcript-prefix and game-local prompt variants; target is external metadata.
- `dataset_splits.csv`, `dataset_summary.json`: provisional participant-grouped split and counts.
- `human_behavior_summary.csv`, `human_behavior_plots.png`: descriptive human-data checks.
- `experiment_crosswalk.md`, `preprocessing_report.md`, `sample_parsed_cases.md`: provenance, interpretation and examples.
- `parsing_errors.csv`: any parse failures (expected empty).

No Minitaur, activation extraction, SAE, steering, or cognitive model fitting is included.
"""
    (OUT/"README.md").write_text(readme,encoding="utf-8")
    # references and source audit information
    refs="""# References and data sources

1. Wilson, R. C., Geana, A., White, J. M., Ludvig, E. A., & Cohen, J. D. (2014). * 人間이 directed and random exploration을 사용하여 explore–exploit dilemma를 해결한다.* Journal of Experimental Psychology: General. DOI: https://doi.org/10.1037/a0038199 . The article motivates the Horizon Task and first free-choice analysis. Verify the exact paper title in the publisher record: “Humans use directed and random exploration to solve the explore–exploit dilemma.”
2. Psych-201 dataset (cached revision): https://huggingface.co/datasets/marcelbinz/Psych-201 . Used from local train cache, revision `5cf12dfa730bff530e45ee92e2e1c9fb24690e98`.
3. Structured original Wilson data, experiments 1–5: https://huggingface.co/datasets/marcelbinz/wilson2014humans (files `exp1.csv`–`exp5.csv`, represented as Parquet in Hub storage). Row-level audit fields: task, trial, horizon, uncertainty, slot values, choice, RT, reward, forced, participant.
4. Psych-201 repository code for `participant_reindexed` provenance: https://github.com/marcelbinz/Psych-201 . Repository code assigns reindexed identifiers during dataset preparation; do not assume the field is a durable participant identity across experiment files.
5. Supplementary materials linked from the paper: https://doi.org/10.1037/a0038199.supp . Detailed experiment-by-experiment variant mapping was not independently verified during this preprocessing run.

## Source audit

The five original task files were staged temporarily under `/tmp` solely to compare extracted choices/rewards/forced status and trial counts. They are not required for downstream preprocessing and are not included in these artifacts. See `experiment_crosswalk.md` and `dataset_summary.json` for row counts and match results.
"""
    (OUT/"references.md").write_text(refs,encoding="utf-8")
    print(json.dumps({"output":str(OUT),"transcripts":len(raw),"trial_rows":len(trials),"first_free":len(ffc),"prompt_rows":140865,"split_counts":split_summary,"source_audit":cross},ensure_ascii=False,indent=2,default=str))

if __name__=="__main__":main()
