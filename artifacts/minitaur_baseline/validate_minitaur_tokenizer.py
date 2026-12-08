#!/usr/bin/env python3
"""Tokenizer-only validation; does not import or download model weights/Transformers."""
import argparse,csv,hashlib,json,statistics
from collections import Counter,defaultdict
from pathlib import Path
from tokenizers import Tokenizer,__version__

HERE=Path(__file__).resolve().parent
ASSETS=HERE/'model_assets'
MODEL='marcelbinz/Llama-3.1-Minitaur-8B'
REV='7e784a8933931f4e8a6954aa0d8dae5f5b0b764d'
VARIANTS={
 'full_prefix':'full_prefix_prompt',
 'game_local':'game_local_prompt',
 'game_local_with_instructions':'game_local_with_instructions_prompt'}

def summary(values):
    v=sorted(values)
    if not v:return {'n':0}
    return {'n':len(v),'min':v[0],'p50':statistics.median(v),'mean':round(statistics.fmean(v),3),
      'p95':v[min(len(v)-1,int(.95*(len(v)-1)))],'max':v[-1]}

def write_rows(path,rows):
    with path.open('w',encoding='utf-8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--contexts',type=Path,default=HERE/'pilot_contexts_v2.csv');ap.add_argument('--out',type=Path,default=HERE)
    ap.add_argument('--expected-rows',type=int,default=400,help='Expected rows in the supplied pilot file (e.g. 390 after protected prompt suppression)');a=ap.parse_args()
    tokenizer=Tokenizer.from_file(str(ASSETS/'tokenizer.json'))
    config=json.loads((ASSETS/'config.json').read_text()); tok_config=json.loads((ASSETS/'tokenizer_config.json').read_text()); special=json.loads((ASSETS/'special_tokens_map.json').read_text())
    rows=list(csv.DictReader(a.contexts.open(encoding='utf-8',newline='')))
    if len(rows)!=a.expected_rows: raise ValueError(f'Expected {a.expected_rows} pilot rows; found {len(rows)}')
    ids=[r['unique_prompt_id'] for r in rows]
    if len(set(ids))!=a.expected_rows: raise ValueError('Pilot prompt IDs are not unique')
    label_data={}; lengths={v:[] for v in VARIANTS}; boundary=Counter(); roundtrip=Counter(); branch=Counter(); token_rows=[]
    choice_delimiter=' <<'
    delim=tokenizer.encode(choice_delimiter,add_special_tokens=False)
    closing_delimiter=tokenizer.encode('>>',add_special_tokens=False)
    bos=config.get('bos_token_id')
    probes={}
    for v,col in VARIANTS.items():
        for r in rows:
            prompt=r[col]; enc=tokenizer.encode(prompt,add_special_tokens=True); lengths[v].append(len(enc.ids))
            decoded=tokenizer.decode(enc.ids,skip_special_tokens=True)
            roundtrip[f'{v}_prompt_exact']+=int(decoded==prompt)
            if decoded!=prompt: roundtrip[f'{v}_prompt_mismatch']+=1
            if not enc.ids or enc.ids[0]!=bos: raise ValueError(f'BOS mismatch for {v} / {r["unique_prompt_id"]}: {enc.ids[:3]}')
            ca=r['candidate_continuation_arm_a']; cb=r['candidate_continuation_arm_b']
            ea=tokenizer.encode(ca,add_special_tokens=False); eb=tokenizer.encode(cb,add_special_tokens=False)
            join_a=tokenizer.encode(prompt+ca,add_special_tokens=True).ids
            join_b=tokenizer.encode(prompt+cb,add_special_tokens=True).ids
            stable_a=join_a==enc.ids+ea.ids; stable_b=join_b==enc.ids+eb.ids
            boundary[f'{v}_candidate_stable']+=int(stable_a)+int(stable_b)
            boundary[f'{v}_candidate_total']+=2
            roundtrip['candidate_exact']+=int(tokenizer.decode(ea.ids,skip_special_tokens=True)==ca)+int(tokenizer.decode(eb.ids,skip_special_tokens=True)==cb)
            roundtrip['candidate_total']+=2
            if tokenizer.decode(join_a,skip_special_tokens=True)==prompt+ca: roundtrip['joined_exact']+=1
            if tokenizer.decode(join_b,skip_special_tokens=True)==prompt+cb: roundtrip['joined_exact']+=1
            m=0
            while m<min(len(ea.ids),len(eb.ids)) and ea.ids[m]==eb.ids[m]:m+=1
            branch[f'{v}_divergence_index_{m}']+=1
            for label in {r['arm_a_original_label'],r['arm_b_original_label']}:
                e=tokenizer.encode(label,add_special_tokens=False)
                item={'token_ids':e.ids,'tokens':e.tokens,'n_tokens':len(e.ids),'roundtrip':tokenizer.decode(e.ids,skip_special_tokens=True)==label}
                if label in label_data and label_data[label]!=item: raise ValueError(f'inconsistent tokenization for label {label}')
                label_data[label]=item
            if v=='full_prefix' and r['unique_prompt_id'] not in probes:
                probes[r['unique_prompt_id']]={'prompt_token_ids_head':enc.ids[:12],'bos_token':enc.tokens[0],
                  'delimiter_ids':delim.ids,'delimiter_tokens':delim.tokens,'arm_a_tokens':ea.tokens,'arm_a_ids':ea.ids,
                  'arm_b_tokens':eb.tokens,'arm_b_ids':eb.ids,'branch_index':m,'candidate_boundary_stable':stable_a and stable_b}
    prompt_hash=hashlib.sha256((ASSETS/'tokenizer.json').read_bytes()).hexdigest()
    report={'status':'passed' if sum(v for k,v in boundary.items() if k.endswith('candidate_stable'))==sum(v for k,v in boundary.items() if k.endswith('candidate_total')) and not any(k.endswith('prompt_mismatch') for k in roundtrip) else 'failed',
      'model_repository_id':MODEL,'model_revision':REV,'weights_downloaded':False,'tokenizer_runtime':'tokenizers','tokenizers_version':__version__,
      'tokenizer_json_sha256':prompt_hash,'vocab_size':len(tokenizer.get_vocab()),'added_tokens_count':len(json.loads((ASSETS/'tokenizer.json').read_text()).get('added_tokens',[])),
      'config':{'model_type':config.get('model_type'),'architecture':config.get('architectures'),'hidden_size':config.get('hidden_size'),
        'num_hidden_layers':config.get('num_hidden_layers'),'num_attention_heads':config.get('num_attention_heads'),
        'num_key_value_heads':config.get('num_key_value_heads'),'max_position_embeddings':config.get('max_position_embeddings'),
        'bos_token_id':bos,'eos_token_id':config.get('eos_token_id'),'pad_token_id':config.get('pad_token_id')},
      'special_tokens_map':special,'tokenizer_config_flags':{k:tok_config.get(k) for k in ['add_bos_token','add_eos_token','bos_token','eos_token','pad_token','model_max_length']},
      'bos_check':f'all {len(rows)*len(VARIANTS):,} prompt encodings begin with configured BOS ID; candidate continuations encoded without BOS/EOS',
      'response_delimiter':{'opening':{'string':choice_delimiter,'ids':delim.ids,'tokens':delim.tokens},
        'closing':{'string':'>>','ids':closing_delimiter.ids,'tokens':closing_delimiter.tokens}},
      'arm_label_tokenization':label_data,'prompt_length_tokens_by_variant':{k:summary(v) for k,v in lengths.items()},
      'prompt_variants_checked':{k:len(rows) for k in VARIANTS},'prompt_roundtrip_counts':dict(roundtrip),
      'prompt_candidate_boundary_counts':dict(boundary),'candidate_first_divergence_counts':dict(branch),
      'candidate_decode_exact':roundtrip['candidate_exact']==roundtrip['candidate_total'],
      'candidate_boundary_stable_all':all(boundary[k]==boundary[k.replace('candidate_stable','candidate_total')] for k in boundary if k.endswith('candidate_stable')),
      'method_note':'This tokenizer-only validator computes byte-level tokenization, not model choice probabilities. No behavioral probability calculation is asserted as official.',
      'sample_encodings':dict(list(probes.items())[:4])}
    # Keep exact task choices and output concise by emitting aggregate statistics and a few examples.
    (a.out/'tokenizer_validation_report.json').write_text(json.dumps(report,indent=2,ensure_ascii=False)+'\n',encoding='utf-8')
    # Pick smoke contexts by shortest full-prefix token length, one in each 2x2 cell.
    full_lengths={r['unique_prompt_id']:len(tokenizer.encode(r['full_prefix_prompt'],add_special_tokens=True).ids) for r in rows}
    cells=defaultdict(list)
    for r in rows: cells[(r['horizon'],r['information_condition'])].append(r)
    smoke=[]; sixteen=[]
    for key,rs in sorted(cells.items()):
        ordered=sorted(rs,key=lambda r:(full_lengths[r['unique_prompt_id']],r['unique_prompt_id']))
        smoke.extend(ordered[:1]); sixteen.extend(ordered[:4])
    if len(smoke)!=4 or len({(r['horizon'],r['information_condition']) for r in smoke})!=4: raise ValueError('Smoke subset is not 2x2 balanced')
    write_rows(a.out/'smoke_test_contexts.csv',smoke); write_rows(a.out/'pilot_contexts_16.csv',sixteen)
    lens={r['unique_prompt_id']:full_lengths[r['unique_prompt_id']] for r in smoke}
    report['smoke_subset']={'rows':len(smoke),'one_per_cell':True,'selected_full_prefix_token_lengths':lens,
      'selection':'shortest full-prefix token length within each Horizon × Information cell; ties by unique_prompt_id'}
    (a.out/'tokenizer_validation_report.json').write_text(json.dumps(report,indent=2,ensure_ascii=False)+'\n',encoding='utf-8')
    print(json.dumps({'status':report['status'],'tokenizers_version':__version__,'token_lengths':report['prompt_length_tokens_by_variant'],
      'label_tokenization':label_data,'candidate_boundary_stable_all':report['candidate_boundary_stable_all'],'candidate_decode_exact':report['candidate_decode_exact'],
      'smoke_subset':report['smoke_subset']},indent=2,ensure_ascii=False))
    if report['status']!='passed' or not report['candidate_decode_exact'] or not report['candidate_boundary_stable_all']:
        raise SystemExit('Tokenizer validation failed; inspect tokenizer_validation_report.json')
if __name__=='__main__':main()
