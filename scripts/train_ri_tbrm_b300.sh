#!/usr/bin/env bash
# Run inside an allocation of two B300s, using this repository's patched AReaL.
#
# Value source for train/fixed:
#   RI_TBRM_VALUE_SOURCE=sao    use the SAO critic in SAO_VALUE_DIR (default)
#   RI_TBRM_VALUE_SOURCE=mean   use PromptMeanValue / PromptValueModel checkpoint
#   RI_TBRM_VALUE_CHECKPOINT=   explicit value.pt path for non-sao sources
# Baseline for sao-token:
#   SAO_TOKEN_BASELINE=sao        frozen per-state V_SAO from SAO_VALUE_DIR (default)
#   SAO_TOKEN_BASELINE=reward_ref per-prompt reward_ref checkpoint in SAO_VALUE_DIR
set -euo pipefail
ROOT=$(cd "$(dirname "$0")/.." && pwd)
cd "$ROOT"
export SAO_WS=${SAO_WS:-$ROOT} AREAL_ROOT=${AREAL_ROOT:-$ROOT/vendor/AReaL}
export PYTHON=${PYTHON:-$AREAL_ROOT/.venv/bin/python}
action=${1:-train}
mode=$action
if [[ "$action" == render ]]; then mode=${2:-train}; fi
case "$mode" in
    train|fixed) marker=prepare_ri_tbrm_batch ;;
    sao) marker=; export SAO_CRITIC_K=2 ;;
    sao-token) marker=prepare_sao_token_batch ;;
    *) echo 'usage: train_ri_tbrm_b300.sh [render] [train|fixed|sao|sao-token]' >&2; exit 2 ;;
esac
export MODEL_ROOT=${MODEL_ROOT:?set MODEL_ROOT to the directory containing Qwen3-4B-Instruct-2507}
export ADMIN_API_KEY=${ADMIN_API_KEY:-local-sao}
export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0,1} NUM_GPUS=2
export STOP_RAY_AFTER=1
tag=${RUN_ID:-$(date +%Y%m%d_%H%M%S)}
out="$SAO_WS/experiments/b300-comparison/$action-$tag"
mkdir -p "$out"
export LOG_DIR="$out/logs"
"$PYTHON" - "$mode" "$out" "$tag" <<'PY'
import math, os, sys
from pathlib import Path
import yaml
mode, out, tag = sys.argv[1:]
name = 'sao' if mode in ('sao', 'sao-token') else 'ri_tbrm'
d = yaml.safe_load(Path(f'configs/phase2_hard_{name}.yaml').read_text(encoding='utf-8'))
d['cluster'].update(n_nodes=1,n_gpus_per_node=2)
d['actor']['backend']='fsdp:d1p1t1'
d['rollout']['backend']='vllm:d1p1t1'
d['trial_name']=f'b300-{mode}-{tag}'
d['total_train_steps']=1000
d['actor']['scheduling_spec'][0]['env_vars']={'NCCL_IB_DISABLE':'1'}
if mode == 'sao-token':
    beta = float(os.getenv('SAO_TOKEN_BETA', '0.002'))
    if not math.isfinite(beta) or beta <= 0:
        raise SystemExit('SAO_TOKEN_BETA must be positive and finite')
    baseline = os.getenv('SAO_TOKEN_BASELINE', 'sao')
    if baseline not in ('sao', 'reward_ref'):
        raise SystemExit('SAO_TOKEN_BASELINE must be sao or reward_ref')
    if not os.getenv('SAO_VALUE_DIR'):
        if baseline == 'sao':
            raise SystemExit('Set SAO_VALUE_DIR to the frozen SAO checkpoint for sao-token')
        raise SystemExit('Set SAO_VALUE_DIR to the stored reward_ref value checkpoint for sao-token')
    path = Path(os.environ['SAO_VALUE_DIR']).resolve()
    if baseline == 'sao':
        d['experiment_name'] = 'frozen-token-' + d['experiment_name']
        ri_tbrm = {'use_sao_value': True, 'value_checkpoint': str(path)}
    else:
        d['experiment_name'] = 'rewardref-token-' + d['experiment_name']
        ri_tbrm = {'use_sao_value': False, 'value_checkpoint': str(path)}
    d.pop('critic')
    d['actor'].update(sao_token=True, kl_ctl=beta, ri_tbrm=ri_tbrm)
    d['ref']['temperature'] = '${actor.temperature}'
elif name=='ri_tbrm':
    source=os.getenv('RI_TBRM_VALUE_SOURCE','sao')
    if source not in ('sao','prompt','mean'):
        raise SystemExit("RI_TBRM_VALUE_SOURCE must be sao, prompt, or mean")
    use_sao=source=='sao'
    if use_sao:
        path=Path(os.environ['SAO_VALUE_DIR']).resolve()
        d['experiment_name'] = 'suffix-' + d['experiment_name']
        d['rollout']['max_head_offpolicyness'] = 0
        d['actor']['attn_impl'] = d['ref']['attn_impl'] = 'flex_attention'
    else:
        default=Path(os.environ['SAO_VALUE_DIR'])/'value.pt' if 'SAO_VALUE_DIR' in os.environ else Path('value.pt')
        path=Path(os.getenv('RI_TBRM_VALUE_CHECKPOINT',default)).resolve()
    d['actor']['ri_tbrm'].update(use_sao_value=use_sao,learn_value_correction=mode!='fixed',value_checkpoint=str(path))
d['train_dataset']['path']=str(Path(os.getenv('MATH_DATA',Path(os.environ['SAO_WS'])/'data/gsm8k_hard')).resolve())
cfg=yaml.safe_dump(d,sort_keys=False)
for k in ('MODEL_ROOT','SAO_WS','ADMIN_API_KEY'):
    cfg=cfg.replace('${'+k+'}',os.environ[k])
Path(out,'train.yaml').write_text(cfg)
PY
if [[ "$action" == render ]]; then echo "$out/train.yaml"; exit 0; fi
if [[ -n "$marker" ]] && ! grep -q "$marker" "$AREAL_ROOT/areal/trainer/ppo/actor.py"; then
    echo 'Apply the AReaL patches with bash scripts/bootstrap_areal.sh' >&2
    exit 1
fi
"$PYTHON" - "$out/train.yaml" <<'PY'
import json, sys
from pathlib import Path
import torch
import yaml
assert torch.cuda.device_count()==2, 'Allocate two visible GPUs'
config = yaml.safe_load(Path(sys.argv[1]).read_text())['actor']
actor = Path(config['path'])
a=json.loads((actor/'config.json').read_text())
objective = config.get('ri_tbrm')
if objective and objective['use_sao_value']:
    checkpoint = Path(objective['value_checkpoint'])
    v=json.loads((checkpoint/'config.json').read_text())
    assert all(v.get(k)==a.get(k) for k in ('model_type','hidden_size','num_hidden_layers','vocab_size')), 'Use the trained critic from the matching Qwen3-4B SAO experiment'
elif objective:
    from sao.tbrm import load_prompt_value_model
    checkpoint = Path(objective['value_checkpoint'])
    value,meta=load_prompt_value_model(checkpoint)
    value.assert_frozen()
    assert meta.get('frozen') is True and meta.get('trainer_optimizer_includes_value') is False
    assert abs(float(meta['beta'])-config['kl_ctl'])<1e-12, 'Value checkpoint beta must match the training beta'
    print('PROMPT_VALUE_OK',checkpoint,type(value).__name__)
PY
if [[ ! -e "${MATH_DATA:-$SAO_WS/data/gsm8k_hard}" ]]; then
    "$PYTHON" scripts/prepare_math.py --output "${MATH_DATA:-$SAO_WS/data/gsm8k_hard}"
fi
bash scripts/launch_experiment.sh "$out/train.yaml" 2>&1 | tee "$out/train.log"
"$PYTHON" - "$out" <<'PY'
import sys,re,csv
from pathlib import Path
sys.path.insert(0,'scripts')
from extract_phase2_metrics import parse_series, ANSI
out=Path(sys.argv[1])
parts=re.split(r'Train step (\d+)/\d+ done\.',ANSI.sub('',(out/'train.log').read_text(errors='replace')))
acc={}
for step,txt in zip(parts[1::2],parts[2::2]):
    s=parse_series(txt)
    c=s.get('ppo_actor/correct_n_seqs',[])
    n=s.get('ppo_actor/incorrect_n_seqs',[])
    if len(c)==len(n)==1 and c[0]+n[0]>0:
        acc[int(step)]=100*c[0]/(c[0]+n[0])
rows=[(1,50,39.9,39.8,39.7),(951,1000,49.3,43.5,10.5)]
with (out/'comparison.csv').open('w') as f:
    w=csv.writer(f);w.writerow(['first_step','last_step','this_run_pct','historical_SAO_pct','historical_single_DIS_pct','historical_running_mean_pct'])
    for a,b,*history in rows:
        missing=set(range(a,b+1))-acc.keys()
        if missing: raise SystemExit(f'Missing online accuracy for {len(missing)} steps in {a}-{b}')
        w.writerow([a,b,sum(acc[i] for i in range(a,b+1))/(b-a+1),*history])
print((out/'comparison.csv').read_text())
PY
