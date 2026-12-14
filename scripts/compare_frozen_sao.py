"""Offline paired actor updates with exactly the same frozen SAO critic."""
import json
from pathlib import Path
import torch
from torch.nn.utils.rnn import pad_sequence
from transformers import AutoModelForCausalLM
from sao.frozen_critic import FrozenSAOValue
from sao.tbrm import ri_tbrm_components

def main():
    root = Path(__file__).resolve().parents[1] / 'artifacts'
    rows = [json.loads(s) for s in (root/'ri_tbrm_real/reference_rollouts_rescored.jsonl').read_text().splitlines()]
    train = [r for r in rows if r['split']=='train' and r['rollout_id'].endswith('-1')]
    valid = [r for r in rows if r['split']=='valid']
    model_path = train[0]['reference_model']
    beta = train[0]['beta']
    critic = FrozenSAOValue(root/'value_budget_g1/sao',beta).cuda()
    assert not any(p.requires_grad for p in critic.parameters())
    def batch(rr):
        prompts = [torch.tensor(r['prompt_token_ids'],device='cuda') for r in rr]
        tokens = [torch.cat([p,torch.tensor(r['response_token_ids'],device='cuda')]) for p,r in zip(prompts,rr)]
        ids = pad_sequence(tokens,batch_first=True)
        positions = torch.arange(ids.size(1),device='cuda')[None,:]
        lengths = torch.tensor([len(t) for t in tokens],device='cuda')[:,None]
        pl = torch.tensor([len(p) for p in prompts],device='cuda')[:,None]
        return dict(ids=ids,att=positions<lengths, mask=((positions>=pl-1)&(positions<lengths-1))[:,:-1],
                    prompt=positions<pl, reward=torch.tensor([r['reward'] for r in rr],device='cuda'))
    batches = [batch(train[i:i+4]) for i in range(0,len(train),4)]
    val = [batch(valid[i:i+4]) for i in range(0,len(valid),4)]
    def policy():
        return AutoModelForCausalLM.from_pretrained(model_path,dtype=torch.float32,attn_implementation='sdpa').cuda().eval()
    def forward(net,b):
        with torch.autocast('cuda',dtype=torch.bfloat16):
            logits = net(input_ids=b['ids'],attention_mask=b['att'],use_cache=False).logits[:,:-1].float()/train[0]['sampling_temperature']
        part=logits.logsumexp(-1)
        return logits.gather(-1,b['ids'][:,1:,None]).squeeze(-1)-part,part
    ref=policy()
    with torch.no_grad():
        for b in batches+val:
            b['ref']=forward(ref,b)
            b['v']=critic(b['ids'],b['prompt'])
    del ref
    dest=root/'frozen_sao_comparison'
    dest.mkdir(exist_ok=True)
    results={}
    for mode in ('fixed','correction'):
        actor=policy()
        opt=torch.optim.Adam(actor.parameters(),lr=1e-6)
        def score(b):
            return ri_tbrm_components(*forward(actor,b),*b['ref'],b['reward'],beta,b['v'],b['mask'],learn_value_correction=mode=='correction')
        @torch.no_grad()
        def summary():
            scores=[score(b) for b in val]
            # The loss is now mean((beta * residual)^2); recover the legacy
            # beta-scaled residual MSE for comparability with old reports.
            return dict(residual_mse=sum(x.item()/(beta**2) for x,_ in scores)/len(scores),
                        value_change_abs_mean=torch.cat([(m['value']-b['v']).abs() for (_,m),b in zip(scores,val)]).mean().item())
        before=summary()
        for b in batches:
            opt.zero_grad(set_to_none=True)
            loss,_=score(b)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(actor.parameters(),1)
            opt.step()
        after=summary()
        with torch.no_grad():
            anchor_delta=max((critic(b['ids'],b['prompt'])-b['v']).abs().max().item() for b in val)
        assert anchor_delta==0
        assert (after['value_change_abs_mean']==0)==(mode=='fixed')
        results[mode]=dict(before=before,after=after,anchor_delta=anchor_delta,steps=len(batches))
        actor.save_pretrained(dest/mode)
        del opt,actor,loss
    results['train_ids']=[r['rollout_id'] for r in train]
    results['response_tokens']=sum(len(r['response_token_ids']) for r in train)
    (dest/'metrics.json').write_text(json.dumps(results,indent=2))
    print(results['fixed'],results['correction'],results['response_tokens'])
if __name__=='__main__':
    main()
