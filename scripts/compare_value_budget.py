"""Compare prompt calibration and SAO critic regression on one fixed rollout per training prompt."""
import argparse
import hashlib
import json
import time
from pathlib import Path

import torch
from transformers import AutoModel


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--rollouts', type=Path, required=True)
    parser.add_argument('--model', required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    rows = [json.loads(line) for line in args.rollouts.read_text().splitlines()]
    train = [row for row in rows if row['split'] == 'train' and row['rollout_id'].endswith('-0')]
    valid = [row for row in rows if row['split'] == 'valid']
    groups = {}
    for row in valid:
        groups.setdefault(row['prompt_id'], []).append(row)
    assert len({r['prompt_id'] for r in train}) == len(train)
    assert not set(groups).intersection(r['prompt_id'] for r in train)
    args.output.mkdir(parents=True, exist_ok=True)
    summary = {'train_prompts':len(train), 'train_response_tokens':sum(len(r['response_token_ids']) for r in train),
               'train_prompt_tokens':sum(len(r['prompt_token_ids']) for r in train),
               'valid_prompts':len(groups),'valid_responses':len(valid),'positive_train':sum(r['reward'] for r in train),
               'batch_size':4,'updates_per_batch':2,'rollout_ids':[r['rollout_id'] for r in train]}
    beta = train[0]['beta']
    assert all(r['beta']==beta for r in rows)
    for mode in ('sao','anchor'):
        torch.manual_seed(734)
        net = AutoModel.from_pretrained(args.model, dtype=torch.float32,attn_implementation='sdpa').cuda().eval()
        head = torch.nn.Linear(net.config.hidden_size,1,bias=False).cuda()
        torch.nn.init.zeros_(head.weight)
        params = list(net.parameters())+list(head.parameters())
        opt = torch.optim.Adam(params, lr=5e-6)
        def forward(batch):
            lengths = [len(r['prompt_token_ids'])+len(r['response_token_ids']) for r in batch]
            inputs = torch.zeros((len(batch),max(lengths)),device='cuda',dtype=torch.long)
            mask = torch.zeros_like(inputs,dtype=torch.bool)
            actions = torch.zeros_like(mask)
            first = []
            for i,(r,n) in enumerate(zip(batch,lengths)):
                p = len(r['prompt_token_ids'])-1
                inputs[i,:n] = torch.tensor(r['prompt_token_ids']+r['response_token_ids'],device='cuda')
                mask[i,:n] = True
                actions[i,p:n-1] = True
                first.append(p)
            with torch.autocast('cuda',dtype=torch.bfloat16):
                values = head(net(input_ids=inputs,attention_mask=mask,use_cache=False).last_hidden_state).squeeze(-1).float()
            return values,actions,first
        torch.cuda.synchronize()
        start = time.perf_counter()
        steps = 0
        for idx in range(0,len(train),4):
            batch = train[idx:idx+4]
            with torch.no_grad():
                old,_,_ = forward(batch)
            reward = torch.tensor([r['reward'] for r in batch],device='cuda')
            for _ in range(2):
                value,actions,first = forward(batch)
                if mode=='sao':
                    # gamma=lambda=1, terminal scoring, no KL; all actions target the return.
                    bounded = old + (value-old).clamp(-0.5,0.5)
                    err = torch.maximum((value-reward[:,None]).square(),(bounded-reward[:,None]).square())
                    loss = 0.5*err[actions].mean()
                else:
                    # The head predicts beta*v in reward units. Scale once at inference.
                    loss = 0.5*(value[range(len(batch)),first]-reward).square().mean()
                opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(params,1.0)
                opt.step()
                steps += 1
        torch.cuda.synchronize()
        seconds = time.perf_counter()-start
        result = []
        with torch.no_grad():
            for group in groups.values():
                value,_,first = forward(group[:1])
                result.append({'prompt_id':group[0]['prompt_id'],'prediction':value[0,first[0]].item(),
                               'mean_reward':sum(r['reward'] for r in group)/len(group)})
        mse = sum((r['prediction']-r['mean_reward'])**2 for r in result)/len(result)
        dest = args.output/mode
        net.save_pretrained(dest)
        torch.save({'head':head.state_dict(),'beta':beta,'output_units':'reward','mode':mode},dest/'value_head.pt')
        summary[mode] = dict(steps=steps,train_seconds=seconds,trainable_params=sum(p.numel() for p in params),
                             prompt_mse=mse,per_prompt=result)
        (args.output/'metrics.json').write_text(json.dumps(summary,indent=2))
        print(mode,steps,seconds,mse,flush=True)
        del params,opt,net,head,loss,value


if __name__ == '__main__':
    main()
