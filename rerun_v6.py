"""Print or execute the small, controlled v6 experiment matrix.
No training unless --execute is explicitly passed. Original runs/ untouched.
"""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import re
import shlex
import subprocess
import sys

ROOT = Path(__file__).resolve().parent

def snn(name, *flags):
    return name, 'train.py', list(flags)

def ann(name, *flags):
    return name, 'ann_activation.py', list(flags)

CLIP = [snn(f'linear_{jump}_{cap}', '--f-shape', 'linear', '--pi', '1', '--amp-cap', value,
            '--jump-rule', jump, '--reset', 'zero')
        for jump in ('legacy', 'f0') for cap, value in [('cap1','1'), ('uncapped','inf')]]
CLIP += [snn('linear_f0_cap1_ste', '--f-shape','linear','--pi','1','--amp-cap','1','--reset','zero','--cap-grad','ste')]
CONTROL = [snn(f'{neuron}_{reset}', '--neuron', 'lif' if neuron=='binary' else 'v5',
               '--f-shape','sigmoid','--reset',reset)
           for neuron in ('binary','sigmoid') for reset in ('zero','subtract')]
CONTROL += [snn(f'sigmoid_zero_{gm}', '--f-shape','sigmoid','--reset','zero','--grad-mode',gm)
            for gm in ('branch','gate','sig')]
REPAIR = [snn('tanh_const_zero', '--f-shape','tanh_const','--f-const','0.5','--reset','zero'),
          ann('ann_hhtanh_full', '--act','hhtanh_full')]
SQUARE = [snn('square_const_'+name, '--f-shape','square_const','--f-const',c,'--reset','zero')
          for name,c in [('0521','0.521'),('1740','1.740')]]
JUMP = [snn('affine_b'+name, '--f-shape','affine','--f-a','1','--f-const',b,'--reset','zero')
        for name,b in [('0','0'),('001','0.01'),('01','0.1'),('05','0.5'),('1','1')]]
CIFAR = [snn(f'cifar_{neuron}_{reset}_s{scale.replace(".","")}', '--dataset','cifar10','--input-scale',scale,
             '--neuron','lif' if neuron=='binary' else 'v5','--f-shape','sigmoid','--reset',reset)
         for scale in ('0.3','0.5') for neuron in ('binary','sigmoid') for reset in ('subtract',)]
LATENCY = [snn(f'{neuron}_sub_T{t}', '--neuron','lif' if neuron=='binary' else 'v5', '--f-shape','sigmoid', '--reset','subtract','--T',str(t))
           for t in (1,4,25) for neuron in ('binary','sigmoid')]
PHASES = {'clip':CLIP,'control':CONTROL,'repair':REPAIR,'core':CLIP+CONTROL+REPAIR,
          'square':SQUARE,'jump':JUMP,'cifar':CIFAR,'latency':LATENCY}

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--phase',choices=PHASES,default='clip')
    p.add_argument('--seeds',type=int,nargs='+',default=[0])
    p.add_argument('--split-seed',type=int,default=0)
    p.add_argument('--device',default='cuda')
    p.add_argument('--hidden',type=int,default=1000)
    p.add_argument('--epochs',type=int,default=15)
    p.add_argument('--batch-size',type=int,default=128)
    p.add_argument('--tag',default='standard',help='New tag for intentional retries or changed settings')
    p.add_argument('--only',nargs='+',help='Exact case names from a printed plan')
    p.add_argument('--execute',action='store_true')
    a=p.parse_args()
    if not re.fullmatch(r'[A-Za-z0-9_-]+',a.tag): p.error('invalid tag')
    if min(a.hidden,a.epochs,a.batch_size)<=0: p.error('positive sizes required')
    cases=PHASES[a.phase]
    if a.only:
        missing=set(a.only)-{c[0] for c in cases}
        if missing: p.error(f'unknown cases: {sorted(missing)}')
        cases=[c for c in cases if c[0] in a.only]
    base=ROOT/'runs_v6'/a.tag
    if a.execute:
        import torch
        if a.device.startswith('cuda') and not torch.cuda.is_available():
            p.error('CUDA/ROCm unavailable: check PyTorch, or explicitly use --device cpu')
    print(f'{len(cases)*len(a.seeds)} runs | phase={a.phase} | '+('EXECUTE' if a.execute else 'PLAN ONLY'),flush=True)
    failed=[]
    for seed in a.seeds:
        for name,entry,flags in cases:
            stem=f'{name}_seed{seed}'
            dest=base/stem
            common=['--device',a.device,'--hidden',str(a.hidden),'--epochs',str(a.epochs),'--seed',str(seed),'--split-seed',str(a.split_seed),'--loader-seed',str(seed)]
            if entry=='train.py':
                artifact=dest/'summary.json'
                ckpt=dest/'best.pt'
                cmd=[sys.executable,entry,'--T','2','--batch-size',str(a.batch_size),'--out-dir',str(dest),*common,*flags]
            else:
                artifact=dest/'summary.json'
                ckpt=dest/'summary.pt'
                cmd=[sys.executable,entry,'--batch',str(a.batch_size),'--json-out',str(artifact),*common,*flags]
            print(f'\n[{stem}] '+shlex.join(cmd),flush=True)
            if not a.execute: continue
            if artifact.is_file() and ckpt.is_file():
                # Prevent mixing configurations under a reused tag.
                old=json.loads(artifact.read_text())['args']
                expected={'hidden':a.hidden,'epochs':a.epochs,'seed':seed,'split_seed':a.split_seed,
                          'device':a.device,'batch_size' if entry=='train.py' else 'batch':a.batch_size}
                if any(old.get(k)!=v for k,v in expected.items()):
                    failed.append(stem+' (configuration differs; use new --tag)')
                else: print('Already completed; skip.',flush=True)
                continue
            if dest.exists() and any(dest.iterdir()):
                failed.append(stem+' (incomplete existing run; use new --tag)');continue
            log=base/'logs'/f'{stem}.log';log.parent.mkdir(parents=True,exist_ok=True)
            with log.open('w',encoding='utf-8') as fh:
                proc=subprocess.Popen([cmd[0],'-u',*cmd[1:]],cwd=ROOT,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,encoding='utf-8',errors='replace')
                for line in proc.stdout:
                    print(line,end='',flush=True);fh.write(line);fh.flush()
                rc=proc.wait()
            if rc or not artifact.exists(): failed.append(stem+f' (exit {rc}; see {log})')
    if failed:
        print('\nFailed/incomplete:\n'+'\n'.join(failed));return 1
    return 0

if __name__=='__main__':raise SystemExit(main())
