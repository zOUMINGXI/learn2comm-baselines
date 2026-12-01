import argparse,csv,io,json,os,subprocess,sys,time
from pathlib import Path
from resources import plan
root=Path(__file__).resolve().parents[1]
p=argparse.ArgumentParser()
p.add_argument('--model-base',required=True);p.add_argument('--adapter');p.add_argument('--label',required=True)
p.add_argument('--output-dir',required=True,type=Path);p.add_argument('--seed',type=int,choices=[190321,190322,190323])
p.add_argument('--wait-seconds',type=int,default=0,help='Retry memory planning interval. Zero exits on insufficient memory.')
p.add_argument('--smoke-only',action='store_true');a=p.parse_args()
while True:
    q=subprocess.run(['nvidia-smi','--query-gpu=index,memory.total,memory.free','--format=csv,noheader,nounits'],capture_output=True,text=True,check=True)
    resources=plan(list(csv.reader(io.StringIO(q.stdout))),'eval')
    if resources['ready']:break
    if a.wait_seconds<=0:raise SystemExit(json.dumps(resources))
    print('Waiting for GPU memory',flush=True);time.sleep(a.wait_seconds)
a.output_dir.mkdir(parents=True,exist_ok=True)
sample=a.output_dir/('smoke.json' if a.smoke_only else 'samples.json')
if sample.exists():raise SystemExit(f'Output exists: {sample}. Use a new output directory.')
(a.output_dir/'resource_plan.json').write_text(json.dumps(resources,indent=2))
cmd=[sys.executable,str(root/'evaluation/generate.py'),'--data',str(root/'data/rows.jsonl'),
'--model-base',a.model_base,'--label',a.label,'--method','external_baseline','--output',str(sample),
'--gpu-memory-utilization',str(resources['devices'][0]['vllm_gpu_memory_utilization']),
'--max-num-seqs',str(resources['max_num_seqs']),'--max-num-batched-tokens','8192','--max-model-len','8192']
if a.adapter:cmd+=['--adapter',a.adapter]
if a.seed:cmd+=['--seed',str(a.seed)]
if a.smoke_only:cmd+=['--smoke-only']
subprocess.run(cmd,env=dict(os.environ,CUDA_VISIBLE_DEVICES=resources['CUDA_VISIBLE_DEVICES']),check=True)
if not a.smoke_only:
    subprocess.run([sys.executable,str(root/'evaluation/score.py'),'--samples',str(sample),
    '--output',str(a.output_dir/'scores.json')],env=dict(os.environ,CUDA_VISIBLE_DEVICES=''),check=True)
