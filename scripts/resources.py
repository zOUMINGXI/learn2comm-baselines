import argparse,csv,io,json,os,subprocess
def plan(rows,mode):
    mask=os.environ.get('CUDA_VISIBLE_DEVICES')
    if mask is not None:
        allowed={x.strip() for x in mask.split(',') if x.strip()}
        if any(not x.isdigit() for x in allowed):
            return dict(ready=False,mode=mode,devices=[],reason='UUID or scheduler-remapped CUDA mask: choose devices through the scheduler, then use evaluation/generate.py directly.')
        rows=[r for r in rows if str(r[0]).strip() in allowed]
    selected=[]
    floor=32*1024 if mode=='eval' else 80*1024
    for index,total,free in rows:
        total=float(total);free=float(free);usable=free-6144
        if free>=floor:
            selected.append(dict(index=str(index).strip(),total_mib=total,free_mib=free,
                vllm_gpu_memory_utilization=round(min(.90,usable/total),3)))
    selected.sort(key=lambda x:x['free_mib'],reverse=True)
    if mode=='eval':selected=selected[:1]
    elif len(selected)<2:selected=[]
    else:selected=selected[:8]
    if not selected:return dict(ready=False,mode=mode,reason='Insufficient free memory. Wait and replan.',devices=[])
    low=selected[0]['free_mib']<64*1024
    return dict(ready=True,mode=mode,devices=selected,
        CUDA_VISIBLE_DEVICES=','.join(s['index']for s in selected),
        max_model_len=8192,max_num_seqs=4 if low else 32,max_num_batched_tokens=8192,
        note='Snapshot only. BF16 and evaluation protocol stay fixed. Concurrent allocations can change.')
def main():
    p=argparse.ArgumentParser();p.add_argument('--mode',choices=['eval','train'],default='eval');a=p.parse_args()
    q=subprocess.run(['nvidia-smi','--query-gpu=index,memory.total,memory.free','--format=csv,noheader,nounits'],capture_output=True,text=True,check=True)
    print(json.dumps(plan(list(csv.reader(io.StringIO(q.stdout))),a.mode),indent=2))
if __name__=='__main__':main()
