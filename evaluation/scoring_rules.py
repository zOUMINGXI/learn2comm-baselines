import argparse,ast,concurrent.futures,json,os,re,subprocess,sys,time
from pathlib import Path
P=Path(__file__).resolve().parent.parent;D=P/'data'
def score(a):
 from math_verify import parse,verify
 from evalplus.sanitize import sanitize
 from score import literal_correct_linear as literal_correct
 raw=[json.loads(x)for x in a.data.read_text().splitlines()];rr={r['task_id']:dict(r,gold=r.get('gold_literal',r.get('gold_math')),test=r.get('official_plus_test'))for r in raw};outs=[];labels=set()
 for f in a.samples:
  z=json.loads(f.read_text());assert z['optimizer_steps']==0;labels.add(z['model']);outs+=z['rows']
 assert len(labels)==1
 assert len(outs)==1718 and {o['task_id']for o in outs}==set(rr), 'Incomplete/duplicated official benchmark results'
 def one(o):
  r=rr[o['task_id']];b=r['benchmark'];t=o['text'];err=None
  if b=='CruxEval-O':ok=literal_correct(t,ast.literal_eval(r['gold']))
  elif b=='MBPP+':
   code=sanitize(t,entrypoint=r['entrypoint'])
   try:
    q=subprocess.run([sys.executable,'-c',code+'\n'+r['test']],stdout=subprocess.PIPE,stderr=subprocess.PIPE,timeout=20,env=dict(os.environ,OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1'));ok=q.returncode==0;err=q.stderr.decode(errors='replace')[-300:]if not ok else None
   except subprocess.TimeoutExpired:ok=False;err='20s timeout'
  else:
   try:gold=parse(r['gold']);pred=parse(t);ok=bool(gold and pred and verify(gold,pred))
   except Exception as e:raise RuntimeError(('Math scorer infrastructure failure',r['task_id'])) from e
  return dict(o,correct=int(ok),scorer_error=err)
 code_outs=[o for o in outs if o['benchmark'] in ['CruxEval-O','MBPP+']]
 with concurrent.futures.ThreadPoolExecutor(max_workers=8)as ex:detail=list(ex.map(one,code_outs))
 # Math-Verify uses signal.alarm; call on the main thread.
 detail += [one(o)for o in outs if o['benchmark'] in ['MATH-500','AMC23']]
 summary={b:{'correct':sum(x['correct']for x in detail if x['benchmark']==b),'n':sum(x['benchmark']==b for x in detail),'output_tokens':sum(x['output_tokens']for x in detail if x['benchmark']==b),'length_stops':sum(x['finish']=='length'for x in detail if x['benchmark']==b)}for b in ['CruxEval-O','MBPP+','MATH-500','AMC23']}
 result={'time':time.time(),'scope':'Official full benchmark pass@1; one frozen capability checkpoint, four separate results, no retries','summary':summary,'details':detail,'optimizer_steps':0}
 a.output.parent.mkdir(parents=True,exist_ok=True);a.output.write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(summary),flush=True)

if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--samples',nargs='+',type=Path,required=True);p.add_argument('--data',type=Path,default=D/'rows.jsonl');p.add_argument('--output',type=Path,required=True);a=p.parse_args();score(a)
