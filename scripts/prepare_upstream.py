import argparse,json,subprocess
from pathlib import Path
root=Path(__file__).resolve().parents[1]
p=argparse.ArgumentParser();p.add_argument('method',choices=['absolute_zero','r_zero','agent0'])
a=p.parse_args();item=json.loads((root/'configs/upstream.json').read_text())[a.method]
target=root/'vendor'/a.method;target.parent.mkdir(exist_ok=True)
if target.exists():raise SystemExit(f'{target} exists. Preserve local changes and use a fresh directory.')
subprocess.run(['git','clone','--no-checkout',item['repo'],str(target)],check=True)
subprocess.run(['git','-C',str(target),'checkout','--detach',item['commit']],check=True)
print('Pinned checkout:',target/item.get('subdir',''))
print('Use its README for native environment/training. Read docs/TRAINING.md for adaptation.')
