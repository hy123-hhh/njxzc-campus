"""Synchronize verified names/floors into the cockpit, and check the offline catalog."""
import argparse,json,math,re
from pathlib import Path

root=Path(__file__).resolve().parent.parent
def read(p):return (root/p).read_text(encoding='utf8')
def compact(data):return json.dumps(data,ensure_ascii=False,separators=(',',':'))
def extract(source, name):
 return json.loads(re.search(r'const '+name+r'\s*=\s*([^\n]*);',source)[1])
def replace(source,name,obj):
 source,n=re.subn(r'const '+name+r'\s*=\s*\{[^\n]*\};',lambda _: 'const '+name+' = '+compact(obj)+';',source)
 assert n==1,name
 return source
truth=json.loads(read('data/dorm_shapes.json'))
b=truth['buildings']; centers=truth['center_to_id']
assert len(b)==len(centers)==35 and set(centers.values())==set(b)
source=read('docs/离线预览.html')
ids=extract(source,'dormIds'); names=extract(source,'trialDormLabels')
r={k: names[v]['text'] for k,v in ids.items()}
assert set(r)==set(centers) and all(r[k]==b[v]['name'] for k,v in centers.items())
expected={k:[v['floors'],v['outline']] for k,v in sorted(b.items())}
n={k:v['name'] for k,v in b.items()}
n.update(json.loads(read('data/scene_labels.json'))['teaching_groups'])
n['building_025f']='中心报告厅'
index=read('index.html')
a=argparse.ArgumentParser(); a.add_argument('--sync',action='store_true');args=a.parse_args()
if args.sync:
 index=replace(replace(index,'dorms',expected),'sceneNames',n)
 (root/'index.html').write_text(index,encoding='utf8')
assert extract(index,'dorms')==expected and extract(index,'sceneNames')==n
print('[ok] 35 栋宿舍；正式和离线名字一致，未核实楼层保持空值。')
