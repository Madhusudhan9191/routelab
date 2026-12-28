import json,time,os
from pathlib import Path
from collections import Counter
from data import split,POLICY
import guard,legacy_guard
from support_api import draft,Message
os.environ['ROUTELAB_MODE']='verify'
test=split()[2]
records=[]
for i,(t,y) in enumerate(test):
    start=time.perf_counter()
    candidate=guard.expected(t.strip())
    old=legacy_guard.expected(t.strip())
    d=draft(Message(text=t))
    ok=d['status']=='validated'
    records.append(dict(id=i,expected=y,legacy=old,candidate=candidate,status=d['status'],intent=d['intent'],
       correct=bool(ok and d['intent']==y and d['reply']==POLICY[y]),elapsed_ms=round((time.perf_counter()-start)*1000,2)))
    if (i+1)%10==0:
        Path("cpu_eval.json").write_text(json.dumps(records,indent=2))
        print(i+1,Counter(r["status"] for r in records),flush=True)
print('incorrect',sum(r['status']=='validated' and not r['correct'] for r in records))
