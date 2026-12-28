"""In-memory telemetry, no customer text stored."""
import time,json,torch
from collections import deque,Counter
from functools import lru_cache
from threading import Lock
from statistics import median
from pathlib import Path
from torch.nn.functional import normalize
from bank_api import runtime,embed

events=deque(maxlen=100)
lock=Lock()

@lru_cache(maxsize=1)
def params():
    return json.loads(Path('calibration.json').read_text()),torch.load('centers.pt',weights_only=True)

def decide(score,similarity,cfg):
    if similarity<cfg['threshold']:return 'possible_out_of_domain'
    if score<cfg['min_score']:return 'uncertain'
    return 'accepted'

@torch.inference_mode()
def assess(text):
    start=time.perf_counter()
    cfg,centers=params()
    tok,enc,block,head,labels=runtime()
    x=tok([text],return_tensors='pt',max_length=40,truncation=True)
    h=enc(**x).last_hidden_state.half().float()
    v=normalize((h*x.attention_mask.unsqueeze(-1)).sum(1))
    sim=float((v@centers.T).max())
    p,i=(head(embed(block,h,x.attention_mask))*10/cfg['temperature']).softmax(1)[0].max(0)
    score=float(p)
    status=decide(score,sim,cfg)
    ms=round(1000*(time.perf_counter()-start),2)
    with lock:events.append((status,int(i),ms))
    return dict(intent=labels[i] if status=='accepted' else None,status=status,
                action='route' if status=='accepted' else 'human_review',
                score=score,similarity=sim,latency_ms=ms)

def summary():
    with lock:rows=list(events)
    tv=None
    if len(rows)==100:
        a,b=[Counter(x[1] for x in window) for window in [rows[:50],rows[50:]]]
        tv=sum(abs(a[k]-b[k]) for k in a.keys()|b.keys())/100
    return dict(requests=len(rows),statuses=dict(Counter(x[0] for x in rows)),
                median_ms=median(x[2] for x in rows) if rows else None,
                prediction_tv=tv,calibration=params()[0])
