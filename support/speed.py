import json,time,statistics,os
from pathlib import Path
from support_api import runtime,generate,verify_candidate,expected,validate
texts=['How do I get a copy of my invoice?','Where is my refund?','Where is my order?','I forgot my password','How can I request a refund?','I need to cancel my order']
def timed(fn,*args):
    start=time.perf_counter()
    out=fn(*args)
    return out,round(time.perf_counter()-start,4)
if __name__=='__main__':
    _,loadtime=timed(runtime)
    print("load",loadtime,flush=True)
    verify_candidate(texts[0],expected(texts[0]))
    generate(texts[0])
    rows=[]
    for i,t in enumerate(texts):
        y=expected(t)
        if i%2:
            a,ta=timed(verify_candidate,t,y)
            b,tb=timed(generate,t)
        else:
            b,tb=timed(generate,t)
            a,ta=timed(verify_candidate,t,y)
        rows.append(dict(text=t,greedy=tb,verify=ta,greedy_ok=validate(t,b),verify_ok=validate(t,a)))
        print(rows[-1],flush=True)
        Path('speed.json').write_text(json.dumps(dict(load_seconds=loadtime,rows=rows),indent=2))
    print([statistics.median(r[k] for r in rows) for k in ['greedy','verify']])
