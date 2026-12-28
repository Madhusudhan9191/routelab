"""Banking77 inference. Run in the banking directory."""
import json,time,statistics
from functools import lru_cache
import torch
from torch import nn
from fastapi import FastAPI
from pydantic import BaseModel,Field
from fit import adapt,embed
from encode import load,read

app=FastAPI(title="RouteLab · Banking77")
class Message(BaseModel):
    text:str=Field(min_length=1,max_length=500,pattern=r"\S")

@lru_cache(maxsize=1)
def runtime():
    tokenizer,model=load()
    block=model.encoder.layer[-1].requires_grad_(False)
    model.encoder.layer=model.encoder.layer[:-1]
    checkpoint=torch.load('attention.pt',weights_only=True)
    block=adapt(block)
    params=dict(block.named_parameters())
    assert set(checkpoint['adapter'])=={k for k,p in params.items() if p.requires_grad}
    for name,value in checkpoint['adapter'].items():
        params[name].data.copy_(value)
    head=nn.Linear(384,77)
    head.load_state_dict(checkpoint['head'])
    return tokenizer,model.eval(),block.eval(),head.eval(),json.load(open('categories.json'))

@torch.inference_mode()
def predict(texts):
    tok,model,block,head,labels=runtime()
    x=tok(texts,padding=True,truncation=True,max_length=40,return_tensors='pt')
    h=model(**x).last_hidden_state.half().float()
    return [labels[i] for i in head(embed(block,h,x.attention_mask)).argmax(1).tolist()]

@app.post('/intent')
def intent(message:Message):
    from reliability import assess
    with gate:
        return assess(message.text)

from fastapi.responses import FileResponse
from threading import Lock
gate=Lock()

@app.get("/",include_in_schema=False)
def home():
    return FileResponse("dashboard.html")

@app.get("/benchmark")
def benchmark():
    return FileResponse("benchmark.json")

@app.post("/compare")
def comparison(message:Message):
    from compare import compare
    with gate:
        return compare(message.text)

@app.post("/review-comparison")
def review_comparison(message:Message):
    from compare import compare
    with gate:
        from reliability import assess
        return dict(models=compare(message.text),decision=assess(message.text))

@app.get("/monitor")
def monitor():
    from reliability import summary
    return summary()

if __name__=='__main__':
    import sys
    sys.modules.setdefault("bank_api",sys.modules[__name__])
    if '--verify' in sys.argv:
        from fastapi.testclient import TestClient
        c=TestClient(app)
        assert c.post('/intent',json={'text':' '}).status_code==422
        texts=[t for t,y in read('test')[:25]]
        print('warmup',c.post('/intent',json={'text':texts[0]}).json())
        times=[]
        for t in texts:
            start=time.perf_counter()
            r=c.post('/intent',json={'text':t})
            assert r.status_code==200 and r.json()['status'] in ('accepted','uncertain','possible_out_of_domain')
            times.append(1000*(time.perf_counter()-start))
        out=dict(requests=len(times),median_ms=statistics.median(times),p95_ms=sorted(times)[23])
        with open('timings.json','w') as f:json.dump(out,f,indent=2)
        print(out)
    else:
        import uvicorn
        uvicorn.run(app,host='127.0.0.1',port=8771)
