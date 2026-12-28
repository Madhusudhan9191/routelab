from functools import lru_cache
from fastapi import FastAPI
from pydantic import BaseModel,Field
from backbone import ROOT,load,features,torch,LABELS
from typing import Literal
app=FastAPI(title="RouteLab")

class Ticket(BaseModel):
    text:str=Field(min_length=1,max_length=300)
    mode:Literal["base","rank2","int8_head"]="rank2"

@lru_cache(maxsize=1)
def runtime():
    return load(),torch.load(ROOT/"adapter.pt",weights_only=True)

@app.post("/route")
async def route(ticket:Ticket):
    engine,d=runtime()
    h,w=features(engine,[ticket.text])
    assert torch.allclose(w,d["w"])
    if ticket.mode=="rank2":
        w=w+d["b"]@d["a"]
    if ticket.mode=="int8_head":
        w=d["q"].float()*d["scales"]
    return {"category":LABELS[int((h@w.T).argmax())],"mode":ticket.mode}


from fastapi.responses import FileResponse
from time import perf_counter
import json

@app.get("/",include_in_schema=False)
def home():
    return FileResponse(ROOT/"index.html")

@app.get("/metrics")
def metrics():
    return json.loads((ROOT/"metrics.json").read_text())

class Comparison(BaseModel):
    text:str=Field(min_length=1,max_length=300,pattern=r"\S")

@app.post("/compare")
async def compare(ticket:Comparison):
    start=perf_counter()
    engine,d=runtime()
    ready=perf_counter()
    h,w=features(engine,[ticket.text])
    encoded=perf_counter()
    if not torch.allclose(w,d["w"]):
        raise RuntimeError("Incompatible adapter")
    heads={"base":w,"rank2":w+d["b"]@d["a"],"int8_head":d["q"].float()*d["scales"]}
    results={}
    for name,weight in heads.items():
        scores=(h@weight.T).softmax(-1)[0]
        t=perf_counter()
        for _ in range(200):
            (h@weight.T).softmax(-1)
        us=(perf_counter()-t)*5000
        results[name]=dict(category=LABELS[int(scores.argmax())],
                           scores=dict(zip(LABELS,scores.tolist())),head_us=us)
    return dict(load_ms=1000*(ready-start),shared_ms=1000*(encoded-ready),results=results)

if __name__=="__main__":
    import uvicorn
    uvicorn.run(app,host="127.0.0.1",port=8770)
