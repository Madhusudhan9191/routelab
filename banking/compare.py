import copy,json,time,statistics,io
from functools import lru_cache
from torch import nn
from bank_api import runtime,torch,embed,read
from pathlib import Path
from torch.ao.quantization import quantize_dynamic

@lru_cache(maxsize=1)
def engines():
    tok,encoder,last,head,labels=runtime()
    probe=copy.deepcopy(last)
    for key in ('query','value'):
        att=probe.attention.self
        setattr(att,key,getattr(att,key).original)
    linear=nn.Linear(384,77)
    linear.load_state_dict(torch.load('probe.pt',weights_only=True)['head'])
    full=nn.ModuleList([encoder,last,head]).eval()
    q=quantize_dynamic(full,{nn.Linear},dtype=torch.qint8)
    return tok,labels,{'Frozen':nn.ModuleList([encoder,probe,linear]).eval(),'LoRA':full,'INT8':q}

@torch.inference_mode()
def scores(net,x):
    encoder,last,head=net
    h=encoder(**x).last_hidden_state.half().float()
    return head(embed(last,h,x.attention_mask))

def tokenize(tok,texts):
    return tok(texts,truncation=True,max_length=40,padding=True,return_tensors='pt')

def compare(text):
    tok,labels,nets=engines()
    x=tokenize(tok,[text])
    result={}
    for name,net in nets.items():
        start=time.perf_counter()
        values,idx=(scores(net,x)*10).softmax(-1)[0].topk(5)
        result[name]=dict(ms=round(1000*(time.perf_counter()-start),2),top=[dict(label=labels[i],score=v) for i,v in zip(idx.tolist(),values.tolist())])
    return result

def bench():
    tok,labels,nets=engines()
    rows=read('test')
    assert len(rows)==3080
    out={'labels':labels,'models':{}}
    for name,net in nets.items():
        b=io.BytesIO()
        torch.save(net.state_dict(),b)
        size=b.tell()
        del b
        times=[]
        for t,y in rows[::60]:
            x=tokenize(tok,[t])
            start=time.perf_counter()
            scores(net,x)
            times.append((time.perf_counter()-start)*1000)
        times=times[2:]
        out['models'][name]=dict(bytes=size,median=statistics.median(times),p95=sorted(times)[47],matrix=[[0]*77 for _ in labels])
        print(name,size,statistics.median(times),flush=True)
    for i in range(0,len(rows),32):
        batch=rows[i:i+32]
        x=tokenize(tok,[r[0] for r in batch])
        for name,net in nets.items():
            if name=='INT8':
                pred=scores(net,x)
            else:
                if name=='Frozen':
                    with torch.no_grad(): h=net[0](**x).last_hidden_state.half().float()
                with torch.no_grad():pred=net[2](embed(net[1],h,x.attention_mask))
            for (_,gold),j in zip(batch,pred.argmax(1).tolist()):
                out['models'][name]['matrix'][labels.index(gold)][j]+=1
        if i%320==0:print(i,flush=True)
    for name,r in out['models'].items():
        m=torch.tensor(r['matrix'])
        r.update(correct=int(m.trace()),f1=float((2*m.diag()/(m.sum(0)+m.sum(1))).mean()))
        print(name,r['correct'],r['f1'],flush=True)
    Path('benchmark.json').write_text(json.dumps(out))
if __name__=='__main__':bench()

