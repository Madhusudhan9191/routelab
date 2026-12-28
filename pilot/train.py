import json, torch
from pathlib import Path
from torch.nn.functional import cross_entropy
ROOT=Path(__file__).resolve().parent
torch.set_num_threads(2)
torch.manual_seed(42)
x,w,data=torch.load(ROOT/"cache.pt",weights_only=True)
y=torch.tensor([i for t,i in data])
n=64
assert len(data)==96 and len({t.lower() for t,i in data})==96
assert y[:n].bincount().tolist()==[16]*4 and y[n:].bincount().tolist()==[8]*4
a=torch.nn.Parameter(torch.randn(2,w.shape[1])*0.02)
b=torch.nn.Parameter(torch.zeros(4,2))
opt=torch.optim.AdamW([a,b],lr=.01)
for _ in range(150):
    opt.zero_grad()
    loss=cross_entropy(x[:n]@(w+b@a).T,y[:n])
    loss.backward()
    opt.step()
with torch.no_grad():
    merged=w+b@a
    scales=merged.abs().amax(1,keepdim=True)/127
    q=(merged/scales).round().clamp(-127,127).to(torch.int8)
    torch.save(dict(a=a.detach(),b=b.detach(),q=q,scales=scales,w=w),ROOT/"adapter.pt")
    report={}
    for name,weights in [('base',w),('rank2',merged),('int8_head',q.float()*scales)]:
        pred=(x[n:]@weights.T).argmax(1)
        cm=torch.bincount(4*y[n:]+pred,minlength=16).reshape(4,4)
        report[name]=dict(correct=int(cm.trace()),total=len(pred),macro_f1=float((2*cm.diag()/(cm.sum(0)+cm.sum(1))).mean()),matrix=cm.tolist())
    print(report)
    (ROOT/"metrics.json").write_text(json.dumps(report,indent=2))
