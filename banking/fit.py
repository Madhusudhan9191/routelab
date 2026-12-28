import json,torch,time,random
from pathlib import Path
from encode import read,load
from torch import nn
from torch.nn.functional import normalize,cross_entropy
from torch.nn.utils.rnn import pad_sequence
class LoRA(nn.Module):
    def __init__(self,linear):
        super().__init__()
        self.original=linear
        self.a=nn.Linear(384,8,bias=False)
        self.b=nn.Linear(8,384,bias=False)
        nn.init.zeros_(self.b.weight)
    def forward(self,x):
        return self.original(x)+2*self.b(self.a(x))

def adapt(block):
    att=block.attention.self
    for name in ['query','value']:
        setattr(att,name,LoRA(getattr(att,name)))
    return block

def embed(block,x,mask):
    out=block(x,attention_mask=(1-mask[:,None,None,:].float())*-10000.)
    if isinstance(out,tuple): out=out[0]
    return normalize((out*mask.unsqueeze(-1)).sum(1))

def train():
    tokenizer,model=load()
    block=model.encoder.layer[-1].requires_grad_(False).eval()
    tr,te=read('train'),read('test')
    labels=json.load(open('categories.json'))
    y=torch.tensor([labels.index(r[1]) for r in tr+te])
    overlap={t.strip().lower() for t,_ in te}
    train_ids=[i for i,(t,_) in enumerate(tr) if t.strip().lower() not in overlap]
    test_ids=list(range(len(tr),len(tr)+len(te)))
    print('training',len(train_ids),'test',len(test_ids),flush=True)
    xs=[]
    for i in range(0,len(y),512):
        path=Path(f'chunk{i}.pt')
        if not path.exists(): raise FileNotFoundError("Run encode.py first")
        xs.extend(torch.load(path,weights_only=True))
    assert len(xs)==len(y)
    def batches(ids):
        for i in range(0,len(ids),64):
            idx=ids[i:i+64]
            seq=[xs[j] for j in idx]
            x=pad_sequence(seq,batch_first=True).float()
            mask=torch.arange(x.size(1))[None,:]<torch.tensor(list(map(len,seq)))[:,None]
            yield idx,x,mask
    frozen=torch.empty(len(xs),384)
    with torch.no_grad():
        for idx,x,m in batches(list(range(len(xs)))):
            frozen[idx]=embed(block,x,m)
    print("frozen embeddings ready",flush=True)
    def fit(tune):
        torch.manual_seed(42)
        head=nn.Linear(384,77)
        groups=[dict(params=head.parameters(),lr=.015)]
        if tune:
            adapt(block)
            groups.append(dict(params=[p for p in block.parameters() if p.requires_grad],lr=.002))
        optimizer=torch.optim.AdamW(groups)
        rng=random.Random(42)
        for epoch in range(3):
            ids=train_ids.copy()
            rng.shuffle(ids)
            for k in range(0,len(ids),64):
                idx=ids[k:k+64]
                if tune:
                    _,x,m=next(batches(idx))
                    z=embed(block,x,m)
                else: z=frozen[idx]
                loss=cross_entropy(head(z)*10,y[idx])
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
            print('epoch',tune,epoch+1,flush=True)
        with torch.no_grad():
            z=torch.cat([embed(block,x,m) for idx,x,m in batches(test_ids)]) if tune else frozen[test_ids]
            pred=head(z).argmax(1)
            cm=torch.bincount(77*y[test_ids]+pred,minlength=77**2).reshape(77,77)
            scores=dict(correct=int(cm.trace()),total=len(test_ids),macro_f1=float((2*cm.diag()/(cm.sum(0)+cm.sum(1))).mean()))
            print(scores,flush=True)
            torch.save(dict(head=head.state_dict(),adapter={n:p.detach() for n,p in block.named_parameters() if p.requires_grad}),"attention.pt" if tune else "probe.pt")
            return scores
    report=dict(train=len(train_ids),probe=fit(False),attention=fit(True))
    Path("bank_metrics.json").write_text(json.dumps(report,indent=2))
if __name__=='__main__': train()
