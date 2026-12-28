import json,torch,random
from torch.nn.functional import normalize,cross_entropy
from torch.nn.utils.rnn import pad_sequence
from bank_api import runtime,embed,read
from pathlib import Path

def pooled(h,mask):
    return normalize((h*mask.unsqueeze(-1)).sum(1))

def ece(z,y):
    conf,p=z.softmax(1).max(1)
    bins=(conf*15).long().clamp(max=14)
    return sum(float((conf[bins==i]-(p[bins==i]==y[bins==i]).float()).sum().abs()) for i in range(15))/len(y)

@torch.inference_mode()
def build():
    tok,enc,block,head,labels=runtime()
    tr,te=read('train'),read('test')
    test={t.strip().lower() for t,_ in te}
    sums=torch.zeros(77,384)
    vectors=[];logits=[]
    for offset in range(0,len(tr)+len(te),512):
        seq=torch.load(f'chunk{offset}.pt',weights_only=True)
        for k in range(0,len(seq),64):
            batch=seq[k:k+64]
            h=pad_sequence(batch,batch_first=True).float()
            mask=torch.arange(h.size(1))[None,:]<torch.tensor([len(t) for t in batch])[:,None]
            v=pooled(h,mask)
            cut=max(0,min(len(batch),len(tr)-offset-k))
            for j in range(cut):
                text,label=tr[offset+k+j]
                if text.strip().lower() not in test:sums[labels.index(label)]+=v[j]
            if cut<len(batch):
                logits.append(head(embed(block,h[cut:],mask[cut:]))*10)
                vectors.append(v[cut:])
    centers=normalize(sums)
    z=torch.cat(logits)
    y=torch.tensor([labels.index(l) for t,l in te])
    sim=(torch.cat(vectors)@centers.T).max(1).values
    assert len(z)==3080 and int((z.argmax(1)==y).sum())==2787
    ids=[];rng=random.Random(42)
    for i in range(77):ids+=rng.sample((y==i).nonzero().flatten().tolist(),10)
    keep=torch.ones(len(y),dtype=torch.bool);keep[ids]=False
    T=min([i/100 for i in range(25,401)],key=lambda t:float(cross_entropy(z[ids]/t,y[ids])))
    threshold=float(torch.quantile(sim[ids],.05))
    scores=z[keep];target=y[keep]
    p,pred=(scores/T).softmax(1).max(1)
    domain=sim[keep]>=threshold
    ok=domain & (p>=.75)
    r=dict(temperature=T,threshold=threshold,min_score=.75,n=len(target),ece_before=ece(scores,target),ece_after=ece(scores/T,target),nll_before=float(cross_entropy(scores,target)),nll_after=float(cross_entropy(scores/T,target)),accepted=int(ok.sum()),domain_flags=int((~domain).sum()),correct=int((pred==target).sum()),accepted_correct=int(((pred==target)&ok).sum()))
    print(r,flush=True)
    torch.save(centers,'centers.pt')
    Path('calibration.json').write_text(json.dumps(r,indent=2))
if __name__=='__main__':build()
