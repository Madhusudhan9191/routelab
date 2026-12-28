import csv,json,torch,time
from transformers import AutoModel,AutoTokenizer
torch.set_num_threads(4)
torch.manual_seed(42)
name="sentence-transformers/all-MiniLM-L6-v2"
def load():
    return AutoTokenizer.from_pretrained(name,local_files_only=True),AutoModel.from_pretrained(name,local_files_only=True).eval()
def read(split):
    with open(split+'.csv',encoding='utf-8-sig') as f:
        it=csv.reader(f);next(it)
        return list(it)
if __name__=='__main__':
    tok,m=load()
    tr,te=read("train"),read("test")
    assert (len(tr),len(te))==(10003,3080)
    labels=json.load(open("categories.json"))
    rows=tr+te
    print(len(rows),rows[0],flush=True)
    t=time.time()
    with torch.no_grad():
        m.encoder.layer=m.encoder.layer[:-1]
        for i in range(0,len(rows),512):
            xs=[];ms=[]
            for j in range(i,min(i+512,len(rows)),32):
                batch=rows[j:j+32]
                x=tok([r[0] for r in batch],truncation=True,padding=True,max_length=40,return_tensors="pt")
                h=m(**x).last_hidden_state
                xs.extend([a[:int(n)].half().clone() for a,n in zip(h,x.attention_mask.sum(1))])
            torch.save(xs,f"chunk{i}.pt")
            print(i,len(xs),round(time.time()-t,1),flush=True)
