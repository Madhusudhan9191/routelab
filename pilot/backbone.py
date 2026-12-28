import os
os.environ["HF_HUB_OFFLINE"]="1"
os.environ["HF_HUB_DISABLE_PROGRESS_BARS"]="1"
import torch
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM
from pathlib import Path
ROOT=Path(__file__).resolve().parent
torch.set_num_threads(3)
NAME="google/flan-t5-base"
LABELS=["shipping","returns","billing","account"]

def rows(split):
    pairs=[]
    for line in (ROOT/(split+".txt")).read_text(encoding="utf-8-sig").splitlines():
        name,*texts=line.split("|")
        pairs.extend((t,LABELS.index(name)) for t in texts)
    return pairs

def load():
    tok=AutoTokenizer.from_pretrained(NAME,local_files_only=True)
    model=AutoModelForSeq2SeqLM.from_pretrained(NAME,local_files_only=True).eval()
    ids=[tok.encode(c,add_special_tokens=False) for c in "ABCD"]
    print("label tokens",ids,flush=True)
    assert all(len(i)==1 for i in ids)
    return tok,model,[i[0] for i in ids]

@torch.no_grad()
def features(runtime,texts):
    tok,m,ids=runtime
    prompts=["Classify this shop request: "+t+" Options: A shipping, B returns, C billing, D account. Answer with a letter." for t in texts]
    x=tok(prompts,padding=True,truncation=True,max_length=128,return_tensors="pt")
    out=m(**x,decoder_input_ids=torch.zeros((len(texts),1),dtype=torch.long),output_hidden_states=True,use_cache=False)
    h=out.decoder_hidden_states[-1][:,0].clone()
    if m.config.tie_word_embeddings:
        h*=m.config.d_model**-0.5
    w=m.lm_head.weight[ids].detach()
    if not torch.allclose(h@w.T,out.logits[:,0,ids],atol=0.001):
        h=out.decoder_hidden_states[-1][:,0].clone()
    assert torch.allclose(h@w.T,out.logits[:,0,ids],atol=0.001)
    return h,w

if __name__=="__main__":
    runtime=load()
    data=rows("train")+rows("test")
    chunks=[]
    for i in range(0,len(data),8):
        h,w=features(runtime,[t for t,y in data[i:i+8]])
        chunks.append(h)
        print(i+len(h),flush=True)
    torch.save((torch.cat(chunks),w,data),ROOT/"cache.pt")
