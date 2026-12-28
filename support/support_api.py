import os,json,time
os.environ['HF_HUB_OFFLINE']='1'
from functools import lru_cache
from threading import Lock
from fastapi import FastAPI
from fastapi.responses import FileResponse
from pydantic import BaseModel,Field
from guard import expected,validate
from formatting import prompt,POLICY

app=FastAPI(title="RouteLab Support")
lock=Lock()
class Message(BaseModel):
    text:str=Field(min_length=1,max_length=240,pattern=r"\S")

@lru_cache(maxsize=1)
def runtime():
    import torch
    from transformers import AutoModelForCausalLM,AutoTokenizer
    from safetensors.torch import load_file
    torch.set_num_threads(3)
    tok=AutoTokenizer.from_pretrained(".",local_files_only=True)
    model=AutoModelForCausalLM.from_pretrained(".",local_files_only=True,dtype=torch.float32).eval()
    cfg=json.load(open("adapter/adapter_config.json"))
    weights=load_file("adapter/adapter_model.safetensors")
    used=set()
    with torch.no_grad():
        for name,m in model.named_modules():
            prefix="base_model.model."+name
            a=prefix+".lora_A.weight"
            b=prefix+".lora_B.weight"
            if a in weights:
                m.weight.addmm_(weights[b].float(),weights[a].float(),alpha=cfg["lora_alpha"]/cfg["r"])
                used.update([a,b])
    if not used or used!=set(weights):raise RuntimeError("Unexpected adapter layout")
    print("Merged projections",len(used)//2,flush=True)
    return tok,model

def generate(t):
    import torch
    tok,model=runtime()
    x=tok(prompt(tok,t),return_tensors="pt",add_special_tokens=False)
    with torch.inference_mode():
        ids=model.generate(**x,max_new_tokens=80,do_sample=False,pad_token_id=tok.pad_token_id)
    return tok.decode(ids[0,x.input_ids.shape[1]:],skip_special_tokens=True)

def verify_candidate(t,y):
    """Check the greedy token at every causal position including EOS."""
    import torch
    tok,model=runtime()
    prefix=tok.encode(prompt(tok,t),add_special_tokens=False)
    candidate=json.dumps(dict(intent=y,reply=POLICY[y]))
    target=tok.encode(candidate,add_special_tokens=False)+[tok.eos_token_id]
    if len(target)>80:
        return ""
    ids=torch.tensor([prefix+target[:-1]])
    with torch.inference_mode():
        logits=model(input_ids=ids,use_cache=False,logits_to_keep=len(target)).logits
        predictions=logits[0].argmax(-1).tolist()
    return candidate if predictions==target else ""

@app.get("/",include_in_schema=False)
def home():return FileResponse("chat.html")

@app.post("/draft")
def draft(message:Message):
    start=time.perf_counter()
    t=message.text.strip()
    y=expected(t)
    if y:
        with lock:
            raw=generate(t) if os.getenv("ROUTELAB_MODE")=="greedy" else verify_candidate(t,y)
        if validate(t,raw):
            return dict(status="validated",intent=y,reply=POLICY[y],ms=round((time.perf_counter()-start)*1000))
    return dict(status="review",intent=None,reply="I couldn’t verify a single matching policy. Please clarify one request or ask a support agent. No action was taken.")

if __name__=="__main__":
    import uvicorn
    uvicorn.run(app,host="127.0.0.1",port=8772)
