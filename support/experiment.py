from data import split,score
from formatting import MODEL,REV,prompt,example
import torch,json,random,time,pathlib,shutil
from transformers import AutoModelForCausalLM,AutoTokenizer,BitsAndBytesConfig,DataCollatorForSeq2Seq,set_seed
from peft import prepare_model_for_kbit_training,LoraConfig,get_peft_model
assert torch.cuda.is_available(),"Select a free GPU runtime first"
set_seed(42)
print(torch.cuda.get_device_name())
train,val,test=split()
tok=AutoTokenizer.from_pretrained(MODEL,revision=REV)
dtype=torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
quant=BitsAndBytesConfig(load_in_4bit=True,bnb_4bit_quant_type='nf4',bnb_4bit_use_double_quant=True,bnb_4bit_compute_dtype=dtype)
base=AutoModelForCausalLM.from_pretrained(MODEL,revision=REV,quantization_config=quant,device_map={'':0},torch_dtype=dtype)
base=prepare_model_for_kbit_training(base,use_gradient_checkpointing=False)
net=get_peft_model(base,LoraConfig(task_type='CAUSAL_LM',r=8,lora_alpha=16,lora_dropout=.05,target_modules=['q_proj','k_proj','v_proj','o_proj']))
net.print_trainable_parameters()
dest=pathlib.Path('result')
dest.mkdir(exist_ok=True)
collate=DataCollatorForSeq2Seq(tok,pad_to_multiple_of=8,label_pad_token_id=-100)
def batch(rows):
    return collate([example(tok,r) for r in rows]).to('cuda')
@torch.no_grad()
def evaluate(tag):
    net.eval()
    tok.padding_side='left'
    records=[]
    for i in range(0,len(test),8):
        rows=test[i:i+8]
        x=tok([prompt(tok,t) for t,y in rows],add_special_tokens=False,padding=True,return_tensors='pt').to('cuda')
        with torch.autocast('cuda',dtype=dtype):
            pred=net.generate(**x,max_new_tokens=80,do_sample=False,pad_token_id=tok.pad_token_id)
        for j,(s,(_,y)) in enumerate(zip(tok.batch_decode(pred[:,x.input_ids.shape[1]:],skip_special_tokens=True),rows)):
            records.append(dict(id=i+j,expected=y,output=s,**score(s,y)))
    tok.padding_side='right'
    (dest/(tag+'.json')).write_text(json.dumps(records,indent=2))
    return {k:sum(r[k] for r in records) for k in ['valid_json_schema','intent_correct','policy_exact']}
report={'test_n':len(test),'gpu':torch.cuda.get_device_name(),'backbone_revision':REV}
with net.disable_adapter():
    report['base_counts']=evaluate('base')
print(report)
opt=torch.optim.AdamW([p for p in net.parameters() if p.requires_grad],lr=1e-4)
scaler=torch.amp.GradScaler('cuda',enabled=dtype==torch.float16)
net.train()
net.config.use_cache=False
torch.cuda.reset_peak_memory_stats()
start=time.perf_counter()
for i in range(0,len(train),2):
    with torch.autocast('cuda',dtype=dtype):
        loss=net(**batch(train[i:i+2])).loss
    if not torch.isfinite(loss):raise RuntimeError('Nonfinite training loss')
    scaler.scale(loss/8).backward()
    if (i+2)%16==0:
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(net.parameters(),1.)
        scaler.step(opt)
        scaler.update()
        opt.zero_grad(set_to_none=True)
    if (i+2)%200==0:print(i+2,'of',len(train),float(loss.detach()))
report['train_seconds']=time.perf_counter()-start
report['peak_allocated_MiB']=torch.cuda.max_memory_allocated()/2**20
net.save_pretrained(dest/'adapter')
net.eval()
with torch.no_grad(),torch.autocast('cuda',dtype=dtype):
    report['validation_mean_batch_loss']=sum(net(**batch(val[i:i+2])).loss.item() for i in range(0,len(val),2))/90
net.config.use_cache=True
report['adapted_counts']=evaluate('adapted')
(dest/'metrics.json').write_text(json.dumps(report,indent=2))
print(report)
shutil.make_archive('RouteLab_results','zip',dest)
