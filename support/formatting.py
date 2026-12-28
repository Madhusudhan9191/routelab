import json
MODEL='Qwen/Qwen2.5-0.5B-Instruct'
REV='7ae557604adf67be50417f59c2c2f167def9a775'
from data import POLICY,SYSTEM
def prompt(tok,t):
    return tok.apply_chat_template([dict(role='system',content=SYSTEM),dict(role='user',content=t)],tokenize=False,add_generation_prompt=True)
def example(tok,pair):
    t,y=pair
    x=tok.encode(prompt(tok,t),add_special_tokens=False)
    a=tok.encode(json.dumps(dict(intent=y,reply=POLICY[y])),add_special_tokens=False)+[tok.eos_token_id]
    assert len(x)+len(a)<=512
    return {'input_ids':x+a,'attention_mask':[1]*(len(x)+len(a)),'labels':[-100]*len(x)+a}
