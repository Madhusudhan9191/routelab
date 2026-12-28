import requests,sys,time,subprocess,json
p=subprocess.Popen([sys.executable,'-m','uvicorn','bank_api:app','--port','18771','--log-level','error'])
try:
    url="http://127.0.0.1:18771"
    for _ in range(160):
        if p.poll() is not None: raise RuntimeError("startup")
        try:
            if requests.get(url+'/monitor',timeout=5).ok:break
        except requests.RequestException:pass
        time.sleep(1)
    else:raise RuntimeError("timeout")
    results=[]
    for t in ["My washing machine is making a strange noise","How do I bake bread?","Book a taxi to the airport","My dog needs a haircut","Please fix the bathroom tap","Can you recommend a movie?","My package has not arrived","My phone screen is cracked","What is the weather tomorrow?","Where is my pizza?","The ATM kept my card"]:
        r=requests.post(url+'/intent',json={"text":t},timeout=120)
        r.raise_for_status()
        d=r.json()
        results.append(dict(text=t,**d))
        print(t,d['status'],d['intent'],flush=True)
    open('probes.json','w').write(json.dumps(results,indent=2))
    subprocess.run([sys.executable,'smoke.py'],check=True)
finally:
    p.terminate()
    p.wait()
