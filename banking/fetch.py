import requests,concurrent.futures,pathlib
def fetch(f):
    r=requests.get('https://raw.githubusercontent.com/PolyAI-LDN/task-specific-datasets/master/banking_data/'+f,timeout=25)
    r.raise_for_status()
    pathlib.Path(f).write_bytes(r.content)
    print(f,len(r.content))
if __name__=='__main__':
    with concurrent.futures.ThreadPoolExecutor(3) as pool:
        list(pool.map(fetch,['train.csv','test.csv','categories.json']))
