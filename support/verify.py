from data import split,score
import json
test=split()[2]
for name in ['base','adapted']:
    rows=json.load(open(name+'.json'))
    assert len(rows)==len(test)==180
    scores=[]
    for i,(r,(_,y)) in enumerate(zip(rows,test)):
        assert r['id']==i and r['expected']==y
        scores.append(score(r['output'],y))
    counts={k:sum(s[k] for s in scores) for k in scores[0]}
    assert counts==json.load(open('metrics.json'))[name+'_counts']
    print(name,counts)
