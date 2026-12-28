"""Reconcile saved CPU decisions with the test split and replay both guards."""
import json
from pathlib import Path
from statistics import median
import sys
import guard, legacy_guard
from data import split, POLICY, score

test = split()[2]
cpu = json.loads(Path('cpu_eval.json').read_text())
gpu = json.loads(Path('adapted.json').read_text())
assert len(cpu) == len(test) == len(gpu) == 180

def counts(rows):
    accepted = sum(r['status']=='validated' for r in rows)
    correct = sum(r['correct'] for r in rows)
    skipped = sum(r['candidate'] is None for r in rows)
    return dict(total=len(rows), accepted=accepted, correct=correct,
                incorrect=accepted-correct, rule_review=skipped,
                verifier_review=len(rows)-accepted-skipped)

def replay(module):
    kept = [score(r['output'],y)['policy_exact']
            for (t,y),r in zip(test,gpu) if module.validate(t,r['output'])]
    return dict(accepted=len(kept), correct=sum(kept), incorrect=len(kept)-sum(kept))

for i, ((t,y),r,g) in enumerate(zip(test,cpu,gpu)):
    assert i == r['id'] == g['id'] and y == r['expected'] == g['expected']
    assert r['legacy'] == legacy_guard.expected(t)
    assert r['candidate'] == guard.expected(t)
    assert r['status'] in ('validated','review')
    if r['status']=='validated':
        assert r['intent'] == r['candidate'] and r['intent'] in POLICY
        assert r['correct'] == (y==r['intent'])
    else:
        assert r['intent'] is None and not r['correct']

warm = [r['elapsed_ms'] for r in cpu if r['candidate']][1:]
summary = dict(cpu=counts(cpu), warm_calls=len(warm), median_ms=median(warm),
               colab_legacy=replay(legacy_guard), colab_current=replay(guard),
               by_intent={y: counts([r for r in cpu if r['expected']==y]) for y in POLICY})
output = Path('cpu_summary.json')
if '--check' in sys.argv:
    assert json.loads(output.read_text()) == summary
else:
    output.write_text(json.dumps(summary,indent=2))
print(summary)
