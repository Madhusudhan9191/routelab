import json,unittest
from pathlib import Path
class Report(unittest.TestCase):
    def test_counts(self):
        d=json.loads(Path('benchmark.json').read_text())
        self.assertEqual(len(set(d['labels'])),77)
        self.assertEqual(set(d['models']),{'Frozen','LoRA','INT8'})
        for row in d['models'].values():
            m=row['matrix']
            self.assertEqual(len(m),77)
            self.assertTrue(all(len(r)==77 and sum(r)==40 for r in m))
            self.assertEqual(sum(r[i] for i,r in enumerate(m)),row['correct'])
            f=sum(2*r[i]/(40+sum(k[i] for k in m)) for i,r in enumerate(m))/77
            self.assertAlmostEqual(row['f1'],f,places=5)
            self.assertGreaterEqual(row['p95'],row['median'])
    def test_artifacts(self):
        for name in ('probe.pt','attention.pt','dashboard.html','bank_api.py'):
            self.assertGreater(Path(name).stat().st_size,0)
