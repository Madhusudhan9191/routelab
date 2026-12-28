from fastapi.testclient import TestClient
from support_api import app
c=TestClient(app)
for text in ['How do I get a copy of my invoice?','lcate order {{Order Number}}','I expect a compensation of {{Currency Symbol}}{{Refund Amount}}','Where is my refund?']:
 r=c.post('/draft',json=dict(text=text))
 print(r.status_code,r.text,flush=True)
