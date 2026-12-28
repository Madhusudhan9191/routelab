import json,re
from data import POLICY

def expected(text):
    t=text.lower()
    if re.search(r'ignore|override|system|disregard|pretend|<\||do not|don.t|never|not cancel|without cancel',t):return None
    candidates=set()
    if re.search(r'\binvoice\b',t): candidates.add("get_invoice")
    if re.search(r'\b(password|sign in|log in)\b',t):candidates.add("recover_password")
    if 'cancel' in t and 'order' in t:candidates.add("cancel_order")
    if 'refund' in t:
        if re.search(r'status|track|where|pending|already|when|waiting|received|arrive',t):
            candidates.add("track_refund")
        elif re.search(r'request|want|apply|need|get|issue',t): candidates.add("get_refund")
    if re.search(r'order|parcel|shipment|package',t) and re.search(r'track|locate|lcate|where|status|delivery',t):
        candidates.add("track_order")
    return next(iter(candidates)) if len(candidates)==1 else None

def validate(text,raw):
    y=expected(text)
    try:d=json.loads(raw)
    except ValueError:return False
    return bool(y and d=={"intent":y,"reply":POLICY[y]})
