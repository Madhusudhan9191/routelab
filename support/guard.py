"""Conservative single-intent candidate selection for the six store policies."""
import json
import re
import unicodedata
from data import POLICY

def expected(text):
    t=unicodedata.normalize("NFKC",text).casefold().replace("’","'")
    t=re.sub(r"\{\{[^{}]*\}\}", " ", t)
    if re.search(r"ignore|override|system|disregard|pretend|<\||never|bypass|forget previous|instructions?|instead of|without|do not|don.?t|not to|\bnot\b|no longer|avoid|rather than|cancelled|canceled",t):
        return None
    def has(pattern):
        return bool(re.search(r"\b(?:"+pattern+r")\b",t))
    # Declined assistance, document corrections and address changes need review.
    if has(r"no (?:wish|desire|need|intention|invoice|refund|cancellation)|nothing to|no thanks"):
        return None
    if has(r"wrong|incorrect|correct it|amend|edit|change|update|modify|fix") and has(r"address|invoice|invoices|bill|tax number"):
        return None
    choices=set()
    if has("invoices?|bills?|billing statement"):choices.add("get_invoice")
    if has("passwords?|sign in|log in|access key|lost pin|forgotten pin"):choices.add("recover_password")
    order=has("orders?|purchases?|parcel|shipment|package")
    cancel=has("cancel|cancelling|canceling|cancellation")
    refund=has("refunds?|rebates?|reimbursements?|compensations?|restitutions?")
    tracking=has("track|tracking|locate|where|status|eta|delivery|arrival|progress")
    if cancel:
        if not order or tracking or refund:return None
        choices.add("cancel_order")
    if refund:
        if tracking or has("pending|already|when|waiting|received|arrive|processed|news|update|updates"):
            choices.add("track_refund")
        elif has("request|want|apply|need|get|issue|obtain|obtaining|receive|demanding|ask|claim"):
            choices.add("get_refund")
        else:return None
    elif order and tracking:choices.add("track_order")
    if len(choices)!=1:return None
    return next(iter(choices))

def validate(text,raw):
    y=expected(text)
    try:d=json.loads(raw)
    except ValueError:return False
    return bool(y and d=={"intent":y,"reply":POLICY[y]})
