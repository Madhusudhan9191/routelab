# RouteLab | Intent routing and policy replies

When should a support system answer a customer, and when should it ask for help? RouteLab explores that question with two local FastAPI demos and a smaller pilot. Each experiment uses its own data and scoring rules.

| Experiment | Decision | Recorded result |
|---|---|---|
| [Banking77](banking/README.md) | Choose among 77 banking intents | Rank-8 LoRA improved MiniLM accuracy from 89.22% to 90.49% on 3,080 test messages, a net gain of 39 correct predictions. Dynamic INT8 reached 88.86%. |
| [Store support](support/README.md) | Draft a fixed reply or request clarification | Qwen QLoRA produced 178 exact policy matches in 180 GPU generations. The separate CPU verifier accepted 105 requests, with 104 correct drafts. |
| [Four-label pilot](pilot/README.md) | Adapt four FLAN-T5 output rows | A rank-2 update improved results from 17 to 28 correct on 32 synthetic tickets. |

## Decision paths

```mermaid
flowchart TD
  A[Banking message] --> B[MiniLM shared features]
  B --> C[Final layer with LoRA]
  C --> D{Similarity and confidence checks}
  D -->|Pass| E[Suggest intent]
  D -->|Flag| F[Recommend review]
  G[Store request] --> H{Single supported intent}
  H -->|No| I[Ask for clarification]
  H -->|Yes| J[Select policy template]
  J --> K{Qwen agrees on every token}
  K -->|Yes| L[Display draft]
  K -->|No| I
```

The banking dashboard also compares three classifiers. The review recommendation uses the calibrated LoRA path. Both demos are local simulations. Use fictional requests.

## Run the store demo

From the repository root in PowerShell, use Python 3.11. The first setup downloads the pinned base model, about 988 MB. The adapter is included.

```powershell
cd support
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe setup_model.py
.\.venv\Scripts\python.exe support_api.py
```

Open [the store demo](http://127.0.0.1:8772/). Ask for an invoice for a desk lamp. Then ask to correct a tax number on an invoice. The first request should receive download instructions and the second should prompt clarification. The model loads on the first eligible request.

## Run the banking demo

In another terminal from the repository root, use the environment created above. Both demos share the same pinned core dependencies.

```powershell
cd banking
$python = '..\support\.venv\Scripts\python.exe'
& $python -c "from transformers import AutoModel, AutoTokenizer; n='sentence-transformers/all-MiniLM-L6-v2'; AutoTokenizer.from_pretrained(n); AutoModel.from_pretrained(n)"
& $python bank_api.py --verify
& $python bank_api.py
```

Open [the banking dashboard](http://127.0.0.1:8771/) and try "The ATM kept my card". Compare the top predictions, then inspect the confusion matrix for card arrival. The API verification checks 25 requests in process.

## Audit the results

- From banking, run `python -m unittest test_report` to check the [confusion matrices](banking/benchmark.json) and macro F1.
- From support, run `python fetch.py`, `python verify.py`, `python report_cpu.py --check` and `python -m unittest test_api test_guard` with the installed environment. The [CPU report](support/cpu_summary.json) separates rule abstentions from model mismatches.
- The [challenge](support/challenge.py) tests 38 hand-written prompts. Four unwanted drafts informed a rule change. The rerun is a regression test. The [training notebook](support/RouteLab_QLoRA.ipynb) uses a GPU runtime.

The CPU verifier missed a refund-intent error and sent 75 of 180 requests to review. Banking calibration used a retrospective split. Neither demo establishes reliability on real customer traffic. See the experiment guides for source attribution, hardware, and reproduction details.
