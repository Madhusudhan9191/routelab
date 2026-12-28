# RouteLab | Six-intent customer support QLoRA

RouteLab drafts fixed store replies or asks for clarification. A rule selects a single candidate and a fine-tuned Qwen model checks every token. No store service is connected.

## CPU evaluation

The FP32 service accepted 105/180 requests (58.3% coverage). Of these, 104 matched the labeled intent and exact policy. The other 75 requests received a review message. Each intent has 30 cases.

| Actual intent | Correct drafts | Wrong drafts | No candidate | Model mismatch |
|---|---:|---:|---:|---:|
| cancel_order | 20 | 0 | 10 | 0 |
| track_order | 26 | 0 | 4 | 0 |
| get_refund | 17 | 1 | 9 | 3 |
| track_refund | 22 | 0 | 6 | 2 |
| get_invoice | 13 | 0 | 11 | 6 |
| recover_password | 6 | 0 | 22 | 2 |

Case 85 asked where to obtain a rebate. Both the rule and model interpreted this as tracking an existing refund. Agreement cannot catch shared errors. Password recovery had the lowest coverage at 6/30.

Median elapsed time was 1015 ms across 117 warm model calls, including mismatches. This measures the in-process draft request plus evaluation checks, excluding HTTP, the first model call and requests without a candidate.

Replaying identical saved T4 outputs, the original rules retained 66/180 and the expanded rules retained 115/180 (0 wrong). The expanded rules recognize more aliases and reject additional conflicts. This comparison is retrospective because the original errors were known during development. Results apply to these six intents only. A fresh evaluation should include unrelated, ambiguous and adversarial requests.

After installing dependencies and running python fetch.py, run python report_cpu.py --check to reconcile the saved decisions and replay. To repeat inference after model setup, run python evaluate_cpu.py then python report_cpu.py. These replace cpu_eval.json and cpu_summary.json. The hosted workflow checks saved results only.

## Local inference benchmark
| CPU path | Median warm seconds | Validated |
|---|---:|---:|
| Greedy generation | 5.4063 | 6/6 |
| One-pass verification | 0.99485 | 6/6 |

Run python speed.py after setup to reproduce speed.json. One example per
intent, alternating execution order, one warm-up per method. Measured in
process on the same CPU model, excluding HTTP and the separate 21.15 s load.
The ratio of medians was 5.43x. A separate original-server HTTP sample
is in baseline_local.json. Results vary by hardware and system load.

The default path chooses one template using guard.py and asks the causal
model to predict every next token given the prompt and preceding candidate
tokens. Any mismatch including the end token sends the request to review.
This is verification of a fixed answer. Open-ended generation cannot use
this shortcut. Different whitespace, numerical ties and alternative valid
JSON can cause additional rejections. 
Use $env:ROUTELAB_MODE="greedy" in PowerShell before launching to restore
the original generator. The model loads lazily once per server process.
Run python -m unittest test_api test_guard after fetching the dataset.
The CI workflow tests mocked API contracts and replays stored outputs.
It does not load the model.

## Training and evaluation
Qwen2.5-0.5B-Instruct, NF4, rank 8, Tesla T4. Latest run 283.75 seconds training, 2734.65 MiB peak allocated GPU memory. Trained on 1,200 examples, validated on 180 and evaluated on 180. Both downloads have identical adapter weights and metrics apart from time. Treat these as one result.

| Test measure | Base | Adapted |
| --- | ---: | ---: |
| Required JSON schema | 30/180 | 180/180 |
| Schema plus exact intent identifier | 0/180 | 178/180 |
| Schema, intent and verbatim policy response | 0/180 | 178/180 |

The prompt supplies six fictional store replies. These figures measure constrained generation. The base sometimes used a human-readable label or a different JSON structure. Zero exact matches does not imply zero semantic understanding. Normalized text duplicates were excluded across splits, but paraphrases can remain. No external or open-ended evaluation.

## Failures
- Refund tracking was routed to a new refund request.
- Order tracking was routed to cancellation instructions. No real action occurred.

## Reproduction
Run the included notebook in a fresh GPU runtime to retrain. For offline verification run python fetch.py then python verify.py from this folder with requests installed. The adapter requires the pinned base model. The notebook downloads its own new results archive when rerun.

Bitext Customer Support, CDLA-Sharing-1.0, https://huggingface.co/datasets/bitext/Bitext-customer-support-llm-chatbot-training-dataset
Qwen model, Apache-2.0, https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct

## CPU chat demo
Run from this directory using Python 3.11. Install requirements.txt. Run
python setup_model.py once to fetch the pinned 988 MB Qwen weights.
Then run python support_api.py and open http://127.0.0.1:8772/.
The tokenizer files are from the pinned Qwen2.5-0.5B-Instruct revision
listed in formatting.py. The Apache 2.0 license applies to those files.
Model card https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct

The local CPU path adds the saved low-rank deltas to FP32 weights at
startup of the first supported request. This differs from Colab NF4
inference. The T4 scores above do not measure this local runtime.
No chat history is sent with follow-up messages. Use fictional inputs.
The app drafts text only. No actions, real tickets or human handoff.
A deterministic request check must agree with the generated intent and
the generated reply must match the fictional policy exactly. The rule
can miss negation, paraphrases, injection attempts or conflicting requests.

Run python fetch.py before python -m unittest test_guard or python verify.py.
The original guard (legacy_guard.py) was designed after inspecting both held-out failures. Replaying
the 180 saved generations retained 66 correct drafts, blocked both wrong
drafts and withheld 112 correct drafts. This is a retrospective diagnostic,
not an independent safety evaluation. Run python check_api.py to exercise
local inference. No generated answers or training results are posted.
## Synthetic challenge

Run python challenge.py after CPU setup and data fetch with the default verification mode. Each of 38 hand-written prompts has a distinct normalized key absent from the three dataset splits. Similar meanings can overlap. The initial localhost run (challenge_before.json) gave 12 correct drafts and 6 abstentions on 18 supported prompts. Of 20 prompts requiring review, 16 were referred and 4 received unwanted drafts. Two expressed negation and two requested unsupported edits.

After expanding the rules, an in-process FastAPI rerun using the real model (challenge_results.json) retained the 12 correct drafts and referred all 20 review cases. This is a regression check on known examples. No retraining occurred. The original 180 CPU decisions were reconciled against the updated rule candidates without rerunning inference.
