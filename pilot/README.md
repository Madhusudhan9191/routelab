# RouteLab | Low-rank support-ticket routing

A CPU experiment on google/flan-t5-base. The frozen sequence-to-sequence
model predicts one of A/B/C/D at its first decoder position. In order,
these represent shipping, returns, billing and account. The prompt and
feature extraction live in backbone.py. The original model remains frozen.

## Results on 32 synthetic test requests
| Variant | Correct | Accuracy | Macro F1 |
|---|---:|---:|---:|
| Frozen forced choice | 17 | 53.125% | 0.5395 |
| Rank-two output update | 28 | 87.5% | 0.8746 |
| Merged head stored as INT8 | 28 | 87.5% | 0.8746 |

The two learned matrices have 2x768 and 4x2 entries (1,544 parameters).
The score matrix W + BA changes only four vocabulary rows. We cache the
frozen features and verify their projected logits against the model.
Full-batch AdamW runs 150 steps on 64 training requests with seed 42.
Test texts are separate and each class has eight examples. Both sets
were written for this project. Similar wording, small sample size and a
single seed limit generalization. Matrix rows are actual, columns predicted.
This is output-head adaptation only. Attention layers are unchanged.
INT8 weights are dequantized for inference. The backbone stays in FP32.
There is no measured latency or whole-model memory improvement.

## Reproduction
Use Python 3.11 and pip install -r requirements.txt. The local cache must
contain google/flan-t5-base. On a fresh machine with internet, prefetch
with the following command before using the offline scripts.

    python -c "from transformers import AutoTokenizer,AutoModelForSeq2SeqLM; n='google/flan-t5-base'; AutoTokenizer.from_pretrained(n); AutoModelForSeq2SeqLM.from_pretrained(n)"

    python backbone.py
    python train.py
    python serve.py

The included adapter.pt and cache.pt allow serving without retraining
and retraining without recomputing embeddings, respectively. Only load
trusted artifacts. Regenerate the cache after changing the data or prompt.
The local Transformers loader reported different tied weights and retained
separate weights. Use the saved environment versions for comparison.

Open http://127.0.0.1:8770/docs and try POST /route with
{"text":"My parcel is missing","mode":"rank2"}.
Other modes are base and int8_head. Single-process local testing only.
A request always gets one of four labels. No abstention, authentication,
batching, production monitoring or cloud GPU training is included.

## Comparison UI
Restart serve.py and open http://127.0.0.1:8770/ . POST /compare accepts
a JSON text field. Shared inference includes feature verification, and model
setup includes the initial load. Times vary by hardware. Four-way softmax
scores are uncalibrated. The page starts with saved metrics. test_ui.py
uses Playwright with installed Chrome to replay sample.json offline.
Run python test_ui.py manually with Playwright installed.
