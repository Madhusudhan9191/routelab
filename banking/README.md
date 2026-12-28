# RouteLab Banking77

This separate, English banking-intent experiment uses a MiniLM encoder.
Its scores cannot be compared directly with the four-label FLAN-T5 pilot.

## Data and attribution
Banking77, PolyAI, from Casanueva et al. (2020), Efficient Intent Detection
with Dual Sentence Encoders. Source https://github.com/PolyAI-LDN/task-specific-datasets/tree/master/banking_data
License CC BY 4.0 https://creativecommons.org/licenses/by/4.0/
Model card https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2
The official data files are unchanged. For fitting, exclude train text that
matches any test text by lowercase and outer whitespace trimming. No semantic
deduplication. Keep official test distribution. The model may have encountered
related examples during pretraining. Input is truncated to 40 tokens.

## Method
Cache the frozen first five layers as FP16 token features, convert back to
FP32 for the last layer. Train a 77-way linear classifier on L2-normalized mean
pooled features. Compare with an identically initialized classifier plus
rank-8 LoRA on query and value in layer six (alpha 16). Train both for three
epochs in the same shuffled order (seed 42, batch 64, AdamW). No validation
tuning or early stopping. One seed and one domain limit inference. This is
encoder adaptation, not generative fine-tuning or QLoRA.

## Run
Use Python 3.11 in the banking directory. Install requirements.txt.
Before starting offline scripts, cache the model on an internet-connected machine:

    python -c "from transformers import AutoModel, AutoTokenizer; n='sentence-transformers/all-MiniLM-L6-v2'; AutoTokenizer.from_pretrained(n); AutoModel.from_pretrained(n)"

Run python encode.py and then python fit.py to retrain from the included CSVs.
Chunks are intermediate tensors. Always regenerate them after data/model changes.
Only run fetch.py if intentionally refreshing source data. Check SHA256SUMS
before comparing runs. To serve the saved weights without training:

    python bank_api.py --verify
    python bank_api.py

Visit http://127.0.0.1:8771/docs and use POST /intent. Use synthetic text only.
Every message receives a label even if unrelated to banking. Local demo only.
The timing check uses 25 warm sequential in-process FastAPI test requests from
the beginning of the test CSV. It excludes startup and network overhead.

## Recorded CPU run
| Model | Correct / 3,080 | Accuracy | Macro F1 |
|---|---:|---:|---:|
| Frozen MiniLM + classifier | 2,748 | 89.22% | 0.8919 |
| Final attention LoRA + classifier | 2,787 | 90.49% | 0.9047 |

Six matching training examples were removed, leaving 9,997. The classifier
has 29,645 parameters. Rank-8 query and value updates add 12,288. The gain
was 39 correct decisions or 1.27 percentage points in this run.

## Comparison dashboard and deployment
This folder is a standalone project. Install requirements.txt from this
directory. Run python bank_api.py and visit http://127.0.0.1:8771/.
The /intent endpoint retains LoRA. POST /compare ranks five intents for
each model. GET /benchmark returns all three 77 by 77 matrices.
The interactive matrix shows one true class at a time, including errors.
Scores are uncalibrated softmax values. Never submit sensitive information.

Run python compare.py to regenerate benchmark.json. Test accuracy is
measured in batches of 32, with the final partial batch. Frozen and LoRA
share the first five layer outputs during evaluation. INT8 uses dynamic
quantization of linear layers across the encoder, adapter and classifier.
Embeddings and normalization remain floating point. Dynamic activation
scales may vary with batch composition. The torch.ao API emitted a
deprecation warning. Retest before changing the pinned runtime.

| Variant | Correct | Macro F1 | Median forward ms | p95 ms | State bytes |
|---|---:|---:|---:|---:|---:|
| Frozen | 2748 | .8919 | 39.2 | 282.1 | 91011053 |
| LoRA | 2787 | .9047 | 52.8 | 211.5 | 91061733 |
| Dynamic INT8 | 2737 | .8881 | 63.0 | 238.5 | 58675517 |

CPU timings use every 60th test example, two warmups and 50 measured
individual forwards, excluding tokenization and HTTP. The tails show high
variance. Serialized state size excludes runtime memory. The service keeps
multiple variants resident. It dynamically builds INT8 at first comparison.
The most frequent LoRA mismatch was declined card payment classified
as declined transfer (17 of 40 true declined card payments).
Run python -m unittest test_report to validate counts and metrics.
For the optional browser check, install Playwright and Chrome, start
python -m uvicorn bank_api:app --port 18771 and run python smoke.py.
Build from this directory with docker build -t routelab . and run
docker run --rm -p 127.0.0.1:8771:8771 routelab after stopping the local
server. The image build requires internet to cache MiniLM. The API serves
locally without a provider key. Docker and hosted CI execution unverified.

Dashboard scores apply the training multiplier of 10 before softmax. This changes displayed scores only. No probability calibration has been fitted.

## Selective routing and monitoring
The /intent endpoint can now return a null intent. Check status and action.
The dashboard uses /review-comparison while /compare retains its old schema.
Only LoRA gets a calibrated decision. No actual review queue is connected.
The /monitor counters are process-local and store only status, predicted
class index and elapsed time. The 100-request rolling window reports total
variation between successive 50-request halves. Sparse classes can produce
large differences by chance. This is descriptive, without an alarm threshold.

The original 3,080 test results predate calibration. A retrospective split
(seed 42, 10 per intent) fits temperature by negative log likelihood on 770
cases and uses the fifth percentile of nearest-class cosine similarity as
a domain cutoff. Class centroids use mean-pooled layer-five training vectors
with the six overlapping rows removed. The selected temperature is 1.63.
Low similarity flags possible domain mismatch. Otherwise scores below
0.75 go to review. These are demonstration thresholds, not operational SLAs.

On the remaining 2,310, 15-bin equal-width ECE fell from 4.50% to 1.56%.
Of 1,898 accepted, 1,831 were right. Of 412 flagged, 103 were low similarity
and 309 low confidence. Every example in this split is banking-related.
The synthetic probes in check_local.py only illustrate rejection behavior.
No independent external domain benchmark or real reviewer outcomes.
To regenerate centers and calibration, run encode.py then calibrate.py.
Run check_local.py with Playwright and Chrome for an isolated API/UI check.
