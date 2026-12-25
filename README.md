# Task 1 Phase 2: APO-guided LLM detection

This directory contains the source used for the 1,000-record Phase 2 run, the
frozen prompt, development provenance, and the same technical report supplied
with the competition entry. The report describes hybrid neural/LLM development
and distinguishes those experiments from the final all-API Phase 2 inference.
The saved hybrid configuration and aggregate validation result document that
development history; they do not claim neural inference on Phase 2.
No datasets, test passages, credentials, or raw API
logs are included. API audit logs are retained privately for organizer review.

## Method

The submitted detector classifies each passage independently using an LLM and
a frozen prompt optimized on official training data. The shared implementation
uses a chat-completions API. Exact model and inference settings are preserved
in the executable scripts and frozen configuration files.
Provider/account-specific deployment details are configured at runtime. The
recorded model is proprietary; API compatibility does not imply open model weights.
Original execution audit logs remain available privately for organizer review.

## Setup and reproduce inference

Python 3.10+ and access to a compatible API endpoint serving the recorded LLM are required. A GPU is not
needed. API calls incur usage charges. Supply your own OPENAI_API_KEY environment
variable securely, or pass --key-file /path/to/your/key to the runner.

Set OPENAI_BASE_URL to your compatible API base URL and OPENAI_API_KEY securely
in the environment before inference. Use an endpoint that serves the exact
recorded model identifier; this identifier may not be available on every service.
Public metadata omits account-specific endpoint values. New runs record the
configured endpoint in their private audit logs.

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements-api.txt
.venv/bin/python download_data.py
.venv/bin/python scripts/task1_phase2_xhigh.py --workers 32
.venv/bin/python scripts/verify_task1_phase2_xhigh.py
```

The output is runs/task1-phase2-xhigh/all-test/prediction.json. The runner uses
only the supplied text for each prediction and logs every request and response.
Rerunning it checks the frozen configuration and resumes missing responses.
The supplied verifier also reads OPENAI_API_KEY to check that the secret was not
written to logs. An optional key file can be configured with OPENAI_API_KEY_FILE; otherwise
OPENAI_API_KEY supplies the credential. Never commit credentials or raw request logs.

The source verifies official train/test SHA-256 hashes and the frozen prompt.
No test adaptation, retrieval, confidence routing, ensemble or label fallback is
used. Requests use the exact model and reasoning configuration recorded in the
source code; other generation parameters use provider defaults. Timeout is 180 seconds and
SDK retries are disabled. There are at most 32 independent requests in flight.

Provider inference is stochastic and a provider model alias can change. Fresh
calls reproduce the method, but need not reproduce every label byte for byte.
The original complete private audit log binds each submitted label to its
returned response and includes any provider version/fingerprint metadata.

## Training-only prompt optimization provenance

The supplied frozen prompt is sufficient to reproduce the submitted inference
method. To rerun its two-round optimization separately, using only official
training data and group-disjoint partitions:

```bash
.venv/bin/python scripts/prepare_gpu_data.py --task 1
.venv/bin/python scripts/task1_apo.py optimize --run runs/task1-apo-rerun --workers 32
```

These calls can yield a different optimized prompt. Do not replace the supplied
frozen prompt when reproducing this submission. The historical optimizer used
provider-default reasoning effort; the final reasoning configuration was subsequently
evaluated on training-derived development data and applied to final inference. The saved
plan records all feedback/selection/holdout indices. Duplicate normalized texts
are linked into components before group splitting. The selected prompt was
not changed after held-out evaluation or after opening either test phase.

## Official data and rules

- [Task and rules](https://nlp2ct.github.io/COLING-2027-Workshop-AIGCTrustDetect/shared-tasks/track1)
- [Training data](https://github.com/NLP2CT/COLING-2027-Workshop-AIGCTrustDetect/releases/download/task1-training-v1/train.json)
- [Phase 2 data](https://github.com/NLP2CT/COLING-2027-Workshop-AIGCTrustDetect/releases/download/task1-phase2-v1/testp2.json)

Download from those official sources. Do not upload copies to this repository.
The required final ZIP has exactly prediction.json, technical_report.pdf, and
github_url.txt at its root. The URL must point to a publicly accessible repository
containing this source, this README, and this same report. The inference runner
deliberately does not produce an incomplete prediction-only competition ZIP.
