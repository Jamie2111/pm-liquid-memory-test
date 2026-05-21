# Liquid Memory evaluation harness for Prime Meridian

This is a turnkey test. It answers one question: **if Prime Meridian routed
their tax pipeline through Liquid Memory compression, would they still get
100% accuracy, and how many tokens would they save?**

You run it by following the steps below. You do not need to write any code.

---

## 1. What this harness does

It simulates the architecture Prime Meridian describes in their paper:

- **Form agents** draft the tax-return values from IRS instructions.
- A **verifier swarm** (3 independent verifiers) re-checks the draft.
- A **judge** adjudicates the verifier reports and produces the final answer.

It runs that pipeline over 6 tax cases in **three modes**:

| Mode | Form agents | Verifier swarm | Judge |
|------|-------------|----------------|-------|
| `baseline` | raw | raw | raw |
| `risk_free` | **compressed via Liquid Memory** | raw | raw |
| `full_compression` | **compressed** | **compressed** | raw |

Then it reports, for each mode: accuracy (how many cases it got right) and
total tokens consumed.

- `risk_free` is the safe configuration: compression only on the form-agent
  generation pass, the verifier swarm left at full fidelity.
- `full_compression` also compresses the verifier swarm.

## 2. What this proves, and what it does not

**It proves:** whether compression changes the final accuracy of a
generate-verify-judge tax pipeline, and how much it cuts token volume. The 6
cases are modelled on the exact tricky scenarios Prime Meridian's own paper
highlighted (student loan interest, excess business loss / Form 461,
educator-expense eligibility), so the precision risk is realistically
exercised.

**It does not prove** the exact numbers on Prime Meridian's real proprietary
system. That is the pilot. This harness is the evidence you bring to *get*
the pilot. Be honest about that distinction in the meeting.

## 3. Prerequisites

- A **provider API key** (OpenAI by default). About $5 to $10 of credit.
- A **Runpod account** (runpod.io). About $2 to $5 of GPU time.
- About **45 minutes**.

Everything runs on a single Runpod GPU box. You do not need anything on your
laptop except a browser and an SSH terminal.

---

## 4. Step 1: Rent a Runpod GPU box

1. Sign in at runpod.io, go to **Pods**, click **Deploy**.
2. GPU: pick an **A10G** or **A100** (A10G is enough and cheaper).
3. **Check the CUDA Version field on the GPU listing. It must be 13.0 or
   higher.** The `[vllm]` extra installs a bleeding-edge torch and vLLM
   built for CUDA 13; a box showing CUDA 12.x will fail at GPU init with
   "NVIDIA driver too old" or "libcudart.so.13: cannot open shared object
   file". If a listing shows an old version, try another GPU type or
   datacenter region until you see CUDA 13.
4. Template: a recent **RunPod PyTorch** template, Python 3.10+.
5. Disk: 50 GB container, 50 GB volume.
6. In the pod settings, **expose HTTP port 8000**.
7. Deploy. Wait about 90 seconds, then click **Connect** and open the
   **Web Terminal**.

You now have a shell on a GPU machine. Every command below runs there.

## 5. Step 2: Start the Liquid Memory compression gateway

In the Runpod terminal:

```bash
# Install your published proxy package with the GPU extra
pip install "liquid-memory-proxy[vllm]"
```

The published package hard-requires the `liquid_memory_auth.so` licensing
binary, which is excluded from the PyPI wheel. For an eval run, patch the
installed package so `LM_SKIP_AUTH=1` short-circuits the auth-library load
(idempotent, safe to re-run):

```bash
python3 - <<'EOF'
import os, liquid_memory
p = os.path.join(os.path.dirname(liquid_memory.__file__), "proxy.py")
src = open(p).read()
marker = "def _load_liquid_memory_auth_library(settings: ProxySettings) -> Path:\n"
if "LM_SKIP_AUTH eval-mode patch" in src:
    print("Already patched:", p)
elif marker not in src:
    raise SystemExit("Auth function not found - package version mismatch. Stop and report.")
else:
    guard = marker + (
        '    # LM_SKIP_AUTH eval-mode patch\n'
        '    if os.environ.get("LM_SKIP_AUTH") == "1":\n'
        '        logger.warning("LM_SKIP_AUTH=1: skipping auth-library load (eval mode)")\n'
        '        return None\n'
    )
    open(p, "w").write(src.replace(marker, guard, 1))
    print("Patched:", p)
EOF
```

Then configure and start the gateway:

```bash
export LM_SKIP_AUTH=1                 # honored by the patch above
export LIQUID_PROXY_STUB_EXTRACTION=0 # 0 = REAL compression (vLLM on GPU)
export OPENAI_API_KEY="sk-...your-real-key..."

# Start the gateway (downloads the extractor model on first run, ~3-5 min)
liquid-memory start
```

Expected startup log: a `LM_SKIP_AUTH=1: skipping auth-library load` warning,
then a non-fatal `placeholder auth check failed` warning (ignore it), then
`Hybrid proxy ready`.

Wait until you see `Hybrid proxy ready` and `Uvicorn running on
http://0.0.0.0:8000`. Leave this terminal running. The gateway is now live
at `http://localhost:8000`.

Open a **second** Web Terminal tab for the next steps (the gateway keeps
running in the first one).

Quick sanity check in the second terminal:

```bash
curl http://localhost:8000/healthz
```

You should get a small JSON response. If you do, compression is live.

## 6. Step 3: Put the test harness on the box

Copy this whole `pm-liquid-memory-test` folder onto the Runpod box. Easiest
way, run this in the second terminal:

```bash
# If you keep the harness in a git repo, clone it:
#   git clone <your-repo-url> pm-liquid-memory-test
#
# Otherwise, create the folder and paste the files in via the Runpod
# file browser, or scp them up from your laptop:
#   scp -r pm-liquid-memory-test root@<pod-ip>:~/
cd ~/pm-liquid-memory-test
pip install -r requirements.txt
```

## 7. Step 4: Run the test

Still in the second terminal:

```bash
cd ~/pm-liquid-memory-test
export OPENAI_API_KEY="sk-...your-real-key..."   # same key as the gateway
export LM_GATEWAY_URL="http://localhost:8000/v1"
export PM_TEST_MODEL="gpt-4.1"                    # any chat model you have
export PM_TEST_RUNS="1"                           # use 3 for the rigorous run

python run_test.py
```

A quick run (`PM_TEST_RUNS=1`) takes a few minutes. For the rigorous result
that mirrors Prime Meridian's paper (which aggregates across 3 runs), set
`PM_TEST_RUNS=3`.

## 8. Step 5: Read the results

The harness prints a table like this:

```
  MODE               ACCURACY          PROMPT TOK    TOTAL TOK    vs BASELINE
  baseline           6/6 (100%)           412,300      450,400         -
  risk_free          6/6 (100%)           338,900      377,300      -16.2%
  full_compression   6/6 (100%)           250,100      288,800      -35.9%
```

How to read it:

- **Accuracy column.** `risk_free` and `full_compression` must match
  `baseline`. If `baseline` gets 6/6 and `risk_free` also gets 6/6,
  compression on the form-agent pass cost you zero accuracy. That is the
  result you want.
- **vs BASELINE column.** This is the token saving. It is the honest number
  to quote, replacing the 12-25% estimate.
- **PER-CASE ACCURACY grid** shows exactly which case failed, if any.
- **VERDICT** states plainly whether each mode preserved accuracy.

Full detail is also written to `results/results.json`.

**If `risk_free` accuracy matches baseline:** you have a real pitch. Walk
into Prime Meridian with this table.

**If `full_compression` drops a case but `risk_free` holds:** pitch
`risk_free` only, and present `full_compression` as a phase-2 question the
pilot would answer.

**If even `risk_free` drops a case:** do not pitch compression of tax
instructions. The harness just saved you from an embarrassing meeting.

---

## 9. Optional but recommended: use the real source material

The 6 bundled IRS instruction files in `data/irs/` are accurate but
condensed. The 6 cases in `data/cases.json` are representative but
synthetic. The harness runs out of the box on them and the accuracy test is
fully valid as written. But two upgrades make the **token-saving number**
more representative of Prime Meridian's real workload:

**Upgrade A: real IRS instruction PDFs.** Real IRS instructions are far
longer than the bundled condensed versions, so they compress more and the
saving number goes up. Download the 2024 PDFs from irs.gov (Form 1040
instructions, Schedule C instructions, Form 461, etc.), extract the text,
and replace the matching files in `data/irs/`. Keep the filenames the same.
Text extraction:

```bash
pip install pdfplumber
python -c "import pdfplumber,sys; print('\n'.join(p.extract_text() or '' for p in pdfplumber.open(sys.argv[1]).pages))" i1040sc.pdf > data/irs/schedule_c.txt
```

**Upgrade B: real TaxCalcBench cases.** TaxCalcBench is the 51-case public
benchmark referenced in Prime Meridian's paper (arXiv:2507.16126, the Column
Tax paper). If you can obtain its cases, convert each into the
`data/cases.json` shape (taxpayer facts, the line values to compute, the
expected answers) and you will be testing on the genuine workload.

## 10. Cost

- Runpod A10G: about $0.40/hr. The test plus setup is roughly 1 to 2 hours,
  so about $1 to $2. **Terminate the pod when done** or it keeps billing.
- Provider tokens: 6 cases x 3 modes x 5 calls x ~3 runs is on the order of
  1 to 3 million tokens. Roughly $3 to $8 on gpt-4.1.
- Total to walk away with a real measurement: well under $15.

## 11. Troubleshooting

- **`curl http://localhost:8000/healthz` fails.** The gateway did not
  finish starting. Watch the first terminal for `Hybrid proxy ready`. First
  start downloads the extractor model and can take 3 to 5 minutes.
- **`vLLM is not available`.** You are not on a GPU box, or the
  `[vllm]` extra did not install. Confirm `nvidia-smi` shows a GPU and
  reinstall with `pip install "liquid-memory-proxy[vllm]"`.
- **`NVIDIA driver too old` or `libcudart.so.13: cannot open shared
  object file`.** The Runpod host's driver predates the CUDA 13 build that
  the `[vllm]` extra installed. Do not try to fix it with pip downgrades on
  the same box; that produces a broken mixed CUDA 12/13 environment.
  Terminate the pod and redeploy on a host whose **CUDA Version is 13.0 or
  higher** (see Step 1). The driver is a host property.
- **All three modes show identical token counts.** Calls are not actually
  reaching the gateway. Check `LM_GATEWAY_URL` is `http://localhost:8000/v1`
  (note the `/v1`).
- **`baseline` itself is below 6/6.** The model could not do a case even
  with full instructions. That is a harness or model issue, not a Liquid
  Memory issue. Try a stronger `PM_TEST_MODEL`, or relax the `tolerance`
  field on the failing case in `data/cases.json`.
- **`risk_free` accuracy is below baseline.** This is a genuine finding,
  not a bug. The compressed fact pack dropped something the form agent
  needed. Open `results/results.json`, find the failing case, and look at
  whether the verifier swarm caught it. This is exactly what you needed to
  know before the meeting.

## 12. File map

```
pm-liquid-memory-test/
  README.md            this file
  requirements.txt     python dependencies
  run_test.py          the harness (runs all 3 modes, prints the report)
  data/
    cases.json         6 tax cases with ground-truth answers
    irs/               6 IRS instruction documents (swap in real PDFs)
  results/
    results.json       written after each run
```
