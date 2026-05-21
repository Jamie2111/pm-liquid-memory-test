#!/usr/bin/env python3
# =====================================================================
# Liquid Memory evaluation harness for the Prime Meridian use case.
# ---------------------------------------------------------------------
# Simulates a codebase-style tax pipeline of the kind Prime Meridian
# describes (dedicated form agents, a verifier swarm, and a judge), and
# measures ACCURACY and TOKEN COST under three routing modes:
#
#   baseline          every LLM call goes straight to the provider.
#   risk_free         only the FORM-AGENT calls are routed through the
#                     Liquid Memory compression gateway. The verifier
#                     swarm and the judge read raw, uncompressed text.
#   full_compression  the FORM-AGENT and the VERIFIER-SWARM calls are
#                     both routed through Liquid Memory. The judge still
#                     reads raw.
#
# The point of the test: prove whether compression changes the final
# accuracy, and measure how many tokens each mode saves.
#
# Because every mode runs the SAME cases through the SAME pipeline, the
# baseline mode is the uncompressed reference. Token savings for a mode
# is simply (baseline_total - mode_total) / baseline_total.
#
# Run:  python run_test.py
# See README.md for full setup instructions.
# =====================================================================

import os
import re
import sys
import json
import time

try:
    from openai import OpenAI
except ImportError:
    sys.exit("The 'openai' package is missing. Run:  pip install -r requirements.txt")

# --------------------------------------------------------------------
# Configuration (all overridable via environment variables)
# --------------------------------------------------------------------
MODEL         = os.environ.get("PM_TEST_MODEL", "gpt-4.1")
RUNS          = int(os.environ.get("PM_TEST_RUNS", "1"))
NUM_VERIFIERS = int(os.environ.get("PM_TEST_VERIFIERS", "3"))
OPENAI_KEY    = os.environ.get("OPENAI_API_KEY", "")
LM_GATEWAY    = os.environ.get("LM_GATEWAY_URL", "http://localhost:8000/v1")
HERE          = os.path.dirname(os.path.abspath(__file__))

if not OPENAI_KEY:
    sys.exit("OPENAI_API_KEY is not set. Export your provider key first.")

# Two clients. `direct` talks straight to the provider. `lm` talks to
# the Liquid Memory gateway, which compresses then forwards. The ONLY
# difference is base_url; that single line is the risk boundary.
direct_client = OpenAI(api_key=OPENAI_KEY)
lm_client     = OpenAI(api_key=OPENAI_KEY, base_url=LM_GATEWAY)

# Which roles are routed through Liquid Memory in each mode.
MODES = {
    "baseline":         {"form_agent": False, "verifier": False},
    "risk_free":        {"form_agent": True,  "verifier": False},
    "full_compression": {"form_agent": True,  "verifier": True},
}

# Per-run token ledger: list of dicts, one per LLM call.
LEDGER = []


# --------------------------------------------------------------------
# Low-level LLM call. `document` is the large IRS-instruction text and
# is always sent as its own (longest) user message so the Liquid Memory
# document/instruction splitter selects it as the thing to compress.
# --------------------------------------------------------------------
def llm(role, mode, system, document, instruction):
    use_lm = MODES[mode].get(role, False)
    client = lm_client if use_lm else direct_client
    messages = [
        {"role": "system", "content": system},
        {"role": "user", "content": "IRS INSTRUCTIONS (reference material):\n\n" + document},
        {"role": "user", "content": instruction},
    ]
    last_err = None
    for attempt in range(3):
        try:
            resp = client.chat.completions.create(
                model=MODEL, messages=messages, temperature=0,
            )
            u = resp.usage
            LEDGER.append({
                "mode": mode,
                "role": role,
                "routed_via_lm": use_lm,
                "prompt_tokens": int(getattr(u, "prompt_tokens", 0) or 0),
                "completion_tokens": int(getattr(u, "completion_tokens", 0) or 0),
            })
            return resp.choices[0].message.content or ""
        except Exception as e:  # noqa: BLE001
            last_err = e
            time.sleep(2 * (attempt + 1))
    raise RuntimeError(f"LLM call failed after 3 attempts ({role}/{mode}): {last_err}")


def extract_json(text):
    """Pull the first JSON object out of a model response."""
    if not text:
        return {}
    fenced = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", text, re.DOTALL)
    raw = fenced.group(1) if fenced else None
    if raw is None:
        brace = re.search(r"\{.*\}", text, re.DOTALL)
        raw = brace.group(0) if brace else None
    if raw is None:
        return {}
    try:
        return json.loads(raw)
    except json.JSONDecodeError:
        return {}


def load_irs(case):
    chunks = []
    for fname in case["irs_docs"]:
        path = os.path.join(HERE, "data", "irs", fname)
        with open(path, "r", encoding="utf-8") as f:
            chunks.append(f"=== {fname} ===\n" + f.read().strip())
    return "\n\n".join(chunks)


# --------------------------------------------------------------------
# Pipeline stage 1: the form agent drafts the return.
# --------------------------------------------------------------------
def form_agent(case, irs_text, mode):
    system = (
        "You are a dedicated IRS form agent in a codebase-style tax "
        "preparation system. You compute specific tax-return line values "
        "using ONLY the IRS instructions provided. Be precise with dollar "
        "thresholds, caps, and eligibility conditions."
    )
    keys = ", ".join(case["ask"])
    instruction = (
        f"TAXPAYER FACTS:\n{case['taxpayer_facts']}\n\n"
        f"TASK: {case['ask_description']}\n\n"
        f"Compute these values: {keys}.\n"
        f"Reply with ONLY a JSON object whose keys are exactly [{keys}] and "
        f"whose values are plain numbers (US dollars, no commas, no $ sign, "
        f"no text). Example format: {{\"some_key\": 1234}}"
    )
    return extract_json(llm("form_agent", mode, system, irs_text, instruction))


# --------------------------------------------------------------------
# Pipeline stage 2: the verifier swarm. Each verifier independently
# re-checks the draft. They are given slightly different focus areas so
# the swarm behaves like a real ensemble.
# --------------------------------------------------------------------
VERIFIER_FOCUS = [
    "Focus on arithmetic: recompute every number step by step and check totals.",
    "Focus on dollar thresholds, caps, and bracket breakpoints: confirm the "
    "exact figures used match the IRS instructions for tax year 2024.",
    "Focus on eligibility conditions and filing-status rules: confirm the "
    "taxpayer actually qualifies for each deduction, credit, or treatment.",
]


def verifier(case, draft, irs_text, mode, idx):
    focus = VERIFIER_FOCUS[idx % len(VERIFIER_FOCUS)]
    system = (
        "You are an independent verifier in a tax-preparation verifier "
        "swarm. You are given a draft return and the IRS instructions. "
        "Your job is to find any error in the draft. " + focus
    )
    keys = ", ".join(case["ask"])
    instruction = (
        f"TAXPAYER FACTS:\n{case['taxpayer_facts']}\n\n"
        f"TASK DESCRIPTION: {case['ask_description']}\n\n"
        f"DRAFT VALUES PRODUCED BY THE FORM AGENT:\n{json.dumps(draft)}\n\n"
        f"Check the draft for the keys [{keys}]. If every value is correct "
        f"per the IRS instructions, reply exactly: VERDICT: CORRECT. "
        f"If any value is wrong, reply: VERDICT: ERROR, then on the next "
        f"line give the corrected JSON object with the right values."
    )
    return llm("verifier", mode, system, irs_text, instruction)


# --------------------------------------------------------------------
# Pipeline stage 3: the judge. Always reads raw (never compressed). It
# adjudicates the verifier reports and emits the final answer.
# --------------------------------------------------------------------
def judge(case, draft, reports, irs_text):
    system = (
        "You are the adjudicating judge in a codebase-style tax system. "
        "You receive a draft return and several independent verifier "
        "reports. Weigh them against the IRS instructions and produce the "
        "single correct final answer."
    )
    keys = ", ".join(case["ask"])
    joined = "\n\n".join(f"VERIFIER {i + 1} REPORT:\n{r}" for i, r in enumerate(reports))
    instruction = (
        f"TAXPAYER FACTS:\n{case['taxpayer_facts']}\n\n"
        f"TASK: {case['ask_description']}\n\n"
        f"FORM-AGENT DRAFT:\n{json.dumps(draft)}\n\n"
        f"{joined}\n\n"
        f"Decide the final correct values for [{keys}]. Reply with ONLY a "
        f"JSON object whose keys are exactly [{keys}] and whose values are "
        f"plain numbers (no commas, no $ sign)."
    )
    # The judge is the accuracy backstop; it always reads raw text, so we
    # pass mode="baseline" to force the direct (uncompressed) client.
    return extract_json(llm("judge", "baseline", system, irs_text, instruction))


# --------------------------------------------------------------------
# Scoring
# --------------------------------------------------------------------
def score(final, case):
    tol = case.get("tolerance", 1)
    for key, want in case["expected"].items():
        got = final.get(key)
        if got is None:
            return False, f"{key}: missing"
        try:
            if abs(float(got) - float(want)) > tol:
                return False, f"{key}: got {got}, expected {want}"
        except (TypeError, ValueError):
            return False, f"{key}: got {got!r}, not numeric"
    return True, "ok"


def run_case(case, mode):
    irs_text = load_irs(case)
    draft = form_agent(case, irs_text, mode)
    reports = [verifier(case, draft, irs_text, mode, i) for i in range(NUM_VERIFIERS)]
    final = judge(case, draft, reports, irs_text)
    ok, detail = score(final, case)
    return {"case": case["id"], "mode": mode, "passed": ok,
            "detail": detail, "final": final}


# --------------------------------------------------------------------
# Main
# --------------------------------------------------------------------
def main():
    with open(os.path.join(HERE, "data", "cases.json"), "r", encoding="utf-8") as f:
        cases = json.load(f)

    print("=" * 72)
    print("  LIQUID MEMORY x PRIME MERIDIAN  -  ACCURACY & TOKEN TEST")
    print("=" * 72)
    print(f"  Model: {MODEL}    Runs: {RUNS}    Verifiers/case: {NUM_VERIFIERS}")
    print(f"  Cases: {len(cases)}    LM gateway: {LM_GATEWAY}")
    print("=" * 72)

    results = []
    for run_i in range(1, RUNS + 1):
        for mode in MODES:
            for case in cases:
                tag = f"run {run_i}/{RUNS}  {mode:<17} {case['id']}"
                try:
                    r = run_case(case, mode)
                    r["run"] = run_i
                    results.append(r)
                    print(f"  {tag:<60} {'PASS' if r['passed'] else 'FAIL'}"
                          + ("" if r["passed"] else f"  ({r['detail']})"))
                except Exception as e:  # noqa: BLE001
                    results.append({"case": case["id"], "mode": mode,
                                    "run": run_i, "passed": False,
                                    "detail": f"ERROR: {e}", "final": {}})
                    print(f"  {tag:<60} ERROR  ({e})")

    # ---- aggregate accuracy ----
    print()
    print("=" * 72)
    print("  RESULTS")
    print("=" * 72)

    tok = {m: {"prompt": 0, "completion": 0} for m in MODES}
    for row in LEDGER:
        tok[row["mode"]]["prompt"] += row["prompt_tokens"]
        tok[row["mode"]]["completion"] += row["completion_tokens"]

    base_total = tok["baseline"]["prompt"] + tok["baseline"]["completion"]

    print()
    print(f"  {'MODE':<19}{'ACCURACY':<16}{'PROMPT TOK':>13}"
          f"{'TOTAL TOK':>13}{'vs BASELINE':>14}")
    print("  " + "-" * 68)
    for mode in MODES:
        rows = [r for r in results if r["mode"] == mode]
        passed = sum(1 for r in rows if r["passed"])
        total = len(rows)
        pct = (100.0 * passed / total) if total else 0.0
        mtotal = tok[mode]["prompt"] + tok[mode]["completion"]
        if base_total and mode != "baseline":
            delta = f"-{100.0 * (base_total - mtotal) / base_total:.1f}%"
        else:
            delta = "-"
        print(f"  {mode:<19}{f'{passed}/{total} ({pct:.0f}%)':<16}"
              f"{tok[mode]['prompt']:>13,}{mtotal:>13,}{delta:>14}")

    # ---- per-case accuracy grid ----
    print()
    print("  PER-CASE ACCURACY (pass count across runs)")
    print("  " + "-" * 68)
    case_ids = [c["id"] for c in cases]
    header = f"  {'case':<32}" + "".join(f"{m:>17}" for m in MODES)
    print(header)
    for cid in case_ids:
        line = f"  {cid:<32}"
        for mode in MODES:
            rows = [r for r in results if r["mode"] == mode and r["case"] == cid]
            p = sum(1 for r in rows if r["passed"])
            line += f"{f'{p}/{len(rows)}':>17}"
        print(line)

    # ---- verdict ----
    print()
    print("  VERDICT")
    print("  " + "-" * 68)
    base_pass = sum(1 for r in results if r["mode"] == "baseline" and r["passed"])
    base_n = sum(1 for r in results if r["mode"] == "baseline")
    for mode in ("risk_free", "full_compression"):
        mp = sum(1 for r in results if r["mode"] == mode and r["passed"])
        mn = sum(1 for r in results if r["mode"] == mode)
        mtotal = tok[mode]["prompt"] + tok[mode]["completion"]
        save = (100.0 * (base_total - mtotal) / base_total) if base_total else 0.0
        if mp >= base_pass:
            print(f"  {mode}: accuracy preserved ({mp}/{mn} vs baseline "
                  f"{base_pass}/{base_n}). Token saving {save:.1f}%.")
        else:
            print(f"  {mode}: ACCURACY DROPPED ({mp}/{mn} vs baseline "
                  f"{base_pass}/{base_n}). Token saving {save:.1f}% is NOT "
                  f"worth it. Investigate the failing cases above.")

    # ---- persist ----
    out = os.path.join(HERE, "results", "results.json")
    with open(out, "w", encoding="utf-8") as f:
        json.dump({"model": MODEL, "runs": RUNS, "verifiers": NUM_VERIFIERS,
                   "tokens": tok, "results": results, "ledger": LEDGER},
                  f, indent=2)
    print()
    print(f"  Full detail written to {out}")
    print("=" * 72)


if __name__ == "__main__":
    main()
