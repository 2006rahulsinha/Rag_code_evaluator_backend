import requests
import json
import re
from query import analyze_rerank_thresholds, multi_query_retrieve
BASE      = "http://localhost:8000"
OLLAMA    = "http://localhost:11434"
JUDGE_MODEL = "mistral"   # same model you use for generation


# ----------------------------------------------------------------
# EVAL SET — question + expected file
# ----------------------------------------------------------------
# backend/eval.py — replace EVAL_SET

EVAL_SET = [
    # --- core command system ---
    {
        "question":       "how is pass_context implemented?",
        "expected_files": ["src/click/decorators.py"],
    },
    {
        "question":       "how are commands defined and registered?",
        "expected_files": ["src/click/core.py"],
    },
    {
        "question":       "how does the make_context method work?",
        "expected_files": ["src/click/core.py"],
    },
    {
        "question":       "how does click invoke a command?",
        "expected_files": ["src/click/core.py"],
    },
    {
        "question":       "how does click handle command groups?",
        "expected_files": ["src/click/core.py"],
    },

    # --- arguments and options ---
    {
        "question":       "how does click handle argument parsing?",
        "expected_files": ["src/click/parser.py"],
    },
    {
        "question":       "how are options defined in click?",
        "expected_files": ["src/click/decorators.py", "src/click/parser.py"],
    },
    {
        "question":       "how does click handle required arguments?",
        "expected_files": ["src/click/core.py", "src/click/decorators.py"],
    },
    {
        "question":       "how does click handle default values for options?",
        "expected_files": ["src/click/core.py"],
    },
    {
        "question":       "how does click handle multiple values for an option?",
        "expected_files": ["src/click/core.py", "src/click/decorators.py"],
    },

    # --- types ---
    {
        "question":       "how does click handle type conversion?",
        "expected_files": ["src/click/types.py", "tests/test_types.py"],
    },
    {
        "question":       "how is the choice type implemented?",
        "expected_files": ["src/click/types.py"],
    },
    {
        "question":       "how does click handle file path types?",
        "expected_files": ["src/click/types.py"],
    },
    {
        "question":       "how does click validate integer input?",
        "expected_files": ["src/click/types.py"],
    },

    # --- context ---
    {
        "question":       "how is the context object structured?",
        "expected_files": ["src/click/core.py"],
    },
    {
        "question":       "how does click manage context inheritance?",
        "expected_files": ["src/click/core.py"],
    },
    {
        "question":       "how does context cleanup work in click?",
        "expected_files": ["src/click/core.py"],
    },

    # --- output and formatting ---
    {
        "question":       "how does click handle terminal output and echo?",
        "expected_files": ["src/click/utils.py"],
    },
    {
        "question":       "how does click format help text?",
        "expected_files": ["src/click/formatting.py", "src/click/core.py"],
    },
    {
        "question":       "how does click handle colored output?",
        "expected_files": ["src/click/utils.py", "src/click/_compat.py"],
    },
    {
        "question":       "how does click handle progress bars?",
        "expected_files": ["src/click/termui.py"],
    },

    # --- exceptions and errors ---
    {
        "question":       "how does click handle exceptions?",
        "expected_files": ["src/click/exceptions.py"],
    },
    {
        "question":       "how does click handle bad parameter errors?",
        "expected_files": ["src/click/exceptions.py"],
    },
    {
        "question":       "how does click handle user abort?",
        "expected_files": ["src/click/exceptions.py"],
    },

    # --- testing ---
    {
        "question":       "how does click support testing CLI applications?",
        "expected_files": ["src/click/testing.py"],
    },
]

# ----------------------------------------------------------------
# HELPERS
# ----------------------------------------------------------------
def normalize(path: str) -> str:
    return path.replace("\\", "/").lower()


# tracks how often the judge's output couldn't be parsed cleanly,
# so a noisy/uncooperative judge model doesn't silently distort metrics
JUDGE_STATS = {"calls": 0, "fallback_0_5": 0, "fallback_full_scan": 0}


def llm_judge(prompt: str) -> str:
    """Ask Ollama to judge something — returns raw text response."""
    response = requests.post(
        f"{OLLAMA}/api/chat",
        json={
            "model":    JUDGE_MODEL,
            "messages": [{"role": "user", "content": prompt}],
            "stream":   False,
            "options":  {"temperature": 0},   # deterministic judging
        }
    )
    response.raise_for_status()
    return response.json()["message"]["content"].strip()

def build_threshold_eval_samples(eval_set: list[dict] = EVAL_SET) -> list[dict]:
    samples = []
    for case in eval_set:
        question = case["question"]
        chunks   = multi_query_retrieve(question, top_k=15)  # pre-filter candidate pool
        samples.append({
            "question":       question,
            "chunks":         chunks,
            "relevant_files": {normalize(f) for f in case["expected_files"]},
        })
    return samples


def run_threshold_analysis():
    print("Building candidate chunks for threshold analysis...")
    samples = build_threshold_eval_samples()
    analyze_rerank_thresholds(samples)
def extract_score(text: str) -> float:
    # only look at the last 20 chars — judge was told to reply with ONLY a number
    # so the score should be at the very end, not buried in explanation text
    JUDGE_STATS["calls"] += 1

    tail    = text.strip()[-20:]
    matches = re.findall(r"\b(0\.\d+|1\.0|0|1)\b", tail)
    if matches:
        try:
            val = float(matches[-1])
            if 0.0 <= val <= 1.0:
                return val
        except ValueError:
            pass
    # fallback: scan full text
    matches = re.findall(r"\b(0\.\d+|1\.0)\b", text)
    if matches:
        JUDGE_STATS["fallback_full_scan"] += 1
        for m in matches:
            try:
                val = float(m)
                if 0.0 <= val <= 1.0:
                    return val
            except ValueError:
                continue

    # total parse failure — log it loudly, this silently injects a
    # "neutral" score into averages otherwise
    JUDGE_STATS["fallback_0_5"] += 1
    print(f"\n  [judge parse failure] raw output: {text[:120]!r}")
    return 0.5


def judge_score_avg(prompt: str, n: int = 1) -> float:
    """Run the judge n times and average, to smooth single-call noise.
    n=1 by default (no extra latency); bump to 2-3 when you need a more
    stable number, e.g. for threshold-tuning decisions."""
    scores = [extract_score(llm_judge(prompt)) for _ in range(n)]
    return round(sum(scores) / len(scores), 3)


# ----------------------------------------------------------------
# METRIC 1 — Retrieval Accuracy (rule-based, no LLM needed)
# Did the expected file appear in the top 5 retrieved sources?
# ----------------------------------------------------------------
def measure_retrieval_accuracy(expected_files: list[str], sources: list[dict]) -> bool:
    returned     = [normalize(s["file"]) for s in sources]
    expected_norm = [normalize(f) for f in expected_files]
    return any(
        any(exp in ret for ret in returned)
        for exp in expected_norm
    )


# ----------------------------------------------------------------
# METRIC 2 — Context Precision (LLM judge)
# Of the 5 retrieved chunks, how many actually contributed to
# answering the question? High noise = low precision.
#
# NOTE: this judges child_content — the same tight chunk the reranker
# already scored — NOT parent_content (which is what's actually sent
# to the LLM in the final prompt). Keep this in mind when interpreting
# the score: it measures retrieval/rerank quality, not final prompt
# quality. If you want to measure what the LLM actually saw, judge
# parent_content instead (see PRECISION_JUDGE_FIELD below).
# ----------------------------------------------------------------
PRECISION_JUDGE_FIELD = "child_content"  # switch to "parent_content" to judge what the LLM actually sees
PRECISION_SNIPPET_CHARS = 1200  # was 500 — too short risks judging on a truncated, misleading slice
PRECISION_JUDGE_REPEATS = 1     # bump to 2-3 for more stable scores when tuning thresholds

def measure_context_precision(
    question: str,
    answer: str,
    sources: list[dict]
) -> float:
    useful = 0
    for source in sources:
        snippet = source.get(PRECISION_JUDGE_FIELD, source.get("content", ""))[:PRECISION_SNIPPET_CHARS]
        prompt = f"""Did the following code snippet contribute useful information
to answering the question? Answer with a score between 0 and 1.
0 = completely irrelevant, 1 = directly relevant and useful.
Reply with ONLY a number between 0 and 1, nothing else.

Question: {question}

Code snippet from {source['file']}:
{snippet}

Score:"""
        score   = judge_score_avg(prompt, n=PRECISION_JUDGE_REPEATS)
        useful += score

    # average usefulness across all retrieved chunks
    return round(useful / len(sources), 3) if sources else 0.0


# ----------------------------------------------------------------
# METRIC 3 — Answer Faithfulness (LLM judge)
# Did the LLM only say things supported by the retrieved context?
# Catches hallucination — the LLM making things up not in the code.
# ----------------------------------------------------------------
def measure_faithfulness(
    answer: str,
    sources: list[dict]
) -> float:
    context = "\n\n".join(
        f"[{s['file']}]\n{s.get('child_content', s.get('content', ''))[:400]}"
        for s in sources
    )
    prompt = f"""Given only the following code snippets as context, score how
faithful the answer is to that context.
1.0 = every claim in the answer is supported by the code snippets
0.0 = the answer contains claims not found in the code snippets at all
Reply with ONLY a number between 0 and 1, nothing else.

Context (retrieved code):
{context}

Answer to evaluate:
{answer[:600]}

Faithfulness score:"""

    return judge_score_avg(prompt)


# ----------------------------------------------------------------
# METRIC 4 — Answer Relevance (LLM judge)
# Does the answer actually address what was asked?
# A faithful but off-topic answer scores low here.
# ----------------------------------------------------------------
def measure_answer_relevance(question: str, answer: str) -> float:
    prompt = f"""Score how well the answer addresses the question asked.
1.0 = directly and completely answers the question
0.5 = partially answers or is vague
0.0 = does not answer the question at all
Reply with ONLY a number between 0 and 1, nothing else.

Question: {question}

Answer: {answer[:600]}

Relevance score:"""

    return judge_score_avg(prompt)


# ----------------------------------------------------------------
# MAIN EVAL RUNNER
# ----------------------------------------------------------------
def run_eval(verbose: bool = True):
    print("=" * 60)
    print("RAG EVALUATION PIPELINE")
    print("=" * 60)

    results = []

    for i, case in enumerate(EVAL_SET):
        question      = case["question"]
        expected_files = case["expected_files"]

        if verbose:
            print(f"\n[{i+1:02d}] {question}")

        # run the RAG pipeline
        r    = requests.post(f"{BASE}/query", json={"question": question})
        data = r.json()

        answer  = data["answer"]
        sources = data["sources"]

        # measure all 4 metrics
        retrieval_hit = measure_retrieval_accuracy(expected_files, sources)

        if verbose:
            print(f"  Retrieval:  {'✓ PASS' if retrieval_hit else '✗ FAIL'}")
            print(f"  Measuring context precision...", end=" ", flush=True)

        precision   = measure_context_precision(question, answer, sources)
        faithfulness = measure_faithfulness(answer, sources)
        relevance   = measure_answer_relevance(question, answer)
        
        if verbose:
            print(f"\r  Context precision:   {precision:.3f}")
            print(f"  Answer faithfulness: {faithfulness:.3f}")
            print(f"  Answer relevance:    {relevance:.3f}")
            print(f"  Top source: {sources[0]['file'] if sources else 'none'}")

        results.append({
            "question":         question,
            "retrieval_hit":    retrieval_hit,
            "precision":        precision,
            "faithfulness":     faithfulness,
            "relevance":        relevance,
        })

    # ----------------------------------------------------------------
    # SUMMARY
    # ----------------------------------------------------------------
    total = len(results)
    retrieval_acc  = sum(r["retrieval_hit"] for r in results) / total
    avg_precision  = sum(r["precision"]     for r in results) / total
    avg_faithful   = sum(r["faithfulness"]  for r in results) / total
    avg_relevance  = sum(r["relevance"]     for r in results) / total

    # composite score — weighted average of all 4 metrics
    composite = (
        retrieval_acc * 0.4 +   # retrieval matters most
        avg_precision * 0.2 +
        avg_faithful  * 0.2 +
        avg_relevance * 0.2
    )

    print("\n" + "=" * 60)
    print("RESULTS SUMMARY")
    print("=" * 60)
    print(f"Retrieval Accuracy:   {retrieval_acc:.1%}  (did right file show up?)")
    print(f"Context Precision:    {avg_precision:.3f} (were retrieved chunks useful?)")
    print(f"Answer Faithfulness:  {avg_faithful:.3f} (did LLM avoid hallucinating?)")
    print(f"Answer Relevance:     {avg_relevance:.3f} (did answer address question?)")
    print(f"─" * 60)
    print(f"Composite Score:      {composite:.3f}")
    print("=" * 60)

    # flag weak spots
    print("\nWeak spots to improve:")
    if retrieval_acc < 0.8:
        print("  ⚠ Retrieval accuracy below 80% — improve chunking or hybrid search")
    if avg_precision < 0.6:
        print("  ⚠ Context precision low — too many irrelevant chunks getting through")
    if avg_faithful < 0.7:
        print("  ⚠ Faithfulness low — LLM may be hallucinating, tighten your prompt")
    if avg_relevance < 0.7:
        print("  ⚠ Relevance low — answers are vague, improve prompt or use bigger model")

    # judge reliability report — if fallback rate is high, treat the
    # scores above with caution; the judge itself may be the noise source
    total_judge_calls = JUDGE_STATS["calls"]
    if total_judge_calls:
        fallback_rate = JUDGE_STATS["fallback_0_5"] / total_judge_calls
        print(f"\nJudge reliability:")
        print(f"  Total judge calls:        {total_judge_calls}")
        print(f"  Full-text-scan fallbacks: {JUDGE_STATS['fallback_full_scan']}")
        print(f"  Parse failures (→ 0.5):   {JUDGE_STATS['fallback_0_5']} ({fallback_rate:.1%})")
        if fallback_rate > 0.05:
            print(f"  ⚠ >5% of judge calls failed to parse — precision/faithfulness/")
            print(f"    relevance scores above may be distorted by injected 0.5 defaults.")
            print(f"    Consider a stricter judge prompt or a different judge model.")

    # save results to JSON so you can track improvement over time
    with open("eval_results.json", "w") as f:
        json.dump({
            "summary": {
                "retrieval_accuracy": retrieval_acc,
                "context_precision":  avg_precision,
                "answer_faithfulness": avg_faithful,
                "answer_relevance":   avg_relevance,
                "composite":          composite,
            },
            "judge_reliability": JUDGE_STATS,
            "per_question": results,
        }, f, indent=2)
    print("\nFull results saved to eval_results.json")

    return composite


if __name__ == "__main__":
    # run_threshold_analysis()
    run_eval()