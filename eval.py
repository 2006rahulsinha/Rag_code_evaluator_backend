# backend/eval.py
import requests
import json

BASE = "http://localhost:8000"

EVAL_SET = [
    {
        "question": "how is pass_context implemented?",
        "expected_files": ["src/click/decorators.py"],
    },
    {
        "question": "how does click handle argument parsing?",
        "expected_files": ["src/click/parser.py"],
    },
    {
        "question": "how are commands defined and registered?",
        "expected_files": ["src/click/core.py"],
    },
    {
        "question": "how does click format help text?",
        "expected_files": ["src/click/formatting.py", "src/click/core.py"],  
    },
    {
        "question": "how does click handle exceptions?",
        "expected_files": ["src/click/exceptions.py"],
    },
    {
        "question": "how is the context object structured?",
        "expected_files": ["src/click/core.py"],
    },
    {
        "question": "how does click handle type conversion?",
        "expected_files": ["src/click/types.py", "tests/test_types.py"],  
    },
    {
        "question": "how are options defined in click?",
        "expected_files": ["src/click/decorators.py", "src/click/parser.py"],  
    },
    {
        "question": "how does click handle terminal output and echo?",
        "expected_files": ["src/click/utils.py"],
    },
    {
        "question": "how does the make_context method work?",
        "expected_files": ["src/click/core.py"],
    },
]


def normalize(path: str) -> str:

    return path.replace("\\", "/").lower()


def run_eval():
    print("=" * 55)
    print("RAG RETRIEVAL EVALUATION")
    print("=" * 55)

    passed   = 0
    failed   = 0
    results  = []

    for i, case in enumerate(EVAL_SET):
        question      = case["question"]
        expected_files = [normalize(f) for f in case["expected_files"]]

        r = requests.post(f"{BASE}/query", json={"question": question})
        data = r.json()


        returned_files = [normalize(s["file"]) for s in data["sources"]]
        top_score      = data["sources"][0]["score"] if data["sources"] else 0


        hit = any(
            any(exp in ret for ret in returned_files)
            for exp in expected_files
        )

        status = "✓ PASS" if hit else "✗ FAIL"
        if hit:
            passed += 1
        else:
            failed += 1

        results.append({
            "question":      question,
            "expected":      expected_files,
            "returned":      returned_files,
            "hit":           hit,
            "top_score":     top_score,
        })

        print(f"\n[{i+1:02d}] {status}")
        print(f"  Q: {question}")
        print(f"  Expected:  {expected_files}")
        print(f"  Got:       {returned_files[0]}")
        print(f"  Top score: {top_score}")
        print(f"  Top rerank score: {data['sources'][0].get('rerank_score', 'n/a')}")

    total    = len(EVAL_SET)
    accuracy = round(passed / total * 100, 1)
    
    print("\n" + "=" * 55)
    print(f"RESULTS:  {passed}/{total} correct")
    print(f"ACCURACY: {accuracy}%")
    print("=" * 55)

    if failed > 0:
        print("\nFailed cases:")
        for r in results:
            if not r["hit"]:
                print(f"  - {r['question']}")
                print(f"    Expected: {r['expected']}")
                print(f"    Got:      {r['returned']}")

    return accuracy


if __name__ == "__main__":
    run_eval()