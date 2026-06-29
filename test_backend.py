# backend/test_backend.py
import requests
import json

BASE = "http://localhost:8000"


def test_status():
    r = requests.get(f"{BASE}/status")
    print("STATUS:", r.json())
    assert r.status_code == 200


# test_backend.py
def test_query():
    questions = [
        "how are commands defined in click?",
        "how does click handle argument parsing?",
        "what does the pass_context decorator do?",
    ]
    for q in questions:
        r = requests.post(f"{BASE}/query", json={"question": q})
        data = r.json()
        print(f"\nQ: {q}")
        print(f"A: {data['answer'][:300]}...")
        print(f"Sources: {[s['file'] for s in data['sources']]}")
        print(f"Top score: {data['sources'][0]['score']}")
        assert r.status_code == 200
        assert len(data["sources"]) > 0


def test_streaming():
    print("\nQ: how does click handle command groups?")
    print("A: ", end="", flush=True)

    with requests.post(
        f"{BASE}/query/stream",
        json={"question": "how does click handle command groups?"},
        stream=True
    ) as r:
        for line in r.iter_lines():
            if not line:
                continue
            raw = line.decode("utf-8").replace("data: ", "")
            data = json.loads(raw)

            if data["type"] == "token":
                print(data["token"], end="", flush=True)
            elif data["type"] == "sources":
                print(f"Sources: {[s['file'] for s in data['sources']]}\n")
            elif data["type"] == "done":
                print("\n✓ Stream complete")
def test_hybrid_search():
    print("\n=== Comparing retrieval methods ===")
    question = "how does pass_context work?"

    # test hybrid
    r = requests.post(f"{BASE}/query", json={"question": question})
    data = r.json()
    print(f"\nQ: {question}")
    print(f"Top sources:")
    for s in data["sources"]:
        print(f"  {s['file']}:{s['line_start']} — RRF score: {s['score']}")
    print(f"A: {data['answer'][:400]}...")
def test_memory():
    print("\n=== Testing conversation memory ===")
    history = []

    questions = [
        "what does pass_context do?",
        "show me an example of that",       # follow-up — uses "that"
        "where exactly is it defined?",     # follow-up — uses "it"
    ]

    for question in questions:
        print(f"\nQ: {question}")

        r = requests.post(f"{BASE}/query/memory", json={
            "question": question,
            "history":  history,
        })
        data = r.json()

        print(f"Contextualized: {data['contextualized_query']}")
        print(f"A: {data['answer'][:300]}...")
        print(f"Sources: {[s['file'] for s in data['sources']]}")

        # update history for next turn
        history.append({"role": "user",      "content": question})
        history.append({"role": "assistant", "content": data["answer"]})

def test_query_expansion():
    print("\n=== Testing query expansion ===")

    # these questions use vague phrasing — expansion should help
    questions = [
        "how do I make a CLI command?",         # vague user phrasing
        "what handles errors in click?",         # ambiguous
        "how do I get the current context?",     # natural language
    ]

    for q in questions:
        print(f"\nQ: {q}")
        r = requests.post(f"{BASE}/query", json={"question": q})
        data = r.json()
        print(f"Sources: {[s['file'] for s in data['sources']]}")
        print(f"A: {data['answer'][:200]}...")
        assert r.status_code == 200
if __name__ == "__main__":
    print("=== Testing status ===")
    test_status()

    print("\n=== Testing queries ===")
    test_query()

    print("\n=== Testing streaming ===")
    test_streaming()

    print("\n=== Testing hybrid search ===")
    test_hybrid_search()
    
    print("\n=== Testing memory ===")
    test_memory()
    print("\n=== Testing query expansion ===")
    test_query_expansion()
    print("\n✓ All tests passed")