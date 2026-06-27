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


if __name__ == "__main__":
    print("=== Testing status ===")
    test_status()

    print("\n=== Testing queries ===")
    test_query()

    print("\n=== Testing streaming ===")
    test_streaming()

    print("\n=== Testing hybrid search ===")
    test_hybrid_search()
    
    print("\n✓ All tests passed")