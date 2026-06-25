# backend/test_backend.py
import requests

BASE = "http://localhost:8000"

def test_status():
    r = requests.get(f"{BASE}/status")
    print("STATUS:", r.json())
    assert r.status_code == 200

def test_ingest():
    r = requests.post(f"{BASE}/ingest", json={
        "github_url": "https://github.com/pallets/flask"
    })
    print("INGEST:", r.json())
    assert r.status_code == 200
    assert r.json()["chunks_indexed"] > 0

def test_query():
    questions = [
        "where is routing handled?",
        "how does flask handle errors?",
        "what does the app context do?",
    ]
    for q in questions:
        r = requests.post(f"{BASE}/query", json={"question": q})
        data = r.json()
        print(f"\nQ: {q}")
        print(f"A: {data['answer'][:300]}...")   # truncate long answers
        print(f"Sources: {[s['file'] for s in data['sources']]}")
        assert r.status_code == 200
        assert len(data["sources"]) > 0

if __name__ == "__main__":
    print("=== Testing status ===")
    test_status()

    print("\n=== Testing ingest (takes ~30s) ===")
    test_ingest()

    print("\n=== Testing queries ===")
    test_query()

    print("\n✓ All tests passed")