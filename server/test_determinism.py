"""
Via - Determinism Test

Runs one pairwise comparison twice through the live pipeline and asserts
the two verdicts are byte-for-byte identical. Same images in, same
verdict out: this is what temperature 0 plus a fixed seed buys.

Usage:
    1. Make sure Ollama is running (ollama serve)
    2. Make sure the server is running (python server.py)
    3. Run: python test_determinism.py

Pass optional pano ids to test a specific pair:
    python test_determinism.py <early_pano_id> <late_pano_id> <heading>
"""

import json
import sys
import time

import requests

SERVER = "http://localhost:5000"

# Default pair: Largo Preneste, Rome, 2008 vs 2025 imagery.
DEFAULT_EARLY = {"pano_id": "47x1tHcNc-nd5wD3i-aQEw", "heading": 146.0,
                 "pitch": 0.0, "year": "2008"}
DEFAULT_LATE = {"pano_id": "Dpgy8eH_lXO4vkldh5-wvw", "heading": 151.0,
                "pitch": 3.0, "year": "2025"}

COMPARED_FIELDS = ("verdict", "confidence", "changes_observed",
                   "obstruction", "obstruction_cause")


def check_server():
    try:
        r = requests.get(f"{SERVER}/health", timeout=5)
        data = r.json()
    except Exception as e:
        print(f"ERROR: Cannot connect to server at {SERVER}. "
              f"Run 'python server.py' first.\n  Details: {e}")
        return False
    if data.get("ollama") != "connected":
        print("ERROR: Ollama is not connected. Run 'ollama serve' first.")
        return False
    if not data.get("model"):
        print("ERROR: Model not installed. "
              "Run 'ollama pull gemma3:4b' first.")
        return False
    print(f"Server OK. Model: {data['model']}")
    return True


def analyze_once(early, late):
    r = requests.post(
        f"{SERVER}/analyze-pair",
        json={"early": early, "late": late},
        timeout=600,
    )
    data = r.json()
    if "error" in data:
        raise RuntimeError(data["error"])
    return data


def main():
    if not check_server():
        sys.exit(1)

    early, late = dict(DEFAULT_EARLY), dict(DEFAULT_LATE)
    if len(sys.argv) >= 3:
        early["pano_id"] = sys.argv[1]
        late["pano_id"] = sys.argv[2]
    if len(sys.argv) >= 4:
        early["heading"] = late["heading"] = float(sys.argv[3])

    print(f"\nComparing {early['pano_id']} ({early.get('year', '?')}) "
          f"with {late['pano_id']} ({late.get('year', '?')}), twice.\n")

    runs = []
    for i in range(2):
        print(f"Run {i + 1}/2...", end=" ", flush=True)
        start = time.time()
        result = analyze_once(early, late)
        print(f"verdict={result['verdict']} "
              f"confidence={result['confidence']} "
              f"({time.time() - start:.1f}s)")
        runs.append({k: result.get(k) for k in COMPARED_FIELDS})

    print()
    if runs[0] == runs[1]:
        print("PASS: both runs returned identical output.")
        print(json.dumps(runs[0], indent=2))
        sys.exit(0)

    print("FAIL: runs differ.")
    for i, run in enumerate(runs):
        print(f"\nRun {i + 1}:")
        print(json.dumps(run, indent=2))
    sys.exit(1)


if __name__ == "__main__":
    main()
