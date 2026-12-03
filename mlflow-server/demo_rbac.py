import os, getpass, datetime, requests

B = "http://localhost:5000/api/2.0/mlflow"
pw = {}
for n in ["muskan", "kashish", "abdullah", "grader"]:
    pw[n] = os.environ.get("MLFLOW_PW_" + n.upper()) or getpass.getpass(n + " password: ")

rows = []
def req(user, method, path, body=None):
    auth = (user, pw[user]) if user else None
    return requests.request(method, B + path, json=body, auth=auth, timeout=20)

def row(num, label, expected, r):
    got = r.status_code
    res = "PASS" if got == expected else "FAIL"
    rows.append((num, label, expected, got, res))
    return r

row(1, "Unauthenticated access", 401, req(None, "GET", "/experiments/search?max_results=5"))
row(2, "Muskan accesses BERT", 200, req("muskan", "GET", "/experiments/get?experiment_id=1"))
row(3, "Kashish edits BERT (rename)", 403, req("kashish", "POST", "/experiments/update", {"experiment_id": "1", "new_name": "hacked"}))
ra = row(4, "Abdullah logs an LLM run", 200, req("abdullah", "POST", "/runs/create", {"experiment_id": "2", "start_time": 0}))
rm = row(5, "Muskan logs an LLM run", 200, req("muskan", "POST", "/runs/create", {"experiment_id": "2", "start_time": 0}))
row(6, "Grader views BERT results", 200, req("grader", "GET", "/experiments/get?experiment_id=1"))
row(7, "Grader views LLM results", 200, req("grader", "GET", "/experiments/get?experiment_id=2"))
row(8, "Grader creates a run", 403, req("grader", "POST", "/runs/create", {"experiment_id": "2", "start_time": 0}))
row(9, "Grader edits experiment metadata", 403, req("grader", "POST", "/experiments/update", {"experiment_id": "2", "new_name": "x"}))
row(10, "Grader deletes an experiment", 403, req("grader", "POST", "/experiments/delete", {"experiment_id": "1"}))
row(11, "Grader modifies model aliases", 403,
    req("grader", "POST", "/registered-models/alias",
        {"name": "ReviewPulse-BERT", "alias": "grader-test", "version": "1"}))
r12a = req("kashish", "POST", "/registered-models/create", {"name": "demo-kashish-model"})
row(12, "Unauthorised model management (Kashish creates model)", 403, r12a)

# remove the two demo runs (Muskan has MANAGE on experiment 2)
for r in (ra, rm):
    if r.status_code == 200:
        req("muskan", "POST", "/runs/delete", {"run_id": r.json()["run"]["info"]["run_id"]})

stamp = datetime.datetime.now().isoformat(timespec="seconds")
lines = [f"ReviewPulse RBAC demo, {stamp}", f"{'#':<3} {'Demonstration':<55} {'Expect':<7} {'Got':<5} Result"]
for n, l, e, g, res in rows:
    lines.append(f"{n:<3} {l:<55} {e:<7} {str(g):<5} {res}")
done = [x for x in rows if x[4] in ("PASS", "FAIL")]
lines.append(f"{sum(x[4]=='PASS' for x in done)} of {len(done)} executed checks passed")
print("\n".join(lines))
open("demo_evidence.txt", "w").write("\n".join(lines) + "\n")
print("saved demo_evidence.txt")
