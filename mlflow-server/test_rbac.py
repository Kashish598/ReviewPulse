import os, getpass, json, datetime
import requests

BASE = "http://localhost:5000/api/2.0/mlflow"
pw = {}
for n in ["muskan", "kashish", "abdullah", "grader"]:
    pw[n] = os.environ.get("MLFLOW_PW_" + n.upper()) or getpass.getpass(n + " password: ")

out = []
def call(user, label, method, path, expect, body=None):
    auth = (user, pw[user]) if user else None
    r = requests.request(method, BASE + path, json=body, auth=auth, timeout=20)
    ok = "PASS" if r.status_code == expect else "FAIL"
    line = f"{ok} | {label} | got {r.status_code}, expected {expect}"
    print(line); out.append(line)
    return r

def new_run(user, exp, label, expect):
    r = call(user, label, "POST", "/runs/create", expect, {"experiment_id": exp, "start_time": 0})
    return r.json()["run"]["info"]["run_id"] if r.status_code == 200 else None

call(None, "No login, search experiments", "GET", "/experiments/search?max_results=5", 401)
call("muskan", "Muskan reads BERT experiment", "GET", "/experiments/get?experiment_id=1", 200)
call("kashish", "Kashish reads BERT experiment", "GET", "/experiments/get?experiment_id=1", 200)
call("kashish", "Kashish renames BERT experiment", "POST", "/experiments/update", 403, {"experiment_id": "1", "new_name": "hacked-name"})
call("kashish", "Kashish creates run in BERT", "POST", "/runs/create", 403, {"experiment_id": "1", "start_time": 0})
call("kashish", "Kashish deletes BERT experiment", "POST", "/experiments/delete", 403, {"experiment_id": "1"})
a = new_run("abdullah", "2", "Abdullah creates run in LLM experiment", 200)
k = new_run("kashish", "2", "Kashish creates run in LLM experiment", 200)
m = new_run("muskan", "2", "Muskan creates run in LLM experiment", 200)
if a:
    call("abdullah", "Abdullah logs param on own run", "POST", "/runs/log-parameter", 200, {"run_id": a, "key": "prompt", "value": "v-test"})
    call("abdullah", "Abdullah logs metric on own run", "POST", "/runs/log-metric", 200, {"run_id": a, "key": "accuracy", "value": 0.5, "timestamp": 0, "step": 0})
    call("abdullah", "Abdullah sets logged_by tag", "POST", "/runs/set-tag", 200, {"run_id": a, "key": "logged_by", "value": "abdullah"})
call("abdullah", "Abdullah deletes LLM experiment", "POST", "/experiments/delete", 403, {"experiment_id": "2"})
call("grader", "Grader reads BERT experiment", "GET", "/experiments/get?experiment_id=1", 200)
call("grader", "Grader reads LLM experiment", "GET", "/experiments/get?experiment_id=2", 200)
call("grader", "Grader creates run in LLM", "POST", "/runs/create", 403, {"experiment_id": "2", "start_time": 0})
call("grader", "Grader creates run in BERT", "POST", "/runs/create", 403, {"experiment_id": "1", "start_time": 0})
call("grader", "Grader renames experiment", "POST", "/experiments/update", 403, {"experiment_id": "2", "new_name": "x"})
call("grader", "Grader deletes experiment", "POST", "/experiments/delete", 403, {"experiment_id": "1"})
call("muskan", "Muskan creates registered model", "POST", "/registered-models/create", 200, {"name": "rbac-test-model"})
call("kashish", "Kashish reads registered model", "GET", "/registered-models/get?name=rbac-test-model", 200)
call("grader", "Grader reads registered model", "GET", "/registered-models/get?name=rbac-test-model", 200)
call("kashish", "Kashish creates registered model", "POST", "/registered-models/create", 403, {"name": "kashish-model"})
call("grader", "Grader creates registered model", "POST", "/registered-models/create", 403, {"name": "grader-model"})
call("kashish", "Kashish deletes registered model", "DELETE", "/registered-models/delete", 403, {"name": "rbac-test-model"})
call("grader", "Grader deletes registered model", "DELETE", "/registered-models/delete", 403, {"name": "rbac-test-model"})

print("\n", sum(l.startswith("PASS") for l in out), "of", len(out), "passed")
with open("rbac_test_log.txt", "w") as f:
    f.write("RBAC test, " + datetime.datetime.now().isoformat(timespec="seconds") + "\n" + "\n".join(out) + "\n")
print("saved rbac_test_log.txt")
