import os, getpass, requests
B = "http://localhost:5000/api/2.0/mlflow"
pw = {n: os.environ.get("MLFLOW_PW_" + n.upper()) or getpass.getpass(n + " password: ") for n in ["muskan", "kashish", "abdullah", "grader"]}
def call(u, m, p, body=None):
    return requests.request(m, B + p, json=body, auth=(u, pw[u]), timeout=30)
r = call("muskan", "POST", "/runs/search", {"experiment_ids": ["9"], "max_results": 1000})
runs = r.json().get("runs", [])
print("muskan sees runs:", len(runs), "(expect 60)")
print("logged_by values:", sorted({t["value"] for x in runs for t in x["data"].get("tags", []) if t["key"] == "logged_by"}))
for u in ["kashish", "abdullah", "grader"]:
    print(u, "reads experiment 9:", call(u, "GET", "/experiments/get?experiment_id=9").status_code, "(expect 200)")
    print(u, "searches its runs:", len(call(u, "POST", "/runs/search", {"experiment_ids": ["9"], "max_results": 1000}).json().get("runs", [])), "(expect 60)")
print("kashish renames it:", call("kashish", "POST", "/experiments/update", {"experiment_id": "9", "new_name": "x"}).status_code, "(expect 403)")
print("grader creates run:", call("grader", "POST", "/runs/create", {"experiment_id": "9", "start_time": 0}).status_code, "(expect 403)")
