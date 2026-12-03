import os, getpass, datetime, requests

B = "http://localhost:5000/api/2.0/mlflow"
pw = {}
for n in ["muskan", "kashish", "abdullah", "grader"]:
    pw[n] = os.environ.get("MLFLOW_PW_" + n.upper()) or getpass.getpass(n + " password: ")

out = []
def call(user, label, path, expect, body):
    r = requests.post(B + path, json=body, auth=(user, pw[user]), timeout=20)
    ok = "PASS" if r.status_code == expect else "FAIL"
    line = f"{ok} | {label} | got {r.status_code}, expected {expect}"
    print(line); out.append(line)

call("muskan", "Muskan creates experiment", "/experiments/create", 200, {"name": "ws-test-muskan"})
call("muskan", "Muskan creates registered model", "/registered-models/create", 200, {"name": "ws-test-model-muskan"})
for u in ["kashish", "abdullah", "grader"]:
    call(u, u + " creates experiment", "/experiments/create", 403, {"name": "ws-test-" + u})
    call(u, u + " creates registered model", "/registered-models/create", 403, {"name": "ws-test-model-" + u})

print("\n", sum(l.startswith("PASS") for l in out), "of", len(out), "passed")
with open("create_test_log.txt", "w") as f:
    f.write("Create test, " + datetime.datetime.now().isoformat(timespec="seconds") + "\n" + "\n".join(out) + "\n")
