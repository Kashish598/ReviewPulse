import os, getpass, requests
from mlflow.server.auth.client import AuthServiceClient

B = "http://localhost:5000/api/2.0/mlflow"
print("no login:", requests.get(B + "/experiments/search?max_results=5", timeout=20).status_code)

pw = os.environ.get("MLFLOW_PW_MUSKAN") or getpass.getpass("muskan password: ")
r = requests.get(B + "/experiments/search?max_results=20", auth=("muskan", pw), timeout=20)
print("muskan search:", r.status_code)
if r.status_code == 200:
    print("experiments:", [(e["experiment_id"], e["name"]) for e in r.json().get("experiments", [])])
else:
    print(r.text[:300])

os.environ["MLFLOW_TRACKING_USERNAME"] = "admin"
os.environ["MLFLOW_TRACKING_PASSWORD"] = os.environ.get("MLFLOW_AUTH_ADMIN_PASSWORD") or getpass.getpass("admin password: ")
c = AuthServiceClient("http://localhost:5000")
for role in c.list_all_roles():
    print("role", role.id, role.name, role.workspace,
          [(p.resource_type, p.resource_pattern, p.permission) for p in c.list_role_permissions(role.id)])
