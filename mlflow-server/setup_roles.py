import os, getpass
from mlflow.server.auth.client import AuthServiceClient

os.environ["MLFLOW_TRACKING_USERNAME"] = "admin"
os.environ["MLFLOW_TRACKING_PASSWORD"] = os.environ.get("MLFLOW_AUTH_ADMIN_PASSWORD") or getpass.getpass("admin password: ")
c = AuthServiceClient("http://localhost:5000")
W = "default"

def make(name, desc, perms, users):
    try:
        r = c.create_role(W, name, desc)
    except Exception as e:
        print("create failed", name, type(e).__name__, str(e)[:150])
        return
    for rt, pat, perm in perms:
        c.add_role_permission(r.id, rt, pat, perm)
    for u in users:
        c.assign_role(u, r.id)
    print("ok", name, "id", r.id, "users", users)

ALL = ["muskan", "kashish", "abdullah", "grader"]
make("team-reader", "READ on all experiments and registered models",
     [("experiment", "*", "READ"), ("registered_model", "*", "READ")], ALL)
make("muskan-registry", "MANAGE on registered models",
     [("registered_model", "*", "MANAGE")], ["muskan"])
make("llm-contributor", "EDIT on the shared LLM experiment only",
     [("experiment", "2", "EDIT")], ["kashish", "abdullah"])

for r in c.list_all_roles():
    print("role", r.id, r.name)
    for p in c.list_role_permissions(r.id):
        print("   ", p.resource_type, p.resource_pattern, p.permission)
    print("    users:", [u.user_id for u in c.list_role_users(r.id)])
