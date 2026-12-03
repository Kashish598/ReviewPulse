import os, getpass
from mlflow.utils.workspace_utils import DEFAULT_WORKSPACE_NAME
from mlflow.server.auth.client import AuthServiceClient

print("default workspace:", repr(DEFAULT_WORKSPACE_NAME))
os.environ["MLFLOW_TRACKING_USERNAME"] = "admin"
os.environ["MLFLOW_TRACKING_PASSWORD"] = os.environ.get("MLFLOW_AUTH_ADMIN_PASSWORD") or getpass.getpass("admin password: ")
client = AuthServiceClient("http://localhost:5000")
for r in client.list_all_roles():
    print("role", vars(r))
    for p in client.list_role_permissions(r.id):
        print("  perm", vars(p))
    for u in client.list_role_users(r.id):
        print("  user", vars(u))
