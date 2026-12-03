import os, getpass
from mlflow.utils.workspace_utils import DEFAULT_WORKSPACE_NAME
from mlflow.server.auth.client import AuthServiceClient

print("default workspace:", repr(DEFAULT_WORKSPACE_NAME))
os.environ["MLFLOW_TRACKING_USERNAME"] = "admin"
os.environ["MLFLOW_TRACKING_PASSWORD"] = os.environ.get("MLFLOW_AUTH_ADMIN_PASSWORD") or getpass.getpass("admin password: ")
client = AuthServiceClient("http://localhost:5000")
for eid in ["1", "2"]:
    r = client.get_user_permission("muskan", "experiment", eid)
    print("experiment", eid, vars(r))
print("roles:", client.list_all_roles())
