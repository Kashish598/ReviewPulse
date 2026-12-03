import os, getpass
import mlflow
from mlflow.server.auth.client import AuthServiceClient

os.environ["MLFLOW_TRACKING_USERNAME"] = "muskan"
os.environ["MLFLOW_TRACKING_PASSWORD"] = os.environ.get("MLFLOW_PW_MUSKAN") or getpass.getpass("muskan password: ")
mlflow.set_tracking_uri("http://localhost:5000")

ids = {}
for name in ["reviewpulse-bert", "reviewpulse-llm-prompts"]:
    try:
        ids[name] = mlflow.create_experiment(name)
        print("created", name, "id", ids[name])
    except Exception as e:
        print("failed", name, type(e).__name__, str(e)[:200])

os.environ["MLFLOW_TRACKING_USERNAME"] = "admin"
os.environ["MLFLOW_TRACKING_PASSWORD"] = os.environ.get("MLFLOW_AUTH_ADMIN_PASSWORD") or getpass.getpass("admin password: ")
client = AuthServiceClient("http://localhost:5000")
for name, eid in ids.items():
    try:
        print("muskan on", name, "->", client.get_user_permission("muskan", "experiment", str(eid)))
    except Exception as e:
        print("perm check failed", name, type(e).__name__, str(e)[:200])
