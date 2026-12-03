import os, getpass
from mlflow.server.auth.client import AuthServiceClient

os.environ["MLFLOW_TRACKING_USERNAME"] = "admin"
os.environ["MLFLOW_TRACKING_PASSWORD"] = os.environ.get("MLFLOW_AUTH_ADMIN_PASSWORD") or getpass.getpass("admin password: ")

client = AuthServiceClient("http://localhost:5000")
for name in ["muskan", "kashish", "abdullah", "grader"]:
    pw = os.environ.get("MLFLOW_PW_" + name.upper()) or getpass.getpass("password for " + name + " (12+ chars): ")
    try:
        client.create_user(name, pw)
        print("created", name)
    except Exception as e:
        print("failed", name, type(e).__name__, str(e)[:200])

for name in ["muskan", "kashish", "abdullah", "grader"]:
    try:
        u = client.get_user(name)
        print("check", u.username, "is_admin =", u.is_admin)
    except Exception as e:
        print("check failed", name, type(e).__name__)
