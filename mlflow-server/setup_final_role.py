import os, getpass, mlflow
from mlflow.server.auth.client import AuthServiceClient
admin_pw = os.environ.get("MLFLOW_AUTH_ADMIN_PASSWORD") or getpass.getpass("admin password: ")
os.environ["MLFLOW_TRACKING_USERNAME"] = "muskan"
os.environ["MLFLOW_TRACKING_PASSWORD"] = os.environ.get("MLFLOW_PW_MUSKAN") or getpass.getpass("muskan password: ")
mlflow.set_tracking_uri("http://localhost:5000")
exp = mlflow.get_experiment_by_name("reviewpulse-bert-final")
eid = exp.experiment_id if exp else mlflow.create_experiment("reviewpulse-bert-final")
print("reviewpulse-bert-final id", eid)
os.environ["MLFLOW_TRACKING_USERNAME"] = "admin"
os.environ["MLFLOW_TRACKING_PASSWORD"] = admin_pw
c = AuthServiceClient("http://localhost:5000")
r = c.create_role("default", "final-logger", "EDIT on reviewpulse-bert-final for abdullah")
c.add_role_permission(r.id, "experiment", str(eid), "EDIT")
c.assign_role("abdullah", r.id)
print("role", r.id, [(p.resource_type, p.resource_pattern, p.permission) for p in c.list_role_permissions(r.id)], [u.user_id for u in c.list_role_users(r.id)])
