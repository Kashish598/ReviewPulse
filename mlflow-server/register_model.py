import os, getpass, hashlib, pathlib, mlflow
from mlflow import MlflowClient

MODEL_DIR = pathlib.Path(r"C:\Users\muska\Desktop\ReviewPulse\models\nlptown_finetuned_v3")  # EDIT
NAME = "ReviewPulse-BERT"

os.environ["MLFLOW_TRACKING_URI"] = "http://localhost:5000"
os.environ["MLFLOW_TRACKING_USERNAME"] = "muskan"
os.environ["MLFLOW_TRACKING_PASSWORD"] = getpass.getpass("muskan password: ")

weights = next(p for n in ("model.safetensors", "pytorch_model.bin")
               if (p := MODEL_DIR / n).exists())
h = hashlib.sha256()
with open(weights, "rb") as f:                      # reads only, writes nothing
    for chunk in iter(lambda: f.read(1 << 20), b""):
        h.update(chunk)

card = {
    "weights_path": str(weights),
    "weights_sha256": h.hexdigest(),
    "weights_mb": round(weights.stat().st_size / 1e6),
    "recipe": "lr1e5_ep1", "seed": 44, "train_reviews": 10000,
    "selected_on": "1,000 validation reviews",
    "test_reviews": 600, "test_macro_f1": 0.9333, "test_accuracy": 0.9333,
    "note": "Weights stay on disk (C: full); only this card is stored on the server.",
}

mlflow.set_experiment("reviewpulse-bert-final")
with mlflow.start_run(run_name="register_served_model") as run:
    mlflow.set_tags({"logged_by": "muskan", "stage": "registration", "model_family": "bert"})
    mlflow.log_params({k: card[k] for k in ("recipe", "seed", "train_reviews")})
    mlflow.log_metrics({"test_macro_f1": card["test_macro_f1"], "test_accuracy": card["test_accuracy"]})
    mlflow.log_dict(card, "model_card/model_card.json")   # a few KB

c = MlflowClient()
try:
    c.create_registered_model(NAME, description="Served BERT: lr1e5_ep1, seed 44")
except Exception as e:
    print("registered model exists or:", e)
mv = c.create_model_version(NAME, source=f"runs:/{run.info.run_id}/model_card", run_id=run.info.run_id)
c.set_registered_model_alias(NAME, "served", mv.version)
print("registered", NAME, "version", mv.version, "alias served")