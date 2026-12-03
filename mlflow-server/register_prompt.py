import os, mlflow
from mlflow.genai import register_prompt, set_prompt_alias, load_prompt

mlflow.set_tracking_uri(os.environ["MLFLOW_TRACKING_URI"])

NAME = "reviewpulse-minimal"

# Paste the exact winning prompt. MLflow variables use double braces,
# so if your code has {review}, write {{review}} here.
TEMPLATE = [
    {"role": "system", "content": "Classify the sentiment of this Amazon product review. Reply with exactly one word: negative or positive."},
    {"role": "user", "content": "{{review}}"},
]
p = register_prompt(
    name=NAME,
    template=TEMPLATE,
    commit_message="Winner: minimal. 0.9633 accuracy on 600 test reviews, 400-review validation subset",
    tags={
        "model": "openai/gpt-oss-20b",
        "provider": "groq",
        "test_accuracy": "0.9633",
        "mcnemar_p_vs_bert": "0.0021",
        "eval_script": "scripts/eval_winner_test.py",
        "git_commit": "d4f754a",
    },
)
set_prompt_alias(NAME, alias="winner", version=p.version)

check = load_prompt(f"prompts:/{NAME}@winner")
print("Registered", NAME, "version", check.version, "alias winner")