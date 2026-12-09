"""A small agent: the model picks tools, Python runs them, you approve changes."""
import json
import os
import shutil
from pathlib import Path
import anthropic
import dq
import monitor
import train

MODEL = os.getenv("AGENT_MODEL", "claude-sonnet-5-5")
SYSTEM = """You run a claim-risk ML pipeline in this order: data quality, training,
model card, promotion. Stop if a quality or model gate fails. Report only
numbers returned by tools. If something is unknown, ask; never guess."""


def approve(question):
    return input(f"\nAPPROVAL NEEDED: {question} [y/N] ").strip().lower() == "y"


def write_model_card(text):
    Path("docs").mkdir(exist_ok=True)
    Path("docs/model_card.md").write_text(text)
    return {"saved": "docs/model_card.md", "status": "draft"}


def promote():
    m = json.loads(Path("reports/metrics.json").read_text())
    if not json.loads(Path("reports/dq_report.json").read_text())["passed"]:
        return {"promoted": False, "reason": "data quality gate failed"}
    v = m["validation_pr_auc"]
    if m["model"] != "logistic_baseline" and v[m["model"]] <= v["logistic_baseline"]:
        return {"promoted": False, "reason": "does not beat baseline"}
    if not approve(f"Promote {m['model']}? Test metrics: {m['test']}"):
        return {"promoted": False, "reason": "user declined"}
    shutil.copy("models/candidate.joblib", "models/production.joblib")
    return {"promoted": True}


def run_training():
    report = Path("reports/dq_report.json")
    if not report.exists() or not json.loads(report.read_text())["passed"]:
        return {"error": "run data quality first; it must pass"}
    return train.train()


TOOLS = {
    "run_data_quality": (dq.run, "Run the data quality rules", {}),
    "train_model": (run_training, "Train and evaluate a candidate model", {}),
    "write_model_card": (write_model_card, "Save a model card (use, data, metrics, limits)",
                      {"text": {"type": "string"}}),
    "promote_model": (promote, "Promote the candidate (asks the user)", {}),
    "check_drift": (monitor.check, "Compare new claims with training data", {}),
}


def main():
    client = anthropic.Anthropic()  # reads ANTHROPIC_API_KEY
    specs = [{"name": n, "description": d,
              "input_schema": {"type": "object", "properties": p, "required": list(p)}}
             for n, (_, d, p) in TOOLS.items()]
    messages = []
    while True:
        text = input("\nyou> ").strip()
        if text in {"exit", "quit"}:
            return
        messages.append({"role": "user", "content": text})
        for _ in range(10):  # step limit
            reply = client.messages.create(model=MODEL, max_tokens=4000, system=SYSTEM,
                                           tools=specs, messages=messages)
            messages.append({"role": "assistant", "content": reply.content})
            results = []
            for block in reply.content:
                if block.type == "text":
                    print(block.text)
                elif block.type == "tool_use":
                    try:
                        out, err = TOOLS[block.name][0](**block.input), False
                    except Exception as e:
                        out, err = str(e), True
                    results.append({"type": "tool_result", "tool_use_id": block.id,
                                    "content": json.dumps(out), "is_error": err})
            if not results:
                break
            messages.append({"role": "user", "content": results})


if __name__ == "__main__":
    main()
