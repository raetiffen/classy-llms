"""
    Basic approach to iteration
    First, classifies with the initial policy. Then, gives a LLM the policy and list of false positives/negatives, asking it to update the policy. Runs the new policy, and keeps it if the F1 score improves. Runs for a user-set number of iterations, or until in-sample F1 == 1.

    INPUT:
        - policy_init.txt, initial policy text
        - labels_train.csv, columns: "id", "content", "gold"
    OUTPUT:
        - policy_final.txt, final policy text
        - stats.csv, stats from iterations
"""
import sys
import ollama
import pandas as pd
from pathlib import Path
sys.path.append(str(Path(__file__).parents[2]))
from tasks import classify, evaluate

ITERATION_COUNT = 10

def upd_policy(policy, merged, best_stats):
    prompt = "Your job is to refine a LLM classifier policy prompt. \n\nA policy prompt defines the operational boundaries of a model's behavior. Similar to content or platform policies written for human reviewers, policies here should clearly specify what constitutes a violation, what is allowed, and how to communicate that difference into a decision. \n\nBelow you are provided the current policy, its precision/recall/F1, a small random sample of true positives and true negatives (so you can see what the policy already handles correctly and avoid breaking it), and the full lists of false positives and false negatives. Update each section. You may also add sections, but we recommend limiting to: instructions, definitions, violates (1), safe (0), and examples.\n\nReturn solely an updated version of the policy, using the false positives/negatives to refine the policy to maximize F1. Keep concision in mind (limit to 750 tokens of policy text) and be wary of overfitting.\n"
    prompt += "CURRENT POLICY TEXT:\n" + policy + "\n\n"
    prompt += f"CURRENT POLICY STATS:\nprecision: {best_stats[0]:.3f}  recall: {best_stats[1]:.3f}  f1: {best_stats[2]:.3f}\n\n"
    tp = merged.loc[(merged["label"] == 1) & (merged["gold"] == 1), "content"]
    tn = merged.loc[(merged["label"] == 0) & (merged["gold"] == 0), "content"]
    prompt += "TRUE POSITIVES (sample, correctly marked violating):\n-----\n"
    for content in tp.sample(min(3, len(tp))):
        prompt += f"{content}\n-----\n"
    prompt += "\nTRUE NEGATIVES (sample, correctly marked safe):\n-----\n"
    for content in tn.sample(min(3, len(tn))):
        prompt += f"{content}\n-----\n"
    prompt += "\nFALSE POSITIVES:\n-----\n"
    for content in merged.loc[(merged["label"] == 1) & (merged["gold"] == 0), "content"]:
        prompt += f"{content}\n-----\n"
    prompt += "\nFALSE NEGATIVES:\n-----\n"
    for content in merged.loc[(merged["label"] == 0) & (merged["gold"] == 1), "content"]:
        prompt += f"{content}\n-----\n"
    prompt += "REFINED POLICY (IMPROVE F1):"
    response = ollama.chat(
        model="qwen3:14b",
        messages=[{"role": "user", "content": prompt}],
        think=True,
        options={"num_ctx": 32768, "temperature": 0.6, "top_p": 0.95, "top_k": 20},
        keep_alive=0,
    )
    return response.message.content.strip()

# Read inputs
labels_train = pd.read_csv(Path(__file__).parents[1] / "input" / "labels_train.csv")
policy = (Path(__file__).parents[1] / "input" / "policy_init.txt").read_text(encoding="utf-8")

stats = pd.DataFrame(columns=["iteration", "precision", "recall", "f1", "length", "accepted"])
best_policy, best_f1, best_merged = None, -1, None
best_stats = None

for i in range(ITERATION_COUNT):
    if best_f1 != 1:
        print(f"Iteration {i}")

        # Classify and evaluate policy
        labeled = classify(labels_train[["id", "content"]], policy)["labeled.csv"]
        merged = labels_train.merge(labeled, on="id")
        p, r, f = map(float, evaluate(merged[["gold", "label"]])["stats.txt"].strip("[]\n").split(","))

        # Keep policy only if F1 improves or remains stable
        accepted = f >= best_f1
        if accepted:
            best_policy, best_f1, best_merged = policy, f, merged
            best_stats = (p, r, f)
        stats.loc[len(stats)] = [i, p, r, f, len(policy.split()), accepted]
        print(f"precision: {p:.3f}  recall: {r:.3f}  f1: {f:.3f}  {'accepted' if accepted else 'rejected'}")

        # Refine from best policy (skip on last iteration)
        if i < ITERATION_COUNT - 1 and best_f1 != 1:
            policy = upd_policy(best_policy, best_merged, best_stats)

# Output
(Path(__file__).parents[1] / "output" / "policy_final.txt").write_text(best_policy, encoding="utf-8")
stats.to_csv(Path(__file__).parents[1] / "output" / "stats.csv", index=False)
