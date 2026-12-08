"""
    Basic approach to iteration
    First, classifies with the initial policy. Then, gives a LLM the policy and list of true/false positives/negatives, asking it to update the policy. Runs the new policy, and keeps it if the F1 score improves. Runs for a user-set number of iterations, or until in-sample F1 == 1.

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
from dotenv import load_dotenv
load_dotenv(Path(__file__).parents[3] / ".env")
from google import genai
from google.genai import types
client = genai.Client(http_options=types.HttpOptions(timeout=300_000, retry_options=types.HttpRetryOptions(attempts=8, initial_delay=5, max_delay=120))) # retries 408/409/429/5xx + network errors for ~6-8 min; timeout in ms

ITERATION_COUNT = 10

def upd_policy(policy, merged, best_stats):
    prompt = "Your job is to refine a LLM classifier policy prompt. \n\nA policy prompt defines the operational boundaries of a model's behavior. Similar to content or platform policies written for human reviewers, policies here should clearly specify what constitutes a violation, what is allowed, and how to communicate that difference into a decision. \n\nBelow you are provided the current policy, its precision/recall/F1, a small random sample of true positives and true negatives (so you can see what the policy already handles correctly and avoid breaking it), and a random sample of false positives and false negatives (with a count of how many more were not shown). Learn from these, and update each section as needed to try and catch false negatives and not miss false positives (optimizing F1). You may also add sections, but we recommend limiting to: instructions, definitions, violates (1), safe (0), and examples.\n\n"
    prompt += "--------------------------\n\nCURRENT POLICY TEXT:\n" + policy + "\n"
    prompt += f"CURRENT POLICY STATS:\nprecision: {best_stats[0]:.3f}  recall: {best_stats[1]:.3f}  f1: {best_stats[2]:.3f}\n\n"
    tp = merged.loc[(merged["label"] == 1) & (merged["gold"] == 1), "content"]
    tn = merged.loc[(merged["label"] == 0) & (merged["gold"] == 0), "content"]
    prompt += "TRUE POSITIVES (sample, correctly marked violating):\n-----\n"
    for content in tp.sample(min(5, len(tp))):
        prompt += f"{content}\n-----\n"
    prompt += "\nTRUE NEGATIVES (sample, correctly marked safe):\n-----\n"
    for content in tn.sample(min(5, len(tn))):
        prompt += f"{content}\n-----\n"
    fp = merged.loc[(merged["label"] == 1) & (merged["gold"] == 0)]
    fn = merged.loc[(merged["label"] == 0) & (merged["gold"] == 1)]
    prompt += f"\nFALSE POSITIVES (random sample of {min(20, len(fp))}; {max(0, len(fp) - 20)} more not shown):\n-----\n"
    for content in fp["content"].sample(min(20, len(fp))):
        prompt += f"{content}\n-----\n"
    prompt += f"\nFALSE NEGATIVES (random sample of {min(20, len(fn))}; {max(0, len(fn) - 20)} more not shown):\n-----\n"
    for content in fn["content"].sample(min(20, len(fn))):
        prompt += f"{content}\n-----\n"
    prompt +="Return solely an updated version of the policy, using the false positives/negatives to refine the policy to improve precision without losing recall, keeping your changes as minimal as possible. Bear concision in mind (limit to 750 tokens of policy text) and be wary of overfitting.\n\n"
    prompt += "REFINED POLICY:"
    interaction = client.interactions.create(
            model="gemini-3.8-flash",
            input=prompt
        )
    """response = ollama.chat(
        model="qwen3:14b",
        messages=[{"role": "user", "content": prompt}],
        think=True,
        options={"num_ctx": 32768, "temperature": 0.6, "top_p": 0.95, "top_k": 20},
        keep_alive=0,
    )"""
    return interaction.output_text #response.message.content.strip()

# Read inputs
labels_train = pd.read_csv(Path(__file__).parents[1] / "input" / "labels_train.csv")
policy = (Path(__file__).parents[1] / "input" / "policy_init.txt").read_text(encoding="utf-8")

stats = pd.DataFrame(columns=["iteration", "precision", "recall", "f1", "length", "accepted", "policy"])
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
        stats.loc[len(stats)] = [i, p, r, f, len(policy.split()), accepted, policy]
        print(f"precision: {p:.3f}  recall: {r:.3f}  f1: {f:.3f}  {'accepted' if accepted else 'rejected'}")

        # Refine from best policy (skip on last iteration)
        if i < ITERATION_COUNT - 1 and best_f1 != 1:
            policy = upd_policy(best_policy, best_merged, best_stats)

# Output
(Path(__file__).parents[1] / "output" / "policy_final.txt").write_text(best_policy, encoding="utf-8")
stats.to_csv(Path(__file__).parents[1] / "output" / "stats.csv", index=False)
