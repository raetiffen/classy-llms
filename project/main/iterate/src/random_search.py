"""
    Iteration - random search
    Creates a user-defined number of variants on the initial policy by prompting a LLM to rephrase the policy with a randomly chosen variation in approach, format, or phrasing, while keeping the same underlying rules. Variants are generated without seeing the training data. Runs all policies (including the initial policy), and picks the one with the best F1.

    INPUT:
        - policy_init.txt, initial policy text
        - labels_train.csv, columns: "id", "content", "gold"
    OUTPUT:
        - policy_final.txt, final policy text
        - stats.csv, stats from iterations; "variation" is the variation requested for that candidate (blank for the initial policy), "accepted" marks the selected policy
"""
import sys
import random
import pandas as pd
from pathlib import Path
sys.path.append(str(Path(__file__).parents[2]))
from tasks import classify, evaluate
from dotenv import load_dotenv
load_dotenv(Path(__file__).parents[3] / ".env")
from google import genai
from google.genai import types
client = genai.Client(http_options=types.HttpOptions(timeout=300_000, retry_options=types.HttpRetryOptions(attempts=8, initial_delay=5, max_delay=120))) # retries 408/409/429/5xx + network errors for ~6-8 min; timeout in ms

CANDIDATE_COUNT = 10 # includes the initial policy
VARIATIONS = [
    "Keep the same structure, but reword every sentence.",
    "Restructure the policy as a step-by-step decision checklist.",
    "Rewrite the policy as short prose paragraphs rather than lists.",
    "Regroup and reorder the rules (e.g. by severity, or by type of behavior).",
    "Rewrite the policy in plainer, simpler language.",
    "Rewrite the policy in precise, formal language.",
    "Phrase each rule as a question the moderator should ask about the content.",
    "Add a brief definition of each key term the rules rely on.",
    "Add one short example of a violation for each rule.",
]

def rephrase(policy, variation):
    prompt = "Your job is to rephrase a LLM classifier policy prompt. \n\nA policy prompt defines the operational boundaries of a model's behavior. Similar to content or platform policies written for human reviewers, policies here should clearly specify what constitutes a violation, what is allowed, and how to communicate that difference into a decision. \n\nBelow you are provided a policy and a requested variation. Write a new version of the policy that expresses the same underlying policy with a different approach, format, or phrasing, following the requested variation. The new version must flag exactly the same content as the original: do not add, remove, broaden, or narrow any rule, and keep any context the original gives (e.g. platform, role). Any definitions or examples you add must only clarify the existing rules.\n\n"
    prompt += "--------------------------\n\nPOLICY TEXT:\n" + policy + "\n\n"
    prompt += "REQUESTED VARIATION:\n" + variation + "\n\n"
    prompt += "Return solely the rephrased policy. Bear concision in mind (limit to 750 tokens of policy text).\n\n"
    prompt += "REPHRASED POLICY:"
    interaction = client.interactions.create(
            model="gemini-3.8-flash",
            input=prompt
        )
    return interaction.output_text

# Read inputs
labels_train = pd.read_csv(Path(__file__).parents[1] / "input" / "labels_train.csv")
policy_init = (Path(__file__).parents[1] / "input" / "policy_init.txt").read_text(encoding="utf-8")

stats = pd.DataFrame(columns=["iteration", "precision", "recall", "f1", "length", "accepted", "variation", "policy"])

for i in range(CANDIDATE_COUNT):
    print(f"Candidate {i}")

    # Candidate 0 is the initial policy, the rest are independent rephrasings of it
    variation = None if i == 0 else random.choice(VARIATIONS)
    policy = policy_init if i == 0 else rephrase(policy_init, variation)

    # Classify and evaluate policy
    labeled = classify(labels_train[["id", "content"]], policy)["labeled.csv"]
    merged = labels_train.merge(labeled, on="id")
    p, r, f = map(float, evaluate(merged[["gold", "label"]])["stats.txt"].strip("[]\n").split(","))
    stats.loc[len(stats)] = [i, p, r, f, len(policy.split()), False, variation, policy]
    print(f"precision: {p:.3f}  recall: {r:.3f}  f1: {f:.3f}")

# Select best policy (ties go to the earliest candidate, so the initial policy wins ties)
best = stats["f1"].idxmax()
stats.loc[best, "accepted"] = True
print(f"Selected candidate {best}")

# Output
(Path(__file__).parents[1] / "output" / "policy_final.txt").write_text(stats.loc[best, "policy"], encoding="utf-8")
stats.to_csv(Path(__file__).parents[1] / "output" / "stats.csv", index=False)
