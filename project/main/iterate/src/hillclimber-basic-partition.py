"""
    Hillclimber with train data partitioning
    Splits the training data into a user-set number of non-overlapping partitions (stratified on gold), runs hillclimber-basic on each separately, then prompts a LLM to combine the resulting policies, keeping only the rules they share. Rules overfit to one partition should be dropped in the combination step. Evaluates the combined policy on the full training data.

    INPUT:
        - policy_init.txt, initial policy text
        - labels_train.csv, columns: "id", "content", "gold"
    OUTPUT:
        - policy_final.txt, final (combined) policy text
        - stats.csv, stats from iterations; "partition" is the partition number (stats in-sample on that partition), or "combined" for the combined policy (stats on the full training data)
"""
import sys
import pandas as pd
from pathlib import Path
sys.path.append(str(Path(__file__).parents[2]))
from tasks import classify, evaluate, iterate
from dotenv import load_dotenv
load_dotenv(Path(__file__).parents[3] / ".env")
from google import genai
from google.genai import types
client = genai.Client(http_options=types.HttpOptions(timeout=300_000, retry_options=types.HttpRetryOptions(attempts=8, initial_delay=5, max_delay=120))) # retries 408/409/429/5xx + network errors for ~6-8 min; timeout in ms

PARTITION_COUNT = 2
PARTITION_METHOD = "hillclimber-basic" # iteration method run on each partition

def combine(policies):
    prompt = "Your job is to combine LLM classifier policy prompts. \n\nA policy prompt defines the operational boundaries of a model's behavior. Similar to content or platform policies written for human reviewers, policies here should clearly specify what constitutes a violation, what is allowed, and how to communicate that difference into a decision. \n\n"
    prompt += f"Below you are provided {len(policies)} policies, each refined from the same initial policy on a different, non-overlapping sample of training data. Rules that appear in only some of the policies are likely overfit to those policies' samples. Write a single policy that keeps only the rules, definitions, and examples that are present in substance in every policy below, and drops anything that is not. Where the policies express the same rule differently, merge them into one statement covering only what they agree on. Do not add anything new.\n\n"
    for n, policy in enumerate(policies):
        prompt += f"--------------------------\n\nPOLICY {n + 1}:\n" + policy + "\n\n"
    prompt += "Return solely the combined policy.\n\n"
    prompt += "COMBINED POLICY:"
    interaction = client.interactions.create(
            model="gemini-3.8-flash",
            input=prompt
        )
    return interaction.output_text

# Read inputs (iterate() below clears and reuses this task's input/output folders, so read everything first and write outputs last)
labels_train = pd.read_csv(Path(__file__).parents[1] / "input" / "labels_train.csv")
policy_init = (Path(__file__).parents[1] / "input" / "policy_init.txt").read_text(encoding="utf-8")

# Split into partitions, stratified on gold
shuffled = labels_train.sample(frac=1, random_state=3247)
shuffled["partition"] = shuffled.groupby("gold").cumcount() % PARTITION_COUNT

# Run iteration method on each partition separately
policies, stats = [], []
for n in range(PARTITION_COUNT):
    print(f"Partition {n}")
    result = iterate(shuffled.loc[shuffled["partition"] == n, ["id", "content", "gold"]], policy_init, PARTITION_METHOD)
    policies.append(result["policy_final.txt"])
    stats.append(result["stats.csv"].assign(partition=n))

# Combine policies, then classify and evaluate on full training data
policy = combine(policies)
labeled = classify(labels_train[["id", "content"]], policy)["labeled.csv"]
merged = labels_train.merge(labeled, on="id")
p, r, f = map(float, evaluate(merged[["gold", "label"]])["stats.txt"].strip("[]\n").split(","))
print(f"Combined  precision: {p:.3f}  recall: {r:.3f}  f1: {f:.3f}")
stats.append(pd.DataFrame([{"partition": "combined", "precision": p, "recall": r, "f1": f, "length": len(policy.split()), "accepted": True, "policy": policy}]))
stats = pd.concat(stats, ignore_index=True)
stats = stats[["partition"] + [c for c in stats.columns if c != "partition"]]

# Output
(Path(__file__).parents[1] / "output" / "policy_final.txt").write_text(policy, encoding="utf-8")
stats.to_csv(Path(__file__).parents[1] / "output" / "stats.csv", index=False)
