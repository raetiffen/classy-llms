"""
    Control script

    Available iteration methods:
        - "hillclimber-basic": In each step, gives LLM a list of false positives/negatives and asks it to improve the policy
        - "hillclimber-judge": hillclimber-basic, but when a step lowers F1, asks LLM to write notes on why it failed, which are passed into the next step
        - "hillclimber-basic-partition": Runs hillclimber-basic on separate partitions of the training data, then asks LLM to combine the resulting policies, keeping only shared rules
        - "random_search": Asks LLM for rephrasings of the initial policy, and picks the one with the best F1
        - "all": Runs each of the above in succession

    INPUT:
        "policy_init.txt", initial policy
        "labels.csv", cols: "id", "content", "gold"
    OUTPUT, in output/<method>/<timestamp>/:
        "policy_final.txt", "train_stats.csv", "test_stats.csv"
"""
import pandas as pd
import sys
import traceback
from datetime import datetime
from pathlib import Path
sys.path.append(str(Path(__file__).parents[2]))
from tasks import iterate, evaluate, classify


ITERATION_METHOD = "all"
ALL_METHODS = ["hillclimber-basic", "hillclimber-judge", "hillclimber-basic-partition", "random_search"] # or "all"
TRAINTEST_SPLIT = 0.66 # proportion of dataset to include in training

def main(method):
    # Output folder for this run (created once iteration finishes, so failed runs leave nothing behind)
    out = Path(__file__).parents[1] / "output" / method / datetime.now().strftime("%Y-%m-%d_%H-%M-%S")

    # Prepare policy and ground truth data
    labels = pd.read_csv(Path(__file__).parents[1] / "input" / "labels.csv")
    policy_init = (Path(__file__).parents[1] / "input" / "policy_init.txt").read_text(encoding="utf-8")

    # Separate train/test
    labels = labels.sample(frac=1, random_state=3247)
    num_train = int(len(labels) * TRAINTEST_SPLIT)
    labels_train, labels_test = labels.iloc[:num_train], labels.iloc[num_train:]

    # Iterate policy on training data
    result = iterate(labels_train, policy_init, method)
    policy_final, train_stats = result["policy_final.txt"], result["stats.csv"]
    out.mkdir(parents=True)
    (out / "policy_init.txt").write_text(policy_init, encoding="utf-8")
    (out / "policy_final.txt").write_text(policy_final, encoding="utf-8")
    train_stats.to_csv(out / "train_stats.csv", index=False)

    # Classify and evaluate original and final policies on test data
    initial_class = classify(labels_test[["id", "content"]], policy_init)["labeled.csv"]
    initial_stats = evaluate(labels_test[["id","gold"]].merge(initial_class, on="id"))["stats.txt"]
    final_class = classify(labels_test[["id", "content"]], policy_final)["labeled.csv"]
    final_stats = evaluate(labels_test[["id","gold"]].merge(final_class, on="id"))["stats.txt"]
    test_stats = pd.DataFrame(columns=["policy", "precision", "recall", "f1", "length"])
    for name, stats, policy in (("initial", initial_stats, policy_init), ("final", final_stats, policy_final)):
        p, r, f = map(float, stats.strip("[]\n").split(","))
        test_stats.loc[len(test_stats)] = [name, p, r, f, len(policy.split())]
        print(f"{name:<9} precision: {p:.3f}  recall: {r:.3f}  f1: {f:.3f}  length: {len(policy.split())}")
    test_stats.to_csv(out / "test_stats.csv", index=False)


if __name__ == "__main__":
    failed = []
    for method in (ALL_METHODS if ITERATION_METHOD == "all" else [ITERATION_METHOD]):
        print(f"\n===== {method} =====")
        # On failure, print the error and move on to the next method (each task clears its folders first)
        try:
            main(method)
        except Exception:
            traceback.print_exc()
            failed.append(method)
    print(f"\nFailed: {failed}" if failed else "\nAll finished")