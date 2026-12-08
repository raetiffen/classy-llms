This folder contains code and structure for running our four language model classifier prompt refinement algorithms, as defined in the write-up.

SETUP:
- Create input/output folders for each of classify/evaluate/iterate/run
- Add labels.csv and policy_init.txt to run/input
  - labels.csv should have columns: id, content (text to classify), and gold (ground truth label, 0 or 1)
- Select method(s) in run.py and run