import json
import os
import glob
import matplotlib.pyplot as plt

# Global Plotting parameters
figsize = (8,6)
fontsize_title = 20
fontsize_axis = 16
fontsize_ticks = 14
fontsize_legend = 14
linewidth = 1
plt.rcParams["font.family"] = "Times New Roman"


Results = "../results/mistralai__Mistral-7B-Instruct-v0.3"

# Get all JSONL sample files
jsonl_files = sorted(glob.glob(os.path.join(Results, "samples_*.jsonl")))

print(f"Found {len(jsonl_files)} result files")

run_ids = []
accuracies = []

for i, file in enumerate(jsonl_files):
    correct = 0
    total = 0

    with open(file, "r") as f:
        for line in f:
            ex = json.loads(line)

            total += 1

            if ex.get("acc", 0.0) == 1.0:
                correct += 1

    acc = (correct / total) * 100 if total > 0 else 0.0

    run_ids.append(i)
    accuracies.append(acc)

    print(f"Run {i}: {os.path.basename(file)} → {acc:.2f}%")

# ---- Plot ----
plt.figure(figsize=figsize)
plt.scatter(run_ids, accuracies)

plt.title("MMLU Accuracy per Run", fontsize=fontsize_title)
plt.xlabel("Run index", fontsize=fontsize_axis)
plt.ylabel("Accuracy (%)", fontsize=fontsize_axis)

plt.xticks(run_ids, fontsize=fontsize_ticks)
plt.yticks(fontsize=fontsize_ticks)
plt.grid(True, alpha=0.3)

outpath = os.path.join("./Figures/accuracy_plot.png")
os.makedirs(os.path.dirname(outpath), exist_ok=True)
plt.savefig(outpath, dpi=300)