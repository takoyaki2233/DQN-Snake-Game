"""Plot completed episode scores from training CSV files."""

import argparse
import csv
from pathlib import Path

from matplotlib import pyplot as plt


DEFAULT_CSV_FILES = (Path("DQN_episodes.csv"), Path("QL_episodes.csv"))
AVERAGE_WINDOW = 100


def plot_curves(csv_paths, axes):
    for csv_path in csv_paths:
        steps, scores = [], []
        with csv_path.open(newline="", encoding="utf-8-sig") as file:
            for row in csv.DictReader(file):
                steps.append(int(row["training_steps"]))
                scores.append(int(row["score"]))
        averages = [
            sum(scores[max(0, end - AVERAGE_WINDOW):end]) / min(end, AVERAGE_WINDOW)
            for end in range(1, len(scores) + 1)
        ]
        label = csv_path.stem.removesuffix("_episodes")
        axes.plot(steps, averages, linewidth=2, label=label)

    axes.set_title("Training Episode Scores")
    axes.set_xlabel("Training Steps")
    axes.set_ylabel("Food Eaten per Episode")
    axes.set_ylim(bottom=0)
    axes.grid(True, alpha=0.3)
    axes.legend(title=f"{AVERAGE_WINDOW}-episode moving average")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv_files", nargs="*", type=Path,
                        help="defaults to available DQN_episodes.csv and QL_episodes.csv")
    args = parser.parse_args()
    csv_files = args.csv_files or [path for path in DEFAULT_CSV_FILES if path.is_file()]
    if not csv_files:
        parser.error("no episode CSVs found; train a model first or specify a CSV path")
    plt.switch_backend("TkAgg")
    _, axes = plt.subplots(figsize=(8, 5), layout="constrained")
    plot_curves(csv_files, axes)
    plt.show()


if __name__ == "__main__":
    main()
