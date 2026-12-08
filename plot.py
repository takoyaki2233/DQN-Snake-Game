"""Plot completed episode scores from training CSV files."""

import argparse
import csv
from pathlib import Path

from matplotlib.figure import Figure


DEFAULT_CSV_FILES = (Path("DQN_episodes.csv"), Path("QL_episodes.csv"))


def plot_curves(csv_paths, output="learning_curve.png"):
    figure = Figure(figsize=(8, 5), layout="constrained")
    axes = figure.subplots()
    for csv_path in csv_paths:
        csv_path = Path(csv_path)
        with csv_path.open(newline="", encoding="utf-8-sig") as file:
            rows = list(csv.DictReader(file))
        steps = [int(row["training_steps"]) for row in rows]
        scores = [int(row["score"]) for row in rows]
        axes.plot(steps, scores, marker="o", label=csv_path.stem.removesuffix("_episodes"))

    axes.set_title("Training Episode Scores")
    axes.set_xlabel("Training Steps")
    axes.set_ylabel("Food Eaten per Episode")
    axes.set_ylim(bottom=0)
    axes.grid(True, alpha=0.3)
    axes.legend()
    figure.savefig(output, dpi=180)
    return figure


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv_files", nargs="*", type=Path,
                        help="defaults to available DQN_episodes.csv and QL_episodes.csv")
    parser.add_argument("-o", "--output", type=Path, default=Path("learning_curve.png"))
    args = parser.parse_args()
    csv_files = args.csv_files or [path for path in DEFAULT_CSV_FILES if path.is_file()]
    if not csv_files:
        parser.error("no episode CSVs found; train a model first or specify a CSV path")
    plot_curves(csv_files, args.output)
    print(f"Saved: {args.output}")


if __name__ == "__main__":
    main()
