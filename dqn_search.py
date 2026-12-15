"""Run and resume the local headless DQN search with the project virtualenv."""

import argparse
from collections import defaultdict
from contextlib import contextmanager
import csv
from datetime import datetime, timezone
import hashlib
import inspect
from itertools import product
import json
import msvcrt
import os
from pathlib import Path
import shutil
from statistics import mean, median
import subprocess
import sys
import time
import traceback


PROJECT = Path(__file__).resolve().parent
HOUR = 3600
HOLDOUT_TRAIN = (307, 401, 503, 601, 701)
DEV_EVAL = tuple(range(20_000, 20_096))
HOLDOUT_EVAL = tuple(range(30_000, 30_160))


def utc(timestamp=None):
    return datetime.fromtimestamp(time.time() if timestamp is None else timestamp,
                                  timezone.utc).isoformat(timespec="seconds")


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path, data):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    # Windows can briefly deny replacement while a status reader has the file open.
    for attempt in range(5):
        try:
            temporary.replace(path)
            return
        except PermissionError:
            if attempt == 4:
                raise
            time.sleep(0.1)


@contextmanager
def file_lock(path):
    with path.open("a+b") as file:
        file.seek(0)
        try:
            msvcrt.locking(file.fileno(), msvcrt.LK_NBLCK, 1)
        except OSError:
            yield False
            return
        try:
            yield True
        finally:
            file.seek(0)
            msvcrt.locking(file.fileno(), msvcrt.LK_UNLCK, 1)


def config(rewards, params):
    return {"rewards": rewards, "dqn_params": params}


def variant(base, *, move=None, death=None, **params):
    rewards = base["rewards"].copy()
    if move is not None:
        rewards["move"] = move
    if death is not None:
        rewards["death"] = death
    return config(rewards, base["dqn_params"] | params)


def config_id(setting):
    digest = hashlib.sha256(json.dumps(setting, sort_keys=True).encode()).hexdigest()
    return digest[:12]


def label(setting):
    rewards = setting["rewards"]
    params = setting["dqn_params"]
    return (f'move={rewards["move"]:g} death={rewards["death"]:g} '
            f'freq={params["train_freq"]} grad={params["gradient_steps"]} '
            f'lr={params["learning_rate"]:g}')


def unique(settings):
    return list({config_id(setting): setting for setting in settings}.values())


def initialize(root, smoke, workers):
    import gymnasium
    import numpy
    import stable_baselines3
    import torch

    source = root / "source"
    source.mkdir(exist_ok=True)
    for name in ("dqn.py", "game.py", "AGENTS.md"):
        shutil.copyfile(PROJECT / name, source / name)
    sys.path.insert(0, str(source))
    import dqn

    started = time.time()
    deadline = started + (600 if smoke else 10 * HOUR)
    defaults = {name: p.default for name, p in inspect.signature(dqn.DQN).parameters.items()
                if p.default is not inspect.Parameter.empty}
    baseline = config(dqn.REWARDS, dqn.DQN_PARAMS)
    manifest = {
        "mode": "smoke" if smoke else "search",
        "started_utc": utc(started), "deadline_utc": utc(deadline), "deadline": deadline,
        "executable": sys.executable, "python": sys.version,
        "versions": {"torch": torch.__version__, "stable_baselines3": stable_baselines3.__version__,
                     "gymnasium": gymnasium.__version__, "numpy": numpy.__version__},
        "source_sha256": {p.name: hashlib.sha256(p.read_bytes()).hexdigest()
                          for p in source.iterdir() if p.is_file()},
        "driver_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "environment": {"width": dqn.WIDTH, "height": dqn.HEIGHT, "time_out": dqn.TIME_OUT,
                        "render_mode": None},
        "policy": "MlpPolicy", "torch_num_threads": 1, "workers": workers,
        "dqn_constructor_defaults": defaults, "baseline": baseline,
        "baseline_seed": dqn.SEED, "baseline_steps": dqn.TRAIN_STEPS,
        "dev_train_seeds": [dqn.SEED, 101, 211], "dev_eval_seeds": DEV_EVAL,
        "holdout_train_seeds": HOLDOUT_TRAIN, "holdout_eval_seeds": HOLDOUT_EVAL,
        "tuning_cutoff_utc": utc(deadline - 45 * 60),
    }
    write_json(root / "manifest.json", manifest)
    return manifest


def trial_specs(settings, seeds, eval_seeds, steps, seconds=None):
    # Interleave settings by seed and rotate the order to distribute timing drift.
    return [{"id": f"{config_id(setting)}-s{seed}", "setting": setting,
             "train_seed": seed, "eval_seeds": list(eval_seeds), "schedule_steps": steps,
             "budget_seconds": seconds}
            for i, seed in enumerate(seeds)
            for setting in settings[i % len(settings):] + settings[:i % len(settings)]]


def trial_worker(root, stage, trial_id, stop_by):
    stage_dir = root / stage
    trial = next(t for t in read_json(stage_dir / "plan.json")["trials"] if t["id"] == trial_id)
    directory = stage_dir / trial_id
    directory.mkdir(exist_ok=True)
    with file_lock(directory / "worker.lock") as have_lock:
        if not have_lock:
            return 75
        if (directory / "result.json").exists():
            return 0
        attempts = sorted(directory.glob("attempt-*"))
        if attempts and not (attempts[-1] / "outcome.json").exists():
            write_json(attempts[-1] / "outcome.json", {"status": "interrupted", "utc": utc()})
        attempt = directory / f"attempt-{len(attempts) + 1:03d}"
        attempt.mkdir()
        write_json(attempt / "started.json", {"pid": os.getpid(), "utc": utc()})
        try:
            result = train_and_evaluate(root, trial, attempt, stop_by)
            write_json(directory / "result.json", result)
        except DeadlineReached as error:
            write_json(attempt / "outcome.json", {"status": "deadline", "error": str(error), "utc": utc()})
            return 76
        except Exception as error:
            write_json(attempt / "outcome.json", {"status": "failed", "error": repr(error),
                                                   "traceback": traceback.format_exc(), "utc": utc()})
            return 1
        write_json(attempt / "outcome.json", {"status": "completed", "utc": utc()})
        return 0


class DeadlineReached(Exception):
    pass


def train_and_evaluate(root, trial, attempt, stop_by):
    sys.path.insert(0, str(root / "source"))
    import dqn

    setting = trial["setting"]
    steps = trial["schedule_steps"]
    budget = trial["budget_seconds"]
    dqn.torch.set_num_threads(1)

    def make_env():
        return dqn.SnakeObservation(dqn.SnakeGame(dqn.WIDTH, dqn.HEIGHT, render_mode=None,
                                                 time_out=dqn.TIME_OUT, rewards=setting["rewards"]))

    class LogEpisodes(dqn.BaseCallback):
        def __init__(self, writer, file):
            super().__init__()
            self.writer = writer
            self.file = file
            self.episodes = 0

        def _on_step(self):
            if self.locals["dones"][0]:
                self.episodes += 1
                info = self.locals["infos"][0]
                self.writer.writerow((self.episodes, self.num_timesteps, info["score"], info["reason"]))
                if self.episodes % 256 == 0:
                    self.file.flush()
            if time.time() >= stop_by:
                raise DeadlineReached(f"Training stopped at {self.num_timesteps} steps")
            return budget is None or time.perf_counter() - started < budget

    if time.time() >= stop_by:
        raise DeadlineReached("Phase cutoff reached before training")
    with make_env() as env, (attempt / "training.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(("episode", "training_steps", "score", "reason"))
        model = dqn.DQN("MlpPolicy", env, seed=trial["train_seed"], **setting["dqn_params"])
        learn_steps = steps
        if budget is not None:
            # Preserve the 100k exploration schedule even when an equal-time trial reaches farther.
            exploration = model.exploration_schedule
            model.exploration_schedule = lambda _: exploration(1 - min(model.num_timesteps / steps, 1))
            learn_steps = 1_000_000_000
        started = time.perf_counter()
        model.learn(total_timesteps=learn_steps, callback=LogEpisodes(writer, file))
        elapsed = time.perf_counter() - started

    if budget is None and model.num_timesteps != steps:
        raise RuntimeError(f"Expected {steps} steps, got {model.num_timesteps}")

    evaluation_started = time.perf_counter()
    scores, reasons = [], []
    with make_env() as env, (attempt / "evaluation.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(("eval_seed", "score", "reason", "episode_steps"))
        model.policy.set_training_mode(False)
        for seed in trial["eval_seeds"]:
            if time.time() >= stop_by:
                raise DeadlineReached(f"Evaluation stopped after {len(scores)} episodes")
            obs, _ = env.reset(seed=seed)
            while True:
                action, _ = model.predict(obs, deterministic=True)
                obs, _, terminated, truncated, info = env.step(action.item())
                if terminated or truncated:
                    break
            scores.append(info["score"])
            reasons.append(info["reason"])
            writer.writerow((seed, info["score"], info["reason"], env.unwrapped.steps))

    return trial | {"label": label(setting), "completed_utc": utc(), "attempt": attempt.name,
                    "training_steps": model.num_timesteps, "gradient_updates": model._n_updates,
                    "training_seconds": elapsed,
                    "evaluation_seconds": time.perf_counter() - evaluation_started,
                    "mean_score": mean(scores), "win_rate": reasons.count("win") / len(reasons),
                    "timeout_rate": reasons.count("time_out") / len(reasons), "episodes": len(scores)}


def results(root, stage):
    return [read_json(path) for path in sorted((root / stage).glob("*/result.json"))]


def aggregate(rows):
    groups = defaultdict(list)
    for row in rows:
        groups[config_id(row["setting"])].append(row)
    summary = []
    for key, trials in groups.items():
        summary.append({"id": key, "setting": trials[0]["setting"], "label": trials[0]["label"],
                        "seeds": len(trials), "mean_score": mean(t["mean_score"] for t in trials),
                        "win_rate": mean(t["win_rate"] for t in trials),
                        "timeout_rate": mean(t["timeout_rate"] for t in trials),
                        "median_seconds": median(t["training_seconds"] for t in trials),
                        "median_steps": median(t["training_steps"] for t in trials),
                        "by_seed": {str(t["train_seed"]): {field: t[field] for field in (
                            "mean_score", "win_rate", "timeout_rate", "training_seconds", "training_steps",
                            "gradient_updates")} for t in sorted(trials, key=lambda t: t["train_seed"])}})
    return sorted(summary, key=lambda row: (-row["seeds"], -row["mean_score"], row["median_seconds"]))


def attempt_failures(stage_dir, trial_id):
    outcomes = [read_json(path) for path in (stage_dir / trial_id).glob("attempt-*/outcome.json")]
    return [outcome for outcome in outcomes if outcome["status"] == "failed"]


def stage_summary(root, stage):
    stage_dir = root / stage
    plan = read_json(stage_dir / "plan.json")
    rows = results(root, stage)
    completed = {row["id"] for row in rows}
    failed = {}
    for trial in plan["trials"]:
        failures = attempt_failures(stage_dir, trial["id"])
        if failures:
            failed[trial["id"]] = [failure["error"] for failure in failures]
    return {"planned": len(plan["trials"]), "completed": len(completed), "failures": failed,
            "remaining": [t["id"] for t in plan["trials"] if t["id"] not in completed],
            "rankings": aggregate(rows)}


def estimate(trial, completed):
    if trial["budget_seconds"] is not None:
        return trial["budget_seconds"] * 1.1 + 25
    params = trial["setting"]["dqn_params"]
    ratio = params["gradient_steps"] / params["train_freq"]
    nearby = []
    for row in completed:
        if row["budget_seconds"] is not None:
            continue
        other = row["setting"]["dqn_params"]
        other_ratio = other["gradient_steps"] / other["train_freq"]
        if other_ratio == ratio and row["training_steps"] >= 10_000:
            nearby.append(row["training_seconds"] / row["training_steps"])
    seconds_per_step = median(nearby) if nearby else (0.0003 + 0.0018 * ratio)
    return trial["schedule_steps"] * seconds_per_step * 1.35 + 25


def run_stage(root, stage, specs, reason, stop_by, workers, smoke_interrupt=False):
    stage_dir = root / stage
    stage_dir.mkdir(exist_ok=True)
    plan_file = stage_dir / "plan.json"
    if not plan_file.exists():
        write_json(plan_file, {"reason": reason, "cutoff_utc": utc(stop_by), "trials": specs})
    plan = read_json(plan_file)
    completed = results(root, stage)
    done = {row["id"] for row in completed}
    timing_rows = [row for directory in root.iterdir() if directory.is_dir()
                   for row in results(root, directory.name)]
    queue = [t for t in plan["trials"] if t["id"] not in done
             and len(attempt_failures(stage_dir, t["id"])) < 2]
    active = {}
    process_failures = defaultdict(int)
    print(f"{utc()} {stage}: {len(done)}/{len(plan['trials'])} already complete", flush=True)
    try:
        while queue or active:
            for child, trial in list(active.items()):
                code = child.poll()
                if code is None:
                    continue
                del active[child]
                if code == 0:
                    row = read_json(stage_dir / trial["id"] / "result.json")
                    timing_rows.append(row)
                    print(f"{utc()} {stage} {trial['id']}: score {row['mean_score']:.3f}, "
                          f"{row['training_seconds']:.2f}s", flush=True)
                elif code == 75:
                    queue.append(trial)
                else:
                    process_failures[trial["id"]] += 1
                    print(f"{utc()} {stage} {trial['id']}: worker exited {code}; see trial logs", flush=True)
                    if (code != 76 and process_failures[trial["id"]] < 2
                            and len(attempt_failures(stage_dir, trial["id"])) < 2):
                        queue.append(trial)

            while queue and len(active) < workers and time.time() < stop_by:
                trial = queue.pop(0)
                if stage != "smoke" and time.time() + estimate(trial, timing_rows) > stop_by:
                    continue
                log = stage_dir / f"{trial['id']}.process.log"
                with log.open("ab") as file:
                    child = subprocess.Popen([sys.executable, "-B", str(Path(__file__).resolve()),
                                              "worker", str(root), stage, trial["id"], str(stop_by)],
                                             stdout=file, stderr=subprocess.STDOUT)
                active[child] = trial
                if smoke_interrupt and (stage_dir / plan["trials"][0]["id"] / "result.json").exists():
                    started_file = stage_dir / trial["id"] / "attempt-001" / "started.json"
                    wait_until = time.monotonic() + 20
                    while not started_file.exists() and child.poll() is None and time.monotonic() < wait_until:
                        time.sleep(0.05)
                    if not started_file.exists() or child.poll() is not None:
                        raise RuntimeError("Smoke worker did not start before simulated interruption")
                    child.terminate()
                    child.wait()
                    print(f"{utc()} terminated the second smoke worker before completion", flush=True)
                    return False

            if time.time() >= stop_by:
                break
            if active:
                time.sleep(0.5)
    finally:
        for child in active:
            if child.poll() is None:
                child.terminate()
                child.wait()
        write_json(stage_dir / "summary.json", stage_summary(root, stage))
    return True


def complete_settings(root, stage, seed_count):
    return [setting for setting in aggregate(results(root, stage)) if setting["seeds"] == seed_count]


def practical(ranked):
    target = ranked[0]["mean_score"]
    threshold = target - min(1.0, 0.15 * target)
    return min((row for row in ranked if row["mean_score"] >= threshold),
               key=lambda row: row["median_seconds"])


def refine_settings(ranked, baseline):
    if not ranked:
        return [baseline], {"screen_leaders": [], "death_test": False}
    anchor = ranked[0]["setting"]
    leaders = ranked[:3] + [practical(ranked)]
    baseline_rows = [row for row in ranked if row["id"] == config_id(baseline)]
    if baseline_rows:
        faster = [row for row in ranked if row["median_seconds"] <= 0.75 * baseline_rows[0]["median_seconds"]]
        leaders.extend(faster[:1])
    settings = [baseline, *(row["setting"] for row in leaders)]
    pairs = ((2, 2), (4, 4), (4, 2), (8, 2))
    settings.extend(variant(anchor, train_freq=freq, gradient_steps=grad) for freq, grad in pairs)

    blocks = defaultdict(dict)
    for row in ranked:
        setting = row["setting"]
        params = setting["dqn_params"]
        blocks[(params["train_freq"], params["learning_rate"])][setting["rewards"]["move"]] = row["mean_score"]
    full_blocks = [scores for scores in blocks.values() if {-1.0, -0.4, -0.2} <= scores.keys()]
    move_scores = {str(m): mean(block[m] for block in full_blocks)
                   for m in (-1.0, -0.4, -0.2)} if full_blocks else {}
    move_gaps = []
    if move_scores:
        best = float(max(move_scores, key=move_scores.get))
        worst = float(min(move_scores, key=move_scores.get))
        move_gaps = [block[best] - block[worst] for block in full_blocks]
    test_death = sum(gap > 0.25 for gap in move_gaps) >= 4 and mean(move_gaps) >= 0.5
    if test_death:
        death = anchor["rewards"]["death"]
        settings.extend(variant(anchor, death=death * multiplier) for multiplier in (0.5, 2))
    return unique(settings), {"screen_leaders": [row["id"] for row in leaders],
                              "update_anchor": label(anchor), "tested_frequency_gradient_pairs": pairs,
                              "death_test": test_death, "move_means_at_matched_frequency_lr": move_scores,
                              "matched_move_gaps": move_gaps}


def final_report(root):
    stages = {}
    for directory in root.iterdir():
        if directory.is_dir() and (directory / "plan.json").exists():
            stages[directory.name] = stage_summary(root, directory.name)
    write_json(root / "summary.json", {"updated_utc": utc(), "stages": stages})
    output = root / "results.csv"
    with output.open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        metrics = ("train_seed", "training_steps", "training_seconds", "evaluation_seconds",
                   "gradient_updates", "mean_score", "win_rate", "timeout_rate", "episodes", "attempt")
        writer.writerow(("stage", "trial_id", "setting", *metrics))
        for stage in sorted(stages):
            for row in results(root, stage):
                writer.writerow((stage, row["id"], row["label"], *(row[field] for field in metrics)))


def smoke_run(root, manifest, interrupt):
    baseline = manifest["baseline"]
    seed = manifest["baseline_seed"]
    specs = trial_specs([baseline, variant(baseline, train_freq=4)], [seed], DEV_EVAL[:8], 2400)
    if not run_stage(root, "smoke", specs, "Headless fixed-step and interrupted-worker smoke test",
                     manifest["deadline"], 1, smoke_interrupt=interrupt):
        return 77
    baseline_row = next(row for row in results(root, "smoke") if row["setting"] == baseline)
    seconds = baseline_row["training_seconds"] / 2
    run_stage(root, "smoke-time", trial_specs([baseline], [seed], DEV_EVAL[:8], 2400, seconds),
              "Equal-time training and deterministic evaluation smoke test", manifest["deadline"], 1)
    final_report(root)
    return 0


def search(root, manifest):
    deadline = manifest["deadline"]
    workers = manifest["workers"]
    baseline = manifest["baseline"]
    seeds = manifest["dev_train_seeds"]
    dev_eval = manifest["dev_eval_seeds"]
    grid = [variant(baseline, move=move, train_freq=freq, learning_rate=rate, gradient_steps=1)
            for move, freq, rate in product((-1.0, -0.4, -0.2), (1, 2, 4), (0.0003, 0.001))]
    run_stage(root, "screen-50k", trial_specs(unique([baseline, *grid]), seeds, dev_eval, 50_000),
              "18-point grid and current baseline, matching training and evaluation seeds",
              deadline - 3 * HOUR, workers)
    final_report(root)

    refine, reason = refine_settings(complete_settings(root, "screen-50k", len(seeds)), baseline)
    run_stage(root, "refine-100k", trial_specs(refine, seeds, dev_eval, 100_000),
              reason | {"exploration": "Runs start fresh with the full 100k exploration schedule"},
              deadline - 90 * 60, workers)
    final_report(root)

    decision_file = root / "finalists.json"
    if not decision_file.exists():
        ranked = complete_settings(root, "refine-100k", len(seeds))
        contenders = [row for row in ranked if row["id"] != config_id(baseline)][:2]
        if ranked:
            contenders.append(practical(ranked))
        baseline_rows = [row for row in ranked if row["id"] == config_id(baseline)]
        if baseline_rows:
            faster = [row for row in ranked if row["median_seconds"] <= 0.75 * baseline_rows[0]["median_seconds"]]
            contenders.extend(faster[:1])
        decision = {"basis": "Complete 100k development runs only; locked before using holdout seeds",
                    "practical_score_tolerance": "Within 15% and one food of the developmental leader",
                    "settings": unique([baseline, *(row["setting"] for row in contenders)]),
                    "development_candidates": [row["id"] for row in contenders]}
        write_json(decision_file, decision)

    settings = read_json(decision_file)["settings"]
    final_seeds = manifest["holdout_train_seeds"]
    final_eval = manifest["holdout_eval_seeds"]
    last_fit = deadline - 5 * 60
    run_stage(root, "holdout-100k", trial_specs(settings, final_seeds, final_eval, 100_000),
              "Fixed-step holdout, isolated one-trial-at-a-time timing", last_fit, 1)
    final_report(root)

    fixed = results(root, "holdout-100k")
    base_rows = [row for row in fixed if row["setting"] == baseline]
    if len(base_rows) == len(final_seeds):
        seconds = median(row["training_seconds"] for row in base_rows)
        run_stage(root, "holdout-time", trial_specs(settings, final_seeds, final_eval, 100_000, seconds),
                  f"Isolated equal-time runs at the 100k baseline median of {seconds:.6f} seconds",
                  last_fit, 1)
        final_report(root)

    long_specs = trial_specs(settings, final_seeds, final_eval, 200_000)
    long_plan = root / "holdout-200k" / "plan.json"
    long_done = {row["id"] for row in results(root, "holdout-200k")}
    long_cost = sum(estimate(trial, fixed) for trial in long_specs if trial["id"] not in long_done)
    if long_plan.exists() or (len(fixed) == len(settings) * len(final_seeds)
                              and time.time() + long_cost <= last_fit):
        run_stage(root, "holdout-200k", long_specs,
                  "Preselected finalists rerun from scratch at 200k using the unchanged holdout",
                  last_fit, 1)
    final_report(root)
    write_json(root / "finished.json", {"finished_utc": utc(), "elapsed_search_seconds": (
        time.time() - (deadline - 10 * HOUR)), "deadline_utc": utc(deadline)})
    return 0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    for name in ("smoke", "search"):
        run = sub.add_parser(name)
        run.add_argument("root", type=Path)
        if name == "search":
            run.add_argument("--workers", type=int, choices=range(1, 7), default=4)
        else:
            run.add_argument("--interrupt", action="store_true")
    worker = sub.add_parser("worker")
    worker.add_argument("root", type=Path)
    worker.add_argument("stage")
    worker.add_argument("trial_id")
    worker.add_argument("cutoff", type=float)
    args = parser.parse_args()
    root = args.root.resolve()
    if args.command == "worker":
        return trial_worker(root, args.stage, args.trial_id, args.cutoff)
    root.mkdir(parents=True, exist_ok=True)
    with file_lock(root / "runner.lock") as have_lock:
        if not have_lock:
            parser.error(f"A runner already owns {root}")
        smoke = args.command == "smoke"
        manifest_path = root / "manifest.json"
        manifest = read_json(manifest_path) if manifest_path.exists() else initialize(
            root, smoke, 1 if smoke else args.workers)
        if manifest["mode"] != args.command:
            parser.error(f"{root} belongs to {manifest['mode']}")
        if smoke:
            return smoke_run(root, manifest, args.interrupt)
        return search(root, manifest)


if __name__ == "__main__":
    raise SystemExit(main())
