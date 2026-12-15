"""Headless score search. Resume with .venv/Scripts/python.exe -B score_search.py."""

from concurrent.futures import ProcessPoolExecutor, as_completed
import csv
import hashlib
from pathlib import Path
import shutil
from statistics import mean
import sys
import time
import traceback

from dqn_search import config, variant, file_lock, read_json, write_json, utc


PROJECT = Path(__file__).resolve().parent
ROOT = PROJECT / "dqn_search_runs" / "score-20261213"
SOURCE = ROOT / "source"
BLOCK = 400_000


def evaluate(model, env, seeds, path):
    scores = []
    reasons = []
    with path.open("w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(("seed", "score", "reason"))
        for seed in seeds:
            obs, _ = env.reset(seed=seed)
            while True:
                action, _ = model.predict(obs, deterministic=True)
                obs, _, terminated, truncated, info = env.step(action.item())
                if terminated or truncated:
                    break
            scores.append(info["score"])
            reasons.append(info["reason"])
            writer.writerow((seed, info["score"], info["reason"]))
    return dict(score=mean(scores), win=reasons.count("win") / len(scores),
                timeout=reasons.count("time_out") / len(scores))


def train(folder, spec):
    sys.path.insert(0, str(SOURCE))
    import dqn
    from stable_baselines3.common.utils import LinearSchedule

    dqn.torch.set_num_threads(1)
    setting = spec["setting"]
    params = setting["dqn_params"]
    dqn.REWARDS = setting["rewards"]

    class Episodes(dqn.BaseCallback):
        def _on_step(self):
            if self.locals["dones"][0]:
                writer.writerow((self.model._episode_num + 1, self.num_timesteps,
                                 self.locals["infos"][0]["score"]))
            return True

    with dqn.make_env(None) as env, dqn.make_env(None) as evaluation, (
        folder / "training.csv"
    ).open("w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(("episode", "training_steps", "score"))
        model = dqn.DQN("MlpPolicy", env, seed=spec["seed"], **params)
        elapsed = 0
        history = []
        best = -1
        stale = 0
        while True:
            target = model.num_timesteps + spec["block"]
            # Keep the absolute epsilon decay length identical at every checkpoint.
            model.exploration_schedule = LinearSchedule(
                model.exploration_initial_eps, model.exploration_final_eps,
                spec["decay_steps"] / target)
            start = time.perf_counter()
            model.learn(spec["block"], callback=Episodes(), reset_num_timesteps=not history)
            elapsed += time.perf_counter() - start
            file.flush()
            metrics = evaluate(model, evaluation, spec["eval_seeds"], folder / f"{target}.csv")
            history.append(dict(steps=target, seconds=elapsed, **metrics))
            model.save(folder / f"{target}.zip")
            write_json(folder / "progress.json", history)
            if metrics["score"] >= best + 0.25:
                best = metrics["score"]
                stale = 0
            else:
                stale += 1
            if not spec["extend"] or stale == 2 or metrics["score"] == 24:
                return history


def run_trial(directory, spec):
    directory.mkdir(exist_ok=True)
    result = directory / "result.json"
    if result.exists():
        return read_json(result)
    for _ in range(2):
        folder = directory / f"attempt-{len(list(directory.glob('attempt-*'))) + 1}"
        folder.mkdir()
        write_json(folder / "spec.json", spec)
        try:
            history = train(folder, spec)
            row = dict(**spec, history=history, attempt=folder.name, finished=utc())
            write_json(result, row)
            return row
        except Exception:
            (folder / "error.txt").write_text(traceback.format_exc(), encoding="utf-8")
    raise RuntimeError(str(directory))


def stage(pool, name, settings, seeds, evaluation, *, extend=False, block=BLOCK):
    directory = ROOT / name
    directory.mkdir(exist_ok=True)
    jobs = []
    for seed in seeds:
        for key, setting in settings.items():
            spec = dict(key=key, seed=seed, setting=setting, eval_seeds=list(evaluation),
                        decay_steps=round(setting["dqn_params"]["exploration_fraction"] * BLOCK),
                        block=block, extend=extend)
            jobs.append(pool.submit(run_trial, directory / f"{key}-{seed}", spec))
    rows = []
    for job in as_completed(jobs):
        if job.exception():
            print(job.exception(), flush=True)
            continue
        row = job.result()
        rows.append(row)
        print(name, row["key"], row["seed"], [r["score"] for r in row["history"]], flush=True)
    ranking = []
    for key in settings:
        group = sorted((r for r in rows if r["key"] == key), key=lambda r: r["seed"])
        if len(group) != len(seeds):
            continue
        for checkpoint in zip(*(r["history"] for r in group)):
            ranking.append(dict(key=key, steps=checkpoint[0]["steps"], seeds=seeds,
                                scores=[r["score"] for r in checkpoint],
                                **{k: mean(r[k] for r in checkpoint)
                                   for k in ("score", "win", "timeout", "seconds")}))
    ranking.sort(key=lambda r: -r["score"])
    write_json(directory / "ranking.json", ranking)
    if len(rows) != len(jobs):
        raise RuntimeError(f"Review failed trials in {directory}")
    return ranking


def main(pool):
    if not SOURCE.exists():
        SOURCE.mkdir()
        for name in ("dqn.py", "game.py", "score_search.py", "dqn_search.py"):
            shutil.copyfile(PROJECT / name, SOURCE / name)
    sys.path.insert(0, str(SOURCE))
    import dqn
    import stable_baselines3

    base = config(dqn.REWARDS, dqn.DQN_PARAMS)
    early = variant(base, exploration_fraction=0.125)
    slow = variant(early, learning_rate=0.0003, buffer_size=100_000)
    sparse = variant(slow, train_freq=4)
    settings = dict(current=base, early=early, slow=slow, sparse=sparse,
                    frequent_food=variant(sparse, move=-1.0, death=-10.0, gamma=0.95),
                    survival=variant(sparse, death=-40.0, gamma=0.97),
                    fast=variant(early, train_freq=8, gradient_steps=2, death=-20.0),
                    discount=variant(early, gamma=0.95, train_freq=4, buffer_size=100_000))
    if not (ROOT / "manifest.json").exists():
        write_json(ROOT / "manifest.json", dict(start=utc(), settings=settings,
                   sb3=stable_baselines3.__version__, torch=dqn.torch.__version__,
                   hashes={p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in SOURCE.glob("*.py")}))
    smoke = stage(pool, "smoke", {"current": base}, [67], range(8), block=2000)
    assert smoke[0]["steps"] == 2000
    screen = stage(pool, "screen", settings, [67, 101], range(41000, 41128))
    finalists = {r["key"]: settings[r["key"]] for r in screen[:2]}
    curves = stage(pool, "curves", finalists, [211, 309, 409], range(42000, 42160), extend=True)
    winner = curves[0]
    selected = finalists[winner["key"]]
    recommendation = variant(selected, exploration_fraction=(
        selected["dqn_params"]["exploration_fraction"] * BLOCK / winner["steps"]))
    write_json(ROOT / "selection.json", dict(winner=winner, params=recommendation))
    seeds = [809, 907, 1009]
    evaluation = range(51000, 51400)
    baseline = stage(pool, "baseline", {"current": base}, seeds, evaluation)
    final = stage(pool, "final", {winner["key"]: selected}, seeds, evaluation, block=winner["steps"])
    write_json(ROOT / "summary.json", dict(baseline=baseline, final=final, finished=utc()))


if __name__ == "__main__":
    ROOT.mkdir(exist_ok=True, parents=True)
    with file_lock(ROOT / "runner.lock") as locked:
        if not locked:
            raise SystemExit("Search already running")
        with ProcessPoolExecutor(max_workers=6) as pool:
            main(pool)
