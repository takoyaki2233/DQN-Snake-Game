import importlib.util
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch


@unittest.skipUnless(importlib.util.find_spec("matplotlib"), "Matplotlib not installed")
class PlotTests(unittest.TestCase):
    def test_cli_shows_available_csvs_in_tk(self):
        from matplotlib.figure import Figure
        from plot import main

        with tempfile.TemporaryDirectory() as directory:
            directory = Path(directory)
            ql = directory / "QL_episodes.csv"
            dqn = directory / "DQN_episodes.csv"
            ql.write_text("episode,training_steps,score\n1,10,2\n2,22,4\n")
            dqn.write_text("episode,training_steps,score\n1,8,1\n2,31,5\n")
            figure = Figure()
            axes = figure.subplots()
            with (patch("sys.argv", ["plot.py"]),
                  patch("plot.DEFAULT_CSV_FILES", (ql, dqn, directory / "missing.csv")),
                  patch("plot.plt.switch_backend") as switch_backend,
                  patch("plot.plt.subplots", return_value=(figure, axes)),
                  patch("plot.plt.show") as show):
                main()

            switch_backend.assert_called_once_with("TkAgg")
            show.assert_called_once_with()
            lines = axes.lines
            self.assertEqual([line.get_label() for line in lines], ["QL", "DQN"])
            self.assertEqual(list(lines[0].get_xdata()), [10, 22])
            self.assertEqual(list(lines[0].get_ydata()), [2, 3])
            self.assertEqual(list(lines[1].get_xdata()), [8, 31])
            self.assertEqual(list(lines[1].get_ydata()), [1, 3])
            self.assertEqual(len(axes.collections), 0)

    def test_moving_average_drops_episodes_older_than_100(self):
        from matplotlib.figure import Figure
        from plot import plot_curves

        with tempfile.TemporaryDirectory() as directory:
            directory = Path(directory)
            csv_path = directory / "DQN_episodes.csv"
            csv_path.write_text("episode,training_steps,score\n1,10,20\n" + "".join(
                f"{episode},{episode * 10},0\n" for episode in range(2, 102)
            ))
            axes = Figure().subplots()
            plot_curves([csv_path], axes)
            averages = axes.lines[0].get_ydata()
            self.assertEqual(list(averages[-2:]), [0.2, 0.0])


if __name__ == "__main__":
    unittest.main()
