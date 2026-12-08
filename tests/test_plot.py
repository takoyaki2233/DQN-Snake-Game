import importlib.util
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest


@unittest.skipUnless(importlib.util.find_spec("matplotlib"), "Matplotlib not installed")
class PlotTests(unittest.TestCase):
    def test_csv_comparison_and_cli(self):
        from plot import plot_curves

        with tempfile.TemporaryDirectory() as directory:
            directory = Path(directory)
            ql = directory / "QL_episodes.csv"
            dqn = directory / "DQN_episodes.csv"
            ql.write_text("episode,training_steps,score\n1,10,2\n2,22,4\n")
            dqn.write_text("episode,training_steps,score\n1,8,1\n2,31,5\n")
            output = directory / "comparison.png"
            figure = plot_curves([ql, dqn], output)
            lines = figure.axes[0].lines
            self.assertEqual([line.get_label() for line in lines], ["QL", "DQN"])
            self.assertEqual(list(lines[0].get_xdata()), [10, 22])
            self.assertEqual(list(lines[0].get_ydata()), [2, 4])
            self.assertEqual(list(lines[1].get_xdata()), [8, 31])
            self.assertEqual(list(lines[1].get_ydata()), [1, 5])
            self.assertEqual(output.read_bytes()[:8], b"\x89PNG\r\n\x1a\n")
            plot_script = Path(__file__).resolve().parents[1] / "plot.py"
            subprocess.run([sys.executable, str(plot_script)], cwd=directory,
                           check=True, capture_output=True)
            self.assertTrue((directory / "learning_curve.png").is_file())
            ql.unlink()
            single = directory / "dqn_only.png"
            subprocess.run([sys.executable, str(plot_script), "-o", str(single)],
                           cwd=directory, check=True, capture_output=True)
            self.assertTrue(single.is_file())


if __name__ == "__main__":
    unittest.main()
