"""Run the checked statistical workflow from the released inputs."""
from argparse import ArgumentParser
from pathlib import Path
import shutil
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--rscript', default='Rscript')
    parser.add_argument('--node', default='node')
    args = parser.parse_args()
    missing = [exe for exe in (args.rscript, args.node) if shutil.which(exe) is None]
    if missing:
        parser.error('Executable not found: ' + ', '.join(missing))
    try:
        import numpy  # Required by the fixed-fit bootstrap in regression.
    except ImportError:
        parser.error('Install the Python dependencies from regression/requirements.txt')

    py = sys.executable
    regression = 'generated/regression'
    steps = [
        (py, 'scripts/reproduce_descriptives.py'),
        (py, 'scripts/reproduce_graf_curve.py'),
        (args.rscript, 'regression/reproduce.R', regression),
        (py, 'regression/absolute_intervals.py', regression),
        (py, 'regression/verify.py', regression),
        (args.rscript, 'group_holdout/reproduce.R', 'generated/group_holdout'),
        (args.rscript, 'ranking/fit_rankings.R'),
        (args.node, 'ranking/evaluate_rankings.cjs'),
    ]
    for command in steps:
        print(f'Running {command[1]}', flush=True)
        if command[0] == args.rscript:
            command = (args.rscript, '--vanilla', *command[1:])
        subprocess.run(command, cwd=ROOT, check=True)


if __name__ == '__main__':
    main()
