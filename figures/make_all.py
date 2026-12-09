"""Redraw the figures: python figures/make_all.py [fig1 fig2 ...] (all figures by default)."""
import glob
import os
import subprocess
import sys

here = os.path.dirname(os.path.abspath(__file__))
names = sys.argv[1:]
scripts = sorted(glob.glob(os.path.join(here, 'fig*.py')))
if names:
    scripts = [s for s in scripts if any(os.path.basename(s).startswith(n + '_') for n in names)]
failed = [s for s in scripts if subprocess.run([sys.executable, s], cwd=here).returncode]
for s in failed:
    print('FAILED', os.path.basename(s))
sys.exit(1 if failed or not scripts else 0)
