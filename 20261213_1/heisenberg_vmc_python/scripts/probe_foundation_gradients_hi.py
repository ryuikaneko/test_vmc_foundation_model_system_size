#!/usr/bin/env python3
"""Compatibility wrapper for the old square high-stat gradient probe.

New analyses should call ``probe_foundation_gradients.py`` directly with model,
sizes, bases and coefficients on the command line.
"""
from __future__ import annotations
import subprocess
import sys
from pathlib import Path

HERE=Path(__file__).resolve().parent
cmd=[
    sys.executable,str(HERE/'probe_foundation_gradients.py'),'square',
    '--sizes','6,8,10,12','--bases','1',
    '--coeff-json','[[1.03],[0.69],[-0.52]]',
    '--seeds','7777','--nsamp','600','--ntherm','700','--skip','5',
    '--out','square_srdiag_fixed_probe_hi.csv',
    '--json-out','square_srdiag_fixed_probe_hi.json',
]
raise SystemExit(subprocess.call(cmd))
