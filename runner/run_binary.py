#!/usr/bin/env python3
"""
MedCapVQA, data configuration 'binary'.
Binary (yes / no) questions of the official VQA-Med 2019 files: 1,294 / 202 / 64 train / validation / test.

Usage
  python run_binary.py --model B --runs 1-10                         # all data sizes, runs 1-10
  python run_binary.py --model G --runs 3                            # one run (all sizes)
  python run_binary.py --model B --runs 1 --sizes 0.1,1.0 --max-epochs 2 --patience 1 --out smoke   # quick check
  python run_binary.py --model G --prepare-only                      # build Model G's (frozen VLM) feature cache
"""
import runner_core

if __name__ == '__main__':
    runner_core.run_main('binary', __doc__ + runner_core.__doc__)
