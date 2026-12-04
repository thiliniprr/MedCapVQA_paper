#!/usr/bin/env python3
"""
MedCapVQA, data configuration 'multiclass'.
All questions of the official VQA-Med 2019 files (modality, plane, organ, abnormality); every distinct answer is a class: 12,792 / 2,000 / 500.

Usage
  python run_multiclass.py --model B --runs 1-10                         # all data sizes, runs 1-10
  python run_multiclass.py --model G --runs 3                            # one run (all sizes)
  python run_multiclass.py --model B --runs 1 --sizes 0.1,1.0 --max-epochs 2 --patience 1 --out smoke   # quick check
  python run_multiclass.py --model G --prepare-only                      # build Model G's (frozen VLM) feature cache
"""
import runner_core

if __name__ == '__main__':
    runner_core.run_main('multiclass', __doc__ + runner_core.__doc__)
