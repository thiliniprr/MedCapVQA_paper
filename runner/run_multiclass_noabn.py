#!/usr/bin/env python3
"""
MedCapVQA, data configuration 'multiclass_noabn'.
Multiclass without the open abnormality questions (modality, plane, organ and the yes/no abnormality questions): 9,710 / 1,523 / 386, 80 classes.

Usage
  python run_multiclass_noabn.py --model B --runs 1-10                         # all data sizes, runs 1-10
  python run_multiclass_noabn.py --model G --runs 3                            # one run (all sizes)
  python run_multiclass_noabn.py --model B --runs 1 --sizes 0.1,1.0 --max-epochs 2 --patience 1 --out smoke   # quick check
  python run_multiclass_noabn.py --model G --prepare-only                      # build Model G's (frozen VLM) feature cache
"""
import runner_core

if __name__ == '__main__':
    runner_core.run_main('multiclass_noabn', __doc__ + runner_core.__doc__)
