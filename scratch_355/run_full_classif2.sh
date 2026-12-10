#!/bin/bash
cd /srv/fb2/morning2011/0355-torchmetrics-3-8f0ec43c
export PYTHONPATH=/srv/fb2/shared/py3.12/torch-2.12.1:src
export PYTHONWARNINGS=ignore
python3 -m pytest tests/unittests/classification -q -o addopts="" -m "not DDP" -p no:cacheprovider --tb=short -rf \
  --ignore=tests/unittests/classification/test_calibration_error.py \
  --ignore=tests/unittests/classification/test_group_fairness.py \
  > scratch_355/full_classif2.log 2>&1
echo "EXIT=$?" >> scratch_355/full_classif2.log
tail -2 scratch_355/full_classif2.log
