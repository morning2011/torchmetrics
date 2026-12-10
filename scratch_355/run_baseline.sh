#!/bin/bash
cd /srv/fb2/morning2011/0355-torchmetrics-3-8f0ec43c
export PYTHONPATH=/srv/fb2/shared/py3.12/torch-2.12.1:src
export PYTHONWARNINGS=ignore
FILES="tests/unittests/classification/test_accuracy.py tests/unittests/classification/test_auroc.py tests/unittests/classification/test_average_precision.py tests/unittests/classification/test_precision_recall_curve.py tests/unittests/classification/test_roc.py tests/unittests/classification/test_stat_scores.py tests/unittests/classification/test_precision_fixed_recall.py tests/unittests/classification/test_recall_fixed_precision.py tests/unittests/classification/test_sensitivity_specificity.py tests/unittests/classification/test_specificity_sensitivity.py"
python3 -m pytest $FILES -q -o addopts="" -m "not DDP" -p no:cacheprovider --tb=no -rf > scratch_355/baseline_run.log 2>&1
echo "EXIT=$?" >> scratch_355/baseline_run.log
grep "^FAILED" scratch_355/baseline_run.log > scratch_355/baseline_failures.txt
tail -3 scratch_355/baseline_run.log
