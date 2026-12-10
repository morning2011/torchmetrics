#!/bin/bash
cd /srv/fb2/morning2011/0355-torchmetrics-3-8f0ec43c
export PYTHONPATH=/srv/fb2/shared/py3.12/torch-2.12.1:src
export PYTHONWARNINGS=ignore
python3 -m pytest tests/unittests/classification -q -o addopts="" -m "not DDP" -p no:cacheprovider --tb=short -rf > scratch_355/full_classif.log 2>&1
echo "EXIT=$?" >> scratch_355/full_classif.log
grep -E "^FAILED|passed|failed" scratch_355/full_classif.log | tail -5
