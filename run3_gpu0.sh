#!/usr/bin/env bash
export CUDA_VISIBLE_DEVICES=0
for sp in albopictus aegypti cpipiens avexans ajaponicus; do
  echo "=== $sp ==="
  ~/aedes-sdm/venv/bin/python ~/aedes-sdm/run_tabpfn3.py "$sp" || echo "FAILED $sp"
done
echo "GPU0 DEFAULT DONE"

