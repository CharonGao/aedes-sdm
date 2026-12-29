#!/usr/bin/env bash
export CUDA_VISIBLE_DEVICES=1
for sp in cquinque cannulata pferox cperturbans atriseriatus; do
  echo "=== $sp ==="
  ~/aedes-sdm/venv/bin/python ~/aedes-sdm/run_tabpfn3.py "$sp" || echo "FAILED $sp"
done
echo "GPU1 DEFAULT DONE"

