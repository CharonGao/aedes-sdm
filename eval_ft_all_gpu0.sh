#!/usr/bin/env bash
export CUDA_VISIBLE_DEVICES=0
CK="$HOME/aedes-sdm/finetunes/ft_all.ckpt"
for sp in albopictus aegypti cpipiens avexans ajaponicus; do
  echo "=== ft_all $sp ==="
  ~/aedes-sdm/venv/bin/python ~/aedes-sdm/evaluate_ft.py "$sp" "$CK" tabpfn3ft_all || echo "FAILED $sp"
done
echo "EVAL FT_ALL GPU0 DONE"

