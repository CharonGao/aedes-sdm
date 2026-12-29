#!/usr/bin/env bash
export CUDA_VISIBLE_DEVICES=1
CK="$HOME/aedes-sdm/finetunes/ft_all.ckpt"
for sp in cquinque cannulata pferox cperturbans atriseriatus; do
  echo "=== ft_all $sp ==="
  ~/aedes-sdm/venv/bin/python ~/aedes-sdm/evaluate_ft.py "$sp" "$CK" tabpfn3ft_all || echo "FAILED $sp"
done
CK2="$HOME/aedes-sdm/finetunes/ft_loo.ckpt"
for sp in albopictus aegypti; do
  echo "=== ft_loo $sp ==="
  ~/aedes-sdm/venv/bin/python ~/aedes-sdm/evaluate_ft.py "$sp" "$CK2" tabpfn3ft_loo || echo "FAILED $sp"
done
echo "EVAL FT GPU1 DONE"

