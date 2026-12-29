#!/usr/bin/env bash
export CUDA_VISIBLE_DEVICES=1
~/aedes-sdm/venv/bin/python ~/aedes-sdm/finetune_tabpfn3.py loo 40
echo "FT_LOO DONE"

