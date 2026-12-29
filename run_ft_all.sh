#!/usr/bin/env bash
export CUDA_VISIBLE_DEVICES=0
~/aedes-sdm/venv/bin/python ~/aedes-sdm/finetune_tabpfn3.py all 40
echo "FT_ALL DONE"

