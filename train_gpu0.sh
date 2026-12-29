#!/usr/bin/env bash
export HF_ENDPOINT=https://hf-mirror.com
export CUDA_VISIBLE_DEVICES=0
~/aedes-sdm/venv/bin/python ~/aedes-sdm/run_tabpfn.py albopictus
~/aedes-sdm/venv/bin/python ~/aedes-sdm/run_tabpfn.py aegypti
echo "GPU0 ALL DONE"

