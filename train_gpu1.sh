#!/usr/bin/env bash
export HF_ENDPOINT=https://hf-mirror.com
export CUDA_VISIBLE_DEVICES=1
~/aedes-sdm/venv/bin/python ~/aedes-sdm/run_tabicl.py albopictus
~/aedes-sdm/venv/bin/python ~/aedes-sdm/run_tabicl.py aegypti
echo "GPU1 ALL DONE"

