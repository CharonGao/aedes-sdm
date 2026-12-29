# The unseen must be mapped: Predicting habitat suitability for 10 mosquito species with fine-tuned TabPFN

This repository contains the code behind habitat suitability predictions for 10 mosquito species, including *Aedes albopictus* and *Aedes aegypti*. The experiments pair mosquito occurrence records and sampled background locations with 19 WorldClim bioclimatic variables and elevation. A fine-tuned TabPFN-3 classifier estimates relative habitat suitability for each species.

The repository contains source code and documentation only. Occurrence records, environmental rasters, model weights, prediction arrays, maps, and generated reports are excluded.

## Species

| Script ID | Scientific name | Script ID | Scientific name |
| --- | --- | --- | --- |
| `albopictus` | *Aedes albopictus* | `aegypti` | *Aedes aegypti* |
| `cpipiens` | *Culex pipiens* | `avexans` | *Aedes vexans* |
| `ajaponicus` | *Aedes japonicus* | `cquinque` | *Culex quinquefasciatus* |
| `cannulata` | *Culiseta annulata* | `pferox` | *Psorophora ferox* |
| `cperturbans` | *Coquillettidia perturbans* | `atriseriatus` | *Aedes triseriatus* |

## Experimental design

- **All species (`all`).** One model is fine-tuned on records from all 10 species and evaluated separately for each species. Fine-tuning includes samples from the subsequent evaluation folds, so these scores cannot establish independent test performance.
- **Two species held out (`loo`).** Fine-tuning uses eight species and excludes both *A. albopictus* and *A. aegypti*. At inference time, the classifier uses labeled examples from the target species’ training fold. This measures transfer with labeled context.

[evaluate_ft.py](evaluate_ft.py) reports ROC-AUC and maximum true skill statistic (maxTSS) for five-fold spatial cross-validation with 5° × 5° blocks and a stratified 20% random holdout. Background locations lack confirmed absence records. Interpret the scores as relative suitability only. Estimating occurrence probabilities would require additional calibration.

## Running the TabPFN-3 experiments

The scripts expect the project at `~/aedes-sdm`. The original environment used Python 3.11.13, PyTorch 2.5.1, TabPFN 10.5.0, and a CUDA-capable GPU. The main workflow also uses NumPy, pandas, rasterio, scikit-learn, requests, and Matplotlib. Use the original TabPFN version when possible because the fine-tuning script calls internal APIs.

1. Place GBIF and iNaturalist records in `data/gbif/`. The `SPECIES` list in [prepare_multi.py](prepare_multi.py) defines the expected filenames. The iNaturalist download scripts are [inat_download.py](inat_download.py) and [inat_multi.py](inat_multi.py).
2. Place the WorldClim 2.1 bioclimatic and elevation GeoTIFFs in `data/env/`. Use a common resolution of 2.5, 5, or 10 arc-minutes.
3. Obtain the TabPFN-3 classifier weights under the provider’s license and save them as `weights/v3/tabpfn-v3-classifier-v3_default.ckpt`.

With the Python environment active, run the following commands to fine-tune on all species, evaluate *A. albopictus*, and generate a report.

```bash
cd ~/aedes-sdm
python prepare_multi.py
python finetune_tabpfn3.py all 40
python evaluate_ft.py albopictus finetunes/ft_all.ckpt tabpfn3ft_all
python make_report3.py
```

To evaluate another species, replace `albopictus` with its script ID from the table. To run the two-species holdout experiment, use the following commands after preparing the data.

```bash
python finetune_tabpfn3.py loo 40
for species in albopictus aegypti; do
    python evaluate_ft.py "$species" finetunes/ft_loo.ckpt tabpfn3ft_loo
done
python make_report3.py
```

The batch scripts assume the interpreter is at `~/aedes-sdm/venv/bin/python`. Check the GPU indices before running them.

## Scripts and outputs

| Script | Purpose and output |
| --- | --- |
| [prepare_multi.py](prepare_multi.py) | Cleans and spatially thins records, samples background locations, and writes evaluation folds to `prepared2/`. |
| [finetune_tabpfn3.py](finetune_tabpfn3.py) | Builds species-specific tasks and saves model checkpoints to `finetunes/`. |
| [run_tabpfn3.py](run_tabpfn3.py) and [evaluate_ft.py](evaluate_ft.py) | Evaluate the original and fine-tuned models, respectively. Both save metrics and sample-level predictions to `results3/`. |
| [make_report3.py](make_report3.py) | Summarizes available metrics in `results3/report/summary3.md` and plots a comparison for the two focal *Aedes* species. |
| [predict_maps.py](predict_maps.py) and [map_finish.py](map_finish.py) | Generate GeoTIFF and PNG maps for the earlier two-species experiments with TabPFN v2 and other models. |

The mapping scripts do not automatically load TabPFN-3 checkpoints or sample-level predictions. The repository also includes baseline models, TabICL, DeepSDM, MaskSDM, and diagnostic scripts.
