# malimg_lab — byte-to-image malware classification testbed

Reproduces and extends Nataraj et al. (VizSec 2011): visualise binaries as grayscale images, classify with image models.

```
bytes2img.py     byte-to-image (paper Table 1 widths), `load_any()` = images OR raw binaries
acquire.py       kaggle / url download, merge pre-made splits, verify, build from binaries
splits.py        scan + dHash near-duplicate grouping + stratified GROUP split (no torch)
data.py          unified torch loader (cache, train-only normalisation, class weights, sampler)
models.py        registry: malcnn (standard backbone), resnet18 (1-ch)  -> add your own
train.py         harness: seeds, val-based model selection, test once, reports, confusion matrix
baseline_knn.py  pixel k-NN baseline on identical splits
tests/smoke_test.py   end-to-end check on synthetic data
```

## Quick start
```bash
pip install -r requirements.txt
python tests/smoke_test.py --train                     # sanity check, no real data
python acquire.py kaggle --slug afagarap/malimg-dataset --dest data/raw_download   # needs ~/.kaggle/kaggle.json
python acquire.py verify data/raw_download             # check layout; `merge` if train/val/test folders
python train.py --data data/malimg --model malcnn --img-size 64 --epochs 30 --seeds 0 1 2 --out runs/malcnn64
python baseline_knn.py --data data/malimg
```
Your own binaries: `python acquire.py build my_binaries/ data/mine` (layout `my_binaries/<family>/*`) or pass
`--raw` to `train.py` to convert on the fly.

## Experiments worth running
1. **Leakage**: `--dedup none` vs `--dedup near` (same seeds). The gap is how much a random split flatters the model.
2. **Resolution**: `--img-size 32/64/128`. 3. **Imbalance**: `--class-weights`, `--balanced-sampler`; compare macro-F1, not accuracy.
4. **Backbone**: `--model resnet18 [--pretrained]`. 5. **Robustness**: pack/encrypt/append-padding to your own binaries (paper Sec. 5.3/6).

## Caveats
- Malimg ships images only; the original binaries aren't public, so byte-to-image runs on binaries *you* collect.
  Mirrors differ in size (9,339 vs the paper's 9,458) and layout — run `verify`.
- Resizing tall images to squares distorts aspect ratio; consider crop/pad variants as an experiment.
- Splits are cached in `runs/*/seedN/splits.json`; delete to re-split. Same file = identical comparisons across models.
- Handle real malware in an isolated VM. This code reads bytes only; it never executes samples.
