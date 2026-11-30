# dowser task package

One-shot binary water-seepage segmentation of shield-tunnel lining photographs (the DOWSER benchmark). The task
(`task.yaml`) gives the brief, the metric (mIoU on 194 val images), the one-shot data rules and the inference-cost
caps. Everything in this package except `data_view/` and the seed program is hidden from the agents.

| path | role |
|---|---|
| `task.yaml` | task spec read by `rsi.config.load_task` and the driver |
| `make_splits.py` | regenerates `data_view/splits/*.txt` and the `support/`, `unlabelled/` link directories (`--check` verifies them) |
| `eval/evaluate.py` | trusted evaluator (phase 2 of each job), writes `trusted_result.json` |
| `eval/cost_meter.py` | trusted cost meter for `commands.predict` |
| `seed_noprior/` | optional first program: a minimal DINOv3 foreground/background prototype baseline |
| `seed_prior/` | the DOWSER method as a first program (`with_prior: true` in the run config) |

## Data

The dataset is not distributed here. Place it in the version folder (V1/):

```
dataset/seepage/train/          571 training images (H4_38.jpg is the support image)
dataset/seepage/val/            194 validation images
dataset/seepage/annotations/    train.json, train1.json (the support image), train10.json, val.json (COCO polygons)
weights/dinov3-official/        DINOv3 code (torch.hub local repository)
weights/dinov3_vitl16_pretrain.pth
```

Then run `python make_splits.py` once to create the split files and the link directories of the data view.

## Data view (`$RSI_DATA_VIEW`, built by the driver in `runs/<id>/data_view`)

```
splits/      support.txt unlabelled.txt val.txt
support/     H4_38.jpg train1.json
unlabelled/  570 images        val/  194 images (prediction only)
weights/     dinov3-official   dinov3_vitl16_pretrain.pth   (read-only)
```
