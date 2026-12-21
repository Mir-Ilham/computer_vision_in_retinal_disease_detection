# Commands to run test cases

## Data module test

```
python test_data.py test

python test_data.py grid --cache_dir CACHE

python test_data.py throughput --cache_dir CACHE --folds folds.json --fold 0 --workers 0,2,4
```

## Models module test

```
python test_models.py --tiny

python test_models.py --backbone vit_l_mae_in1k

python test_models.py --backbone retfound --weights /kaggle/input/<your-weights-dataset>/RETFound_mae_natureCFP.pth
```

## Loss module test

```
python losses.py # test on synthetic label

python losses.py --labels labels.npy --folds folds.json --fold 0   # same, on a real fold

pytest losses.py
```

## Engine & Metrics module test

```
pytest -q test_engine_metrics.py
```