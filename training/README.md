# Train the CNNs on the image datasets

Run all shell commands from the **repository root**. To reproduce the
[revised statistical tables](../reproduction/README.md) using the supplied
measurements, you can skip training entirely.

## Python environment and input images


Use an isolated Python environment. Install the packages listed in
`requirements.txt`, choosing TensorFlow/GPU dependencies for your platform.
These package names are unpinned. Record
`python --version` and `python -m pip freeze` for new runs. GPU retraining is
expensive and numerical results can vary with software and hardware.

Download the official **Python archives** of CIFAR-10 and CIFAR-100 from the
[CIFAR dataset page](https://www.cs.toronto.edu/~kriz/cifar.html).
Verify the archive checksums listed by the provider and extract them locally.
For SVHN, obtain the cropped-digit **Format 2** `train_32x32.mat` and
`test_32x32.mat` from the [SVHN source](http://ufldl.stanford.edu/housenumbers/).
The extra split is not used. Images are not redistributed in this package.
Only load official trusted CIFAR pickle files, never unknown pickle inputs.

The training scripts expect the following layout under `training/datasets/`.

```text
datasets/
  cifar-100-python/train
  cifar-100-python/test
  cifar-10-batches-py/data_batch_1 ... data_batch_5
  cifar-10-batches-py/test_batch
  train_32x32.mat
  test_32x32.mat
```

Use `--data-dir /absolute/path/to/datasets` to override this location. Scripts
do not download images automatically. Missing data cause explicit errors.

## Prepare assignments and train

Run the following once, from the repository root, before starting workers.

```sh
python training/train_cifar100_pilot18.py --prepare-only --pilot-size 216 --workers 10
python training/train_cifar10_full216.py --prepare-only --pilot-size 216 --workers 10
python training/train_svhn_full216.py --prepare-only --pilot-size 216 --workers 10
```

All read `training/graph_metrics_same_216.csv` by default and write assignments
to `training/runs/`. Override with `--metrics-file` and `--study-dir` if needed.
Despite its historical name, `train_cifar100_pilot18.py` handles all 216 when
`--pilot-size 216` is supplied. Keep all Python files in `training/` together.
SVHN imports the CIFAR-10 engine, and CIFAR-100 imports `dataset_io.py`.

Choose the command for the dataset you intend to train. These examples start worker 1.

```sh
python training/train_cifar100_pilot18.py --worker-id 1 --workers 10 --pilot-size 216
python training/train_cifar10_full216.py --worker-id 1 --workers 10 --pilot-size 216
python training/train_svhn_full216.py --worker-id 1 --workers 10 --pilot-size 216
```

Repeat for worker IDs 2 through 10, using identical assignments. Workers may
run on separate machines or sequentially on one machine. Never run the same
dataset/worker twice concurrently. For separate storage, copy the assignment
files to every worker's study directory, then collect its outputs into the
corresponding `training_<dataset>_full216/` directory. Avoid changing worker
counts or assignments when resuming. Start new experiments in an empty
`--study-dir`, using the same option for preparation, training and aggregation.

`--max-new-runs 1` permits a one-training smoke test. Repeating the command
without that flag resumes remaining architecture/seed pairs. The CIFAR-100
engine can reuse pilot results found in `training_cifar100_pilot18/`. Only
place matching original-protocol results there. A fresh directory avoids reuse.

Training uses seeds 11, 22, 33, 44 and 55. The validation split uses seed 123.
SVHN subset sampling uses 20260929 for the training pool and 20260930 for the
test set. The SVHN split routine differs
from CIFAR to keep exact stratified sample counts. Each dataset uses
45,000 training, 5,000 validation and 10,000 test images, normalized by 255.
The models use Adam with an initial learning rate of 0.001, a batch size of
64 and at most 100 epochs. The scripts define the early stopping and learning
rate reduction rules. `best_epoch` in logs is the absolute validation-loss
minimum, which can differ from the restored epoch under early stopping's
minimum-improvement threshold. Test accuracy uses the actual restored weights.

## Combine new training results

After all workers finish, combine the 216 × 5 = 1,080 records for each dataset.

```sh
python training/merge_runs.py --dataset cifar100 --output training/merged_cifar100
python training/merge_runs.py --dataset cifar10 --output training/merged_cifar10
python training/merge_runs.py --dataset svhn --output training/merged_svhn
```

The merge utility validates each architecture, seed and worker combination.
It aggregates the five newly measured test accuracies and reads the original
split assignments and graph predictors from the workbooks in `analysis/`.
The historical accuracies play no role in this aggregation. Each merge writes
new CSVs. Keep them separate from the recorded study inputs in `reproduction/`.
