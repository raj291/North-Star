# Colab Run: Experiment 2

Experiment 2 fine-tunes the Experiment 1 checkpoint to distinguish `hardhat` from
`unprotected_head` while retaining `safety_vest`.

## Upload to the Colab session

Upload these two files to `/content`:

- `construction_ppe_head_state_v2.zip`
- `exp001_two_class_ppe_best.pt` (the Experiment 1 `best.pt`)

The dataset ZIP SHA-256 must be:

```text
06dde6f1537cb61fc948c035be05007c1366d9601bbd9721f028d5b76610e330
```

The checkpoint SHA-256 must be:

```text
00b56f1d7d5901da1bb3ad440a7a613da4eeefb1e7f372cfd7ed5ea392ab9e00
```

## Clone and install

```python
!git clone https://github.com/raj291/North-Star.git /content/North-Star
%cd /content/North-Star
!pip install -e ".[vision]"
```

Checkout the Experiment 2 feature branch if it has not been merged into `main` yet.

## Run training and both evaluations

```python
!python /content/North-Star/scripts/run_colab_training.py \
  --repo-root /content/North-Star \
  --dataset-zip /content/construction_ppe_head_state_v2.zip \
  --config /content/North-Star/config/experiments/exp002_head_state_finetune_cuda.yaml \
  --model /content/exp001_two_class_ppe_best.pt \
  --backup-dir /content/checkpoints \
  --expected-sha256 06dde6f1537cb61fc948c035be05007c1366d9601bbd9721f028d5b76610e330
```

The runner stages the dataset on Colab local storage, verifies its checksum, trains on the
T4, evaluates the original locked test, evaluates the separate headwear challenge set, and
backs up checkpoints outside the repository directory.
