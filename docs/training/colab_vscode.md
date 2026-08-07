# CUDA Training Through Colab and VS Code

## What this run changes

Experiment 1 uses `construction_ppe_two_class_full_v1`, a source-only two-class dataset:

| Split | Images |
|---|---:|
| Train | 1,554 |
| Validation | 320 |
| Test | 367 |
| **Total** | **2,241** |

It contains 3,973 hardhat boxes and 2,632 safety-vest boxes. All 328 images belonging to
the 40 rejected review groups are excluded, and group leakage is zero. The manifest SHA-256
is `813173ad16791b0506c4dae1a5adae5874baba5f233f813d9db284670fe5a6ab`.

This is a provisional source-only baseline. Only the 500-image review queue was manually
inspected; every annotation in the expanded validation and test splits has not yet been
manually approved. These metrics must not be treated as final acceptance results.

## Runtime design

- Upload the ZIP from the local computer to Colab's `/content` storage.
- Extract and train from `/content`, never from mounted Drive.
- Use CUDA AMP and TF32 where the assigned GPU supports it.
- Let Ultralytics select a batch using approximately 60% of available GPU memory.
- Cache decoded images on the runtime disk rather than in system RAM.
- Use four data-loader workers.
- Back up `last.pt`, `best.pt`, configuration, and metrics to Drive every five epochs.
- Copy the complete run directory to Drive after final evaluation.
- Use expandable CUDA allocator segments to reduce fragmentation.

## Upload the dataset from local storage

The generated local file is:

```text
outputs/colab/construction_ppe_two_class_full_v1.zip
```

After connecting VS Code to the Colab runtime, upload or drag that file into the remote
runtime at:

```text
/content/construction_ppe_two_class_full_v1.zip
```

Archive SHA-256:

```text
5b60119d45010b14fda38dd919233b778fbc1b18c18069f0aaac5e37994071c4
```

## Run through VS Code

1. Push the new code and open `notebooks/exp001_two_class_ppe_colab.ipynb` in VS Code.
2. Connect the notebook to a Google Colab GPU runtime.
3. Upload `construction_ppe_two_class_full_v1.zip` to `/content` using the remote file
   explorer.
4. Run the cells in order.
5. Confirm the hardware cell prints an NVIDIA GPU and a CUDA memory capacity.
6. Leave the final cell running until test evaluation and prediction export finish.

Periodic recovery files will appear under:

```text
My Drive/North-Star/checkpoints/exp001_two_class_ppe_cuda/
```

## Memory notes

`torch.cuda.empty_cache()` is deliberately not called every epoch. Emptying a healthy CUDA
allocator cache repeatedly creates allocation overhead and normally makes training slower.
The workflow instead uses automatic batch sizing, mixed precision, expandable allocator
segments, disk caching, and local runtime storage. Cache cleanup is performed before and
after the experiment.
