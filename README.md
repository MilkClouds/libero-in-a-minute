# LIBERO in a minute

A 23M-parameter policy that solves **95 %** of [LIBERO](https://libero-project.github.io)'s four suites, trained in
**50 seconds** on one H100, in **573 lines** of code.

| | Spatial | Object | Goal | Long | Mean |
|---|---:|---:|---:|---:|---:|
| Success (%), mean of 3 seeds | 95.3 | 99.5 | 95.3 | 90.5 | **95.2** |

<img src="img/hero.png" alt="(a) LIBERO success against GPU time for robotics training, circle area by parameters: ours (23M) 95.2 % in 50 H100-seconds; UniVLA (7B) 95.2 % in 40 A100-days; SpatialVLA (3.5B) 78.1 % and OpenVLA (7B) 76.5 % in about two A100-years. (b) The record run: 10.6 s of start-up, 7 s of compilation, then the training loss falls from 1.0 to 0.21 by the checkpoint at 49 s.">

Training now takes less time than evaluating the policy (about 30 minutes on 120 CPUs), which makes it a cheap
baseline for new methods.
**Faster entries are welcome** as pull requests: see [Rules](#rules).

## Quickstart

```sh
git clone https://github.com/MilkClouds/libero-in-a-minute && cd libero-in-a-minute
uv sync
uv run python prepare.py --data data/libero --out cache    # once, untimed: 1.8 GB download, 35 GB cache
mkdir -p /dev/shm/lim && cp cache/{frames_s3.npy,state.npy,action.npy,ends.npy,task.npy,tasks.json} /dev/shm/lim/
uv run python train.py --cache /dev/shm/lim --out runs/s1 --seed 1   # writes runs/s1/timing.json
./eval.sh runs/s1/ckpt eval/s1   # ~30 min on 120 CPUs; RUNTIME=charliecloud where Docker is unavailable
```

To evaluate without training, the three seeds are on [Hugging Face](https://huggingface.co/MilkClouds/libero-in-a-minute):
`hf download MilkClouds/libero-in-a-minute --local-dir ckpt`, then `./eval.sh ckpt/seed1 eval/seed1`.

## Data and evaluation

Two libraries keep the code this short.

[**epishelf**](https://github.com/epishelf/epishelf) supplies LIBERO in eight files per suite instead of about 1,300,
with every frame checked to decode. This is all the data code:

```python
release = epishelf.release("libero/epishelf")
release.download(["spatial", "object", "goal", "10"], root=root)
suites = release.select(["spatial", "object", "goal", "10"], root=root)
dataset = (suites["spatial"] | suites["object"] | suites["goal"] | suites["10"]).dataset()
```

[**vla-eval**](https://github.com/allenai/vla-evaluation-harness) scores the policy: a small model server wraps the
checkpoint, and the standard protocol runs in parallel shards, 2,000 episodes in about 30 minutes on
120 CPUs.

## How

The policy stays fixed: DINOv2-S on the agentview and wrist images at 126², a frozen embedding of the
instruction and the 8-d robot state feed an MLP that regresses the next 15 actions. Only training changed:

| Change | Mean | Time |
|---|---:|---:|
| Starting point: DataLoader decoding video, AdamW, 10,000 steps | 95.25 | 24 min 8 s |
| Decoded frames held in GPU memory, batches gathered there | 94.5 | 9 min 13 s |
| `torch.compile` | 96.0 | 5 min 41 s |
| 2,500 steps | 95.8 | 2 min 16 s |
| [Muon](https://kellerjordan.github.io/posts/muon/) on hidden matrices, 1,250 steps, warmup 50 | 95.7 | 1 min 30 s |
| Batched Newton–Schulz, momentum warmup, EMA, 50 % final decay, 1,000 steps | 96.7 | 59 s |
| Images of every 3rd frame only (actions stay at full rate) | 95.85 | 52 s |
| Long-suite samples doubled; data staged in `/dev/shm` | **95.2** | **50 s** |

Rows above the last are single seeds; one run's mean moves by about 1.5 points between seeds.

## Rules

- One H100; LIBERO's four suites as epishelf's [`libero/epishelf`](https://huggingface.co/datasets/epishelf/libero-brcd) holds them (no-op steps removed), 1,692
  demonstrations.
- Preparation (download, decode, subsample) is untimed and independent of the policy.
- Time: process start to checkpoint on disk, compilation included; median of three runs.
- Score: mean over three seeds of the protocol above, at least 95 %.

New records are welcome as pull requests with a `records/` folder like the current one.

## What did not help

| Tried | Result |
|---|---|
| 800–900 steps | 95 on some seeds, not on average; Long falls first |
| SOAP instead of Muon | twice the step time, 78–83 % |
| A small CNN from scratch instead of DINOv2 | Long 72–84 % |
| 98² images, or 98² then 126² | 7.5 points lower, or no faster after recompiling |
| CUDA graphs, `max-autotune` | no faster, 12 s or 7 min more compilation |
| 3 Newton–Schulz iterations instead of 5 | 93.1 % |

## Is a lookup table enough?

[He et al.](https://arxiv.org/abs/2505.05787) find that a lookup of training actions (ALT) matches Diffusion Policy
on one real-robot task. On LIBERO, finding the nearest training frame of the same task and replaying its recorded
actions falls far short:

| Policy | Mean | Long |
|---|---:|---:|
| ALT, as in the paper (contrastive ResNet-18 + state) | 56.5 | 22.2 |
| Frozen ResNet-18 + state, no training | 73.65 | 47.4 |
| This policy | 95.2 | 90.5 |

## Records

[`records/2026-12-10/`](records/2026-12-10) holds the record's timings, loss curves and per-task results. Measured
with torch 2.11 (CUDA 13.0) on an 80 GB H100 SXM; the first run in a fresh environment takes about 8 s longer.

## Related work

- [cifar10-airbench](https://github.com/KellerJordan/cifar10-airbench) and [modded-nanogpt](https://github.com/KellerJordan/modded-nanogpt): Muon, batched Newton–Schulz, momentum warmup and the record format.
- [What Are We Actually Benchmarking in Robot Manipulation?](https://arxiv.org/abs/2606.04233): audits what robot
  benchmarks measure; its LIBERO probe is a DINOv2 + MLP policy like this one.
- [vla0-trl](https://github.com/MilkClouds/vla0-trl): the same author's earlier LIBERO codebase, Qwen2.5-VL-3B with actions
  as text: about 1,200 lines and 92.2 % after 18 hours on eight H100s.

## Citation

```bibtex
@misc{libero-in-a-minute,
  author = {Suhwan Choi},
  title = {libero-in-a-minute: Speedrunning LIBERO},
  year = {2026},
  publisher = {GitHub},
  url = {https://github.com/MilkClouds/libero-in-a-minute}
}
```
