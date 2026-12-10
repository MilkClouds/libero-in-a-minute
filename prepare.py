"""Untimed preparation: download LIBERO (epishelf's `libero/epishelf`, the four suites) and decode it once.

    python prepare.py --data <download root> --out <cache dir> [--workers 32]

out/: frames.npy (frames, 2, 126, 126, 3) uint8, agentview then wrist, each area-resized from 256²; frames_s3.npy,
every 3rd frame of it (what train.py loads); state.npy (frames, 8) and action.npy (frames, 7) float32, the gripper
action mapped from 1 open / 0 closed to -1 open / +1 closed (vla-eval's convention); ends.npy (episodes,) int64, the
frame after each episode; task.npy (frames,) int16 into tasks.json, the instructions.

Episodes are the suites in order spatial, object, goal, 10 (train.py relies on it). The catalog's excluded episodes
(goal 82, whose wrist video cannot be decoded) are left out: 1,692 episodes, 273,336 frames."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from itertools import pairwise
from pathlib import Path

import cv2
import epishelf
import numpy as np

RELEASE, SUITES = "libero/epishelf", ["spatial", "object", "goal", "10"]
CAMERAS = ["observation.images.image", "observation.images.wrist_image"]  # agentview, wrist
SIZE, STRIDE = 126, 3


def dataset(root):
    suites = epishelf.release(RELEASE).select(SUITES, root=root)
    union = suites["spatial"] | suites["object"] | suites["goal"] | suites["10"]  # keeps this order
    return union.dataset()


def decode(args):
    """Decode episodes [lo, hi) into the open frames array."""
    root, out, lo, hi = args
    ds = dataset(root)
    ends = np.cumsum(ds.stream_lengths("observation.state"))
    frames = np.load(Path(out) / "frames.npy", mmap_mode="r+")
    for e in range(lo, hi):
        episode, start = ds[e], int(ends[e - 1]) if e else 0
        for c, name in enumerate(CAMERAS):
            stream = episode[name]
            for i, image in enumerate(stream.read_many(range(len(stream)))):
                frames[start + i, c] = cv2.resize(np.asarray(image), (SIZE, SIZE), interpolation=cv2.INTER_AREA)
    frames.flush()
    return hi - lo


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data", type=Path, required=True, help="epishelf download root (1.9 GB)")
    p.add_argument("--out", type=Path, required=True, help="cache directory (35 GB)")
    p.add_argument("--workers", type=int, default=32)
    args = p.parse_args()

    epishelf.release(RELEASE).download(SUITES, root=args.data, max_workers=16)
    ds = dataset(args.data)
    print("excluded:", [(x["address"], x["episode"]) for x in ds.spec.get("excluded", [])])
    ends = np.cumsum(ds.stream_lengths("observation.state"))
    starts, n = np.concatenate([[0], ends[:-1]]), int(ends[-1])
    args.out.mkdir(parents=True, exist_ok=True)

    state = np.asarray(ds.flat("observation.state")[:], np.float32)
    action = np.asarray(ds.flat("action")[:], np.float32).copy()
    action[:, 6] = 1 - 2 * action[:, 6]
    view = ds.view(
        anchor="observation.state", offsets={"observation.state": [0]}, boundary="clamp",
        records={"annotation.tasks": False},
    )  # fmt: skip
    texts, task = [], np.zeros(n, np.int16)
    for s, t in zip(starts, ends):
        (record,) = view[int(s)].records["annotation.tasks"]
        text = record.payload["tasks"][0]
        if text not in texts:
            texts.append(text)
        task[s:t] = texts.index(text)
    np.save(args.out / "state.npy", state)
    np.save(args.out / "action.npy", action)
    np.save(args.out / "ends.npy", ends.astype(np.int64))
    np.save(args.out / "task.npy", task)
    (args.out / "tasks.json").write_text(json.dumps(texts, indent=1))

    np.lib.format.open_memmap(args.out / "frames.npy", "w+", np.uint8, (n, len(CAMERAS), SIZE, SIZE, 3)).flush()
    bounds = np.linspace(0, len(ends), args.workers * 4 + 1).astype(int)
    jobs = [(args.data, args.out, int(lo), int(hi)) for lo, hi in pairwise(bounds) if hi > lo]
    with ProcessPoolExecutor(args.workers) as pool:
        done = sum(pool.map(decode, jobs))
    frames = np.load(args.out / "frames.npy", mmap_mode="r")
    np.save(args.out / f"frames_s{STRIDE}.npy", np.ascontiguousarray(frames[::STRIDE]))
    print(f"{done} episodes, {n} frames, {len(texts)} tasks -> {args.out}")


if __name__ == "__main__":
    main()
