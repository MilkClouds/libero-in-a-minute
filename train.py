"""Train a LIBERO policy in under a minute on one H100.

    python train.py --cache <cache dir> --out <run dir> [--seed 1]

The policy: DINOv2-S's CLS token of each camera (agentview, wrist) at 126², a proprio MLP of the 8-d state and a frozen
Granite text embedding of the instruction feed an MLP head that regresses the next 15 actions (MSE on mean/std-
normalized actions). Training: batched Muon on the hidden 2D weights and AdamW on the rest, warmup then 50 % final
1-sqrt decay, Muon momentum warmup, weight EMA, every 3rd frame, Long-suite windows sampled twice as often, 1,000
steps of 256, torch.compile. The data (prepare.py's cache) lives on the GPU; windows are gathered there.

The clock runs from process start to the checkpoint on disk (timing.json): `load_s` moves the cache to the GPU,
`setup_s` builds the model, `train_s` is the steps (compilation included), `save_s` writes the checkpoint."""

import time

T0 = time.perf_counter()

import argparse
import json
import math
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn
from transformers import AutoModel, AutoTokenizer, Dinov2Model

DINO, TEXT_MODEL = "facebook/dinov2-small", "ibm-granite/granite-embedding-30m-english"
CHUNK, HIDDEN, CAMERAS, STATE_DIM, ACTION_DIM = 15, 512, 2, 8, 7
STEPS, BATCH, WARMUP, DECAY_FRAC, MIN_LR_RATIO = 1000, 256, 50, 0.5, 0.01
LR_HEAD, LR_VISION, BETAS, WEIGHT_DECAY = 1e-3, 1e-4, (0.95, 0.999), 1e-6
MUON_MOMENTUM_WARMUP, EMA, LONG_WEIGHT, FRAME_STRIDE, LONG_EPISODES = 300, 0.99, 2.0, 3, 379
IMAGENET = ((0.485, 0.456, 0.406), (0.229, 0.224, 0.225))


# ----------------------------------------------------------------------------------------------------------- policy
class MildCropErasing(nn.Module):
    """Batched: a random resized crop (area 0.85–1, aspect 3/4–4/3) back to the input size, then with p 0.25 a random
    rectangle (area 0.01–0.05, aspect 0.3–1) filled with noise; a draw per image."""

    def forward(self, x):
        from torchvision.ops import roi_align

        n, _, h, w = x.shape
        dev = x.device
        area = torch.empty(n, device=dev).uniform_(0.85, 1.0) * h * w
        aspect = torch.exp(torch.empty(n, device=dev).uniform_(np.log(3 / 4), np.log(4 / 3)))
        cw, ch = (area * aspect).sqrt().clamp(max=w), (area / aspect).sqrt().clamp(max=h)
        x0, y0 = torch.rand(n, device=dev) * (w - cw), torch.rand(n, device=dev) * (h - ch)
        boxes = torch.stack([torch.arange(n, device=dev, dtype=x.dtype), x0, y0, x0 + cw, y0 + ch], 1)
        x = roi_align(x, boxes, (h, w), aligned=True)
        area = torch.empty(n, device=dev).uniform_(0.01, 0.05) * h * w
        aspect = torch.exp(torch.empty(n, device=dev).uniform_(np.log(0.3), 0.0))
        ew, eh = (area * aspect).sqrt().clamp(max=w), (area / aspect).sqrt().clamp(max=h)
        ex, ey = torch.rand(n, device=dev) * (w - ew), torch.rand(n, device=dev) * (h - eh)
        xs, ys = torch.arange(w, device=dev)[None], torch.arange(h, device=dev)[None]
        box = ((xs >= ex[:, None]) & (xs < (ex + ew)[:, None]))[:, None, :] & (
            (ys >= ey[:, None]) & (ys < (ey + eh)[:, None])
        )[:, :, None]
        box &= (torch.rand(n, device=dev) < 0.25)[:, None, None]
        return torch.where(box[:, None], torch.rand_like(x), x)


class TextEncoder(nn.Module):
    """Frozen: tokens -> L2-normalized CLS embedding (Granite Embedding's pooling)."""

    def __init__(self, name):
        super().__init__()
        self.model = AutoModel.from_pretrained(name).eval().requires_grad_(False)

    def train(self, mode=True):
        return super().train(False)

    @torch.no_grad()
    def forward(self, tokens):
        return F.normalize(self.model(**tokens).last_hidden_state[:, 0].float(), dim=-1)


class Policy(nn.Module):
    """config: the action and state statistics ("stats") and the image size; weights under `frozen` are not saved."""

    def __init__(self, config):
        super().__init__()
        self.config = config
        self.encoder = Dinov2Model.from_pretrained(DINO, attn_implementation="sdpa")
        self.encoder.embeddings.mask_token.requires_grad_(False)  # unused by the CLS path
        self.augment = MildCropErasing()
        self.register_buffer("image_mean", torch.tensor(IMAGENET[0]).view(1, 3, 1, 1), persistent=False)
        self.register_buffer("image_std", torch.tensor(IMAGENET[1]).view(1, 3, 1, 1), persistent=False)
        self.frozen = nn.ModuleDict({"text": TextEncoder(TEXT_MODEL)})
        self.tokenizer = AutoTokenizer.from_pretrained(TEXT_MODEL)
        text_dim = self.frozen["text"].model.config.hidden_size
        self.proprio = nn.Sequential(nn.Linear(STATE_DIM, 64), nn.ReLU(), nn.Linear(64, 64))
        self.goal = nn.Sequential(nn.LayerNorm(text_dim), nn.Linear(text_dim, 32))
        width = self.encoder.config.hidden_size * CAMERAS + 64 + 32
        self.head = nn.Sequential(
            nn.Linear(width, HIDDEN), nn.ReLU(), nn.Linear(HIDDEN, HIDDEN), nn.ReLU(), nn.Linear(HIDDEN, ACTION_DIM * CHUNK)
        )  # fmt: skip

    def embed_text(self, texts):
        tokens = self.tokenizer(texts, padding=True, truncation=True, return_tensors="pt").to(self.image_mean.device)
        return self.frozen["text"](dict(tokens))

    def forward(self, views, state, text):
        """views (B, cameras, S, S, 3) uint8, normalized state (B, 8), text embeddings (B, 384) -> (B, CHUNK, 7)
        normalized actions."""
        b = views.shape[0]
        x = views.flatten(0, 1).permute(0, 3, 1, 2).float() / 255
        if self.training:
            x = self.augment(x)
        cls = self.encoder(pixel_values=(x - self.image_mean) / self.image_std).pooler_output
        parts = [F.normalize(cls, dim=-1).view(b, -1), self.proprio(state), self.goal(text)]
        return self.head(torch.cat(parts, -1).float()).view(b, CHUNK, -1)


def stats(x):
    return {"mean": x.mean(0).tolist(), "std": x.std(0).tolist()}


def save(model, path):
    """model.pt (bf16, frozen weights left out) and meta.json (the config)."""
    path.mkdir(parents=True, exist_ok=True)
    state = {k: v for k, v in model.state_dict().items() if not k.startswith("frozen.")}
    torch.save({k: v.to(torch.bfloat16) if v.is_floating_point() else v for k, v in state.items()}, path / "model.pt")
    (path / "meta.json").write_text(json.dumps(model.config, indent=1))


def load(path, device="cuda"):
    model = Policy(json.loads((path / "meta.json").read_text()))
    missing, unexpected = model.load_state_dict(torch.load(path / "model.pt", map_location="cpu"), strict=False)
    assert not unexpected and all(k.startswith("frozen.") for k in missing), (unexpected, missing)
    return model.to(device).eval()


# ------------------------------------------------------------------------------------------------------------- Muon
def newton_schulz(g, steps=5, eps=1e-7):
    """(N, R, S) -> (N, R, S): each matrix orthogonalized by torch.optim.Muon's quintic iteration, all at once."""
    a, b, c = 3.4445, -4.7750, 2.0315
    x = g.bfloat16()
    tall = x.size(1) > x.size(2)
    if tall:
        x = x.mT
    x = x / x.flatten(1).norm(dim=1).clamp(min=eps)[:, None, None]
    for _ in range(steps):
        gram = x @ x.mT
        x = a * x + (b * gram + c * gram @ gram) @ x
    return x.mT if tall else x


class BatchedMuon(torch.optim.Optimizer):
    """torch.optim.Muon's update (nesterov, "match_rms_adamw" scaling) with the matrices of one shape orthogonalized in
    one batched matmul (modded-nanogpt's batched Muon)."""

    def __init__(self, params, lr=1e-3, weight_decay=0.1, momentum=0.95, ns_steps=5):
        super().__init__(params, {"lr": lr, "weight_decay": weight_decay, "momentum": momentum, "ns_steps": ns_steps})

    @torch.no_grad()
    def step(self):
        for group in self.param_groups:
            lr, mom = group["lr"], group["momentum"]
            buckets = defaultdict(list)
            for p in group["params"]:
                if p.grad is not None:
                    buckets[p.shape].append(p)
            for shape, ps in buckets.items():
                grads = [p.grad for p in ps]
                bufs = []
                for p in ps:
                    if "momentum_buffer" not in self.state[p]:
                        self.state[p]["momentum_buffer"] = torch.zeros_like(p)
                    bufs.append(self.state[p]["momentum_buffer"])
                torch._foreach_lerp_(bufs, grads, 1 - mom)
                update = torch.stack(grads).lerp_(torch.stack(bufs), mom)
                update = newton_schulz(update, group["ns_steps"])
                torch._foreach_mul_(ps, 1 - lr * group["weight_decay"])
                scale = -lr * 0.2 * math.sqrt(max(shape[0], shape[1]))
                torch._foreach_add_(
                    ps, [u.to(p.dtype) for u, p in zip(update.unbind(0), ps, strict=True)], alpha=scale
                )


def optimizers(model):
    """Muon on the hidden 2D weights; AdamW on the output layer, biases, norms, embeddings and the patch convolution.
    Two learning rates each: the head (everything but DINOv2) and DINOv2."""
    trainable = [(n, p) for n, p in model.named_parameters() if p.requires_grad]
    output = model.head[-1].weight
    muon, adamw = [], []
    for tag, lr, params in [
        ("head", LR_HEAD, [p for n, p in trainable if not n.startswith("encoder.")]),
        ("vision", LR_VISION, [p for n, p in trainable if n.startswith("encoder.")]),
    ]:
        mats = [p for p in params if p.ndim == 2 and p is not output]
        ids = {id(p) for p in mats}
        muon.append({"params": mats, "lr": lr, "tag": f"{tag}_muon"})
        adamw.append({"params": [p for p in params if id(p) not in ids], "lr": lr, "tag": tag})
    return [
        torch.optim.AdamW(adamw, betas=BETAS, weight_decay=WEIGHT_DECAY, fused=True),
        BatchedMuon(muon, weight_decay=WEIGHT_DECAY),
    ]


def lr_factor(step):
    """Warmup, constant, then a 1-sqrt decay to MIN_LR_RATIO over the last DECAY_FRAC of the steps."""
    stable_end = STEPS - max(1, round(STEPS * DECAY_FRAC))
    if step < WARMUP:
        return (step + 1) / WARMUP
    if step < stable_end:
        return 1.0
    return MIN_LR_RATIO + (1 - MIN_LR_RATIO) * (1 - math.sqrt((step - stable_end) / (STEPS - stable_end)))


# ------------------------------------------------------------------------------------------------------------- main
def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--cache", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--log_every", type=int, default=250)
    args = p.parse_args()
    torch.manual_seed(args.seed)
    dev = torch.device("cuda")
    args.out.mkdir(parents=True, exist_ok=True)
    timing = {}

    # data, all on the GPU: images of every 3rd frame only, state, actions and tasks of every frame
    t = t_data = time.perf_counter()
    timing["startup_s"] = t - T0
    frames = torch.from_numpy(np.load(args.cache / f"frames_s{FRAME_STRIDE}.npy")).to(dev)
    state = torch.from_numpy(np.load(args.cache / "state.npy")).to(dev)
    action = torch.from_numpy(np.load(args.cache / "action.npy")).to(dev)
    ends = torch.from_numpy(np.load(args.cache / "ends.npy")).to(dev)
    task = torch.from_numpy(np.load(args.cache / "task.npy").astype(np.int64)).to(dev)
    texts = json.loads((args.cache / "tasks.json").read_text())
    torch.cuda.synchronize()
    timing["load_s"] = time.perf_counter() - t

    t = time.perf_counter()
    n = state.shape[0]
    starts = torch.cat([ends.new_zeros(1), ends[:-1]])
    episode = torch.repeat_interleave(torch.arange(len(ends), device=dev), ends - starts)
    # windows: every 3rd frame whose 15 actions lie inside its episode
    pos = torch.arange(n, device=dev)
    anchors = torch.nonzero((pos + CHUNK - 1 < ends[episode]) & (pos % FRAME_STRIDE == 0)).squeeze(1)
    # the episodes are the suites in order (prepare.py): the last 379 are Long's
    first_long = len(ends) - LONG_EPISODES
    long_tasks = set(task[starts[first_long:]].tolist())
    assert len(long_tasks) == 10 and not long_tasks & set(task[starts[:first_long]].tolist()), "suite order"
    weights = torch.where(episode[anchors] >= first_long, LONG_WEIGHT, 1.0)
    norms = {"state": stats(state.cpu().numpy()), "action": stats(action.cpu().numpy())}
    model = Policy({"stats": norms, "image_size": frames.shape[2]}).to(dev)

    def norm(x, s):
        return (x - torch.tensor(s["mean"], device=dev)) / torch.tensor(s["std"], device=dev).clamp(min=1e-3)

    state_n, action_n = norm(state, norms["state"]), norm(action, norms["action"])
    text_emb = model.embed_text(texts)  # once per task
    steps_ahead = torch.arange(CHUNK, device=dev)

    def loss_fn(views, st, goal, target):
        return F.mse_loss(model(views, st, goal).float(), target)

    step_fn = torch.compile(loss_fn)
    opts = optimizers(model)
    scheds = [torch.optim.lr_scheduler.LambdaLR(o, lr_factor) for o in opts]
    trainable = [p for p in model.parameters() if p.requires_grad]
    ema = [p.detach().clone() for p in trainable]
    model.train()
    torch.cuda.synchronize()
    timing["setup_s"] = time.perf_counter() - t

    t = time.perf_counter()
    log = (args.out / "log.jsonl").open("w")
    losses = []
    for step in range(1, STEPS + 1):
        idx = anchors[torch.multinomial(weights, BATCH, replacement=True)]
        for g in opts[1].param_groups:  # Muon's momentum 0.85 -> 0.95 over the first steps
            g["momentum"] = 0.85 + 0.10 * min(1.0, (step - 1) / MUON_MOMENTUM_WARMUP)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            loss = step_fn(
                frames[idx // FRAME_STRIDE], state_n[idx], text_emb[task[idx]], action_n[idx[:, None] + steps_ahead]
            )
        loss.backward()
        for o, sc in zip(opts, scheds, strict=True):
            o.step()
            o.zero_grad(set_to_none=True)
            sc.step()
        torch._foreach_lerp_(ema, [p.detach() for p in trainable], 1 - EMA)
        losses.append(loss.detach())
        if step % args.log_every == 0 or step == STEPS:
            rec = {
                "step": step,
                "loss": torch.stack(losses).mean().item(),
                **{f"lr_{g['tag']}": g["lr"] for o in opts for g in o.param_groups},
                "elapsed_s": time.perf_counter() - t,
                "peak_mem_gb": torch.cuda.max_memory_allocated() / 2**30,
            }
            if not math.isfinite(rec["loss"]):
                raise FloatingPointError(f"loss {rec['loss']} at step {step}")
            print(json.dumps(rec), flush=True)
            log.write(json.dumps(rec) + "\n")
            losses = []
    torch.cuda.synchronize()
    log.close()
    timing["train_s"] = time.perf_counter() - t

    t = time.perf_counter()
    torch._foreach_copy_([p.data for p in trainable], ema)
    save(model, args.out / "ckpt")
    timing["save_s"] = time.perf_counter() - t
    timing["total_s"] = time.perf_counter() - T0
    timing["data_to_ckpt_s"] = time.perf_counter() - t_data  # airbench's clock: from first access to the data
    timing["frames"], timing["windows"] = int(n), len(anchors)
    timing["params_m"] = sum(p.numel() for p in trainable) / 1e6
    (args.out / "timing.json").write_text(json.dumps(timing, indent=1))
    print(json.dumps(timing), flush=True)


if __name__ == "__main__":
    main()
