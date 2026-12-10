"""vla-eval model server for a train.py checkpoint; each predicted 15-step chunk runs open loop.

    python serve.py --checkpoint <run>/ckpt [--port 8000] [--max-batch-size 16]

Observations are used as vla-eval's LIBERO benchmark sends them (256² RGB, no flip): each camera area-resized to the
training size, the 8-d state (position, axis-angle in robosuite's form, gripper qpos) normalized with the training
statistics, the instruction embedded by the frozen text encoder."""

import argparse
from pathlib import Path

import cv2
import numpy as np
import torch
from vla_eval import columns
from vla_eval.model_servers.predict import PredictModelServer
from vla_eval.model_servers.serve import serve
from vla_eval.specs import GRIPPER_CLOSE_POS, IMAGE_RGB, LANGUAGE, POSITION_DELTA, RAW, ROTATION_AA

from train import CHUNK, load

CAMERAS = ("agentview", "wrist")  # vla-eval's image keys, in the cache's camera order


class Server(PredictModelServer):
    def __init__(self, checkpoint, max_batch_size=16):
        self.policy = load(Path(checkpoint))
        self.size = self.policy.config["image_size"]
        super().__init__(chunk_size=CHUNK, max_batch_size=max_batch_size)
        dummy = {
            "images": {c: np.zeros((256, 256, 3), np.uint8) for c in CAMERAS},
            "states": np.zeros(8, np.float32),
            "task_description": "warm up",
        }
        for n in (max_batch_size, 1):  # before the port answers: a first forward can outlast the client's timeout
            self._predict([dummy] * n)
        print(f"serving {checkpoint}: executing {CHUNK} of {CHUNK}", flush=True)

    def predict_batch(self, obs, rows):
        return {"actions": self._predict(columns.split(obs, len(rows)))}

    def _resize(self, image):
        image = np.asarray(image)[..., :3]
        if image.shape[:2] == (self.size, self.size):
            return image
        return cv2.resize(image, (self.size, self.size), interpolation=cv2.INTER_AREA)

    @torch.inference_mode()
    def _predict(self, observations):
        """-> (B, CHUNK, 7) actions in the benchmark's convention."""
        st, at = self.policy.config["stats"]["state"], self.policy.config["stats"]["action"]
        views = np.stack([[self._resize(o["images"][c]) for c in CAMERAS] for o in observations])
        state = (np.stack([np.asarray(o["states"], np.float32) for o in observations]) - st["mean"]) / _std(st)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            out = self.policy(
                torch.from_numpy(views).cuda(),
                torch.from_numpy(state.astype(np.float32)).cuda(),
                self.policy.embed_text([o["task_description"] for o in observations]),
            )
        out = out.float().cpu().numpy()
        return (out * _std(at) + np.asarray(at["mean"], np.float32)).astype(np.float32)

    def get_observation_params(self):
        # the data's axis-angle is robosuite's (angle near +pi); vla-eval's default antipodal form sends near -pi
        return {"send_wrist_image": True, "send_state": True, "quat_no_antipodal": True}

    def get_action_spec(self):  # delta position and axis-angle; gripper -1 open / +1 closed
        return {"position": POSITION_DELTA, "rotation": ROTATION_AA, "gripper": GRIPPER_CLOSE_POS}

    def get_observation_spec(self):
        return {**{c: IMAGE_RGB for c in CAMERAS}, "language": LANGUAGE, "state": RAW}


def _std(s):  # a floor for constant dimensions, as in training
    return np.maximum(np.asarray(s["std"], np.float32), 1e-3)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--max-batch-size", type=int, default=16)
    p.add_argument("--host", default="0.0.0.0")
    p.add_argument("--port", type=int, default=8000)
    a = p.parse_args()
    serve(Server(a.checkpoint, a.max_batch_size), host=a.host, port=a.port)


if __name__ == "__main__":
    main()
