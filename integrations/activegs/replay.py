"""Compare both mappers on one cached stream from the baseline trajectory."""

import gc
import json
import os
from pathlib import Path
import pickle
import random
import time

import hydra
import numpy as np
import torch
from mapping.gaussian_map import GaussianMap
from simulator import get_simulator
from arena import ArenaMap


def seed():
    random.seed(42)
    np.random.seed(42)
    torch.manual_seed(42)


def main():
    seed()
    with hydra.initialize_config_dir(config_dir=os.environ["UP"] + "/config", version_base=None):
        cfg = hydra.compose(
            config_name="main",
            overrides=["planner=confidence", "scene=replica/office0", "use_gui=false"],
        )
    sim = get_simulator(cfg)
    with open("runs/native/frames.jsonl") as src:
        poses = [torch.tensor(json.loads(line)["pose"]) for line in src]
    native = Path("experiments/native/replica/office0/confidence/0/map")
    last = np.loadtxt(native / "record_info.txt", ndmin=2)[-1]
    if not poses or len(poses) != int(last[0]):
        raise ValueError("Complete the original ActiveGS mission before replay.")
    observations = [{k: v.cpu().clone() for k, v in sim.simulate(pose).items()} for pose in poses]
    cameras = [
        f["extrinsic"].flatten().tolist() + f["intrinsic"].flatten().tolist() for f in observations
    ]
    with (native / f"cameras_{len(poses):03}.pkl").open("rb") as src:
        np.testing.assert_allclose(cameras, pickle.load(src), rtol=1e-5, atol=1e-8)
    dest = Path("experiments/fixed/replica/office0/confidence/0/map")
    dest.mkdir(parents=True)
    device = torch.device("cuda")
    for index, cls in enumerate((GaussianMap, ArenaMap), 1):
        seed()
        mapper = cls(cfg.mapper.gaussian_map, device)
        times = []
        for i, obs in enumerate(observations, 1):
            frame = {k: v.to(device, copy=True) for k, v in obs.items()}
            torch.cuda.synchronize()
            start = time.perf_counter()
            mapper.update(frame)
            torch.cuda.synchronize()
            times.append(time.perf_counter() - start)
            if i % 10 == 0 or i == len(poses):
                print(cls.__name__, i, sum(times), len(mapper.get_means))
        # Upstream evaluation indexes maps by ID. Both IDs use every pose.
        mapper.save(str(dest), f"{index:03}")
        with (dest / f"cameras_{index:03}.pkl").open("wb") as out:
            pickle.dump(cameras, out)
        with (dest / "record_info.txt").open("a") as out:
            print(f"{index:03}", sum(times), last[2], file=out)
        (dest / f"seconds_{index:03}.json").write_text(json.dumps(times))
        del mapper
        gc.collect()
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
