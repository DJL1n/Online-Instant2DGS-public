"""Wrap upstream classes in-process only, use the original Hydra entry point."""

import json
import os
import random
import runpy
import time
from pathlib import Path
import numpy as np
import torch
from mapping import mapper
from planning import confidence

tag = os.environ["TAG"]
out = Path("runs") / tag
random.seed(42)
np.random.seed(42)
torch.manual_seed(42)
if not tag.startswith("native"):
    from arena import ArenaMap, Query

    mapper.GaussianMap = ArenaMap
    confidence.GaussianRenderer = Query
cls = mapper.GaussianMap
renderer = confidence.GaussianRenderer
update = cls.update
utility = confidence.Confidence.cal_utility
render = renderer.render_view
run = mapper.IncrementalMapper.run
frames = []
events = []
in_query = False
query_host = 0.0


def timed_render(self, *args, **kw):
    global query_host
    if not in_query:
        return render(self, *args, **kw)
    a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    start = time.perf_counter()
    a.record()
    result = render(self, *args, **kw)
    b.record()
    query_host += time.perf_counter() - start
    events.append((a, b))
    return result


def plan(self, *args, **kw):
    global in_query
    in_query = True
    try:
        return utility(self, *args, **kw)
    finally:
        in_query = False


def timed_update(self, frame):
    global query_host
    torch.cuda.synchronize()
    t = time.perf_counter()
    update(self, frame)
    torch.cuda.synchronize()
    elapsed = time.perf_counter() - t
    row = dict(
        step=len(frames) + 1,
        map_s=elapsed,
        queries=len(events),
        query_s=sum(a.elapsed_time(b) for a, b in events) * 1e-3,
        query_host_s=query_host,
        n=len(self.get_means),
        pose=frame["extrinsic"].cpu().tolist(),
        peak_mib=torch.cuda.max_memory_allocated() / 2**20,
    )
    if hasattr(self, "status"):
        row.update(self.status())
    events.clear()
    query_host = 0.0
    frames.append(row)
    with (out / "frames.jsonl").open("a") as f:
        print(json.dumps(row), file=f)
    print("TIMED", row["step"], row["n"], elapsed, row["query_s"])


def episode(self):
    torch.cuda.synchronize()
    start = time.perf_counter()
    run(self)
    torch.cuda.synchronize()
    wall = time.perf_counter() - start
    mapping = sum(r["map_s"] for r in frames)
    query = sum(r["query_s"] for r in frames)
    data = dict(
        steps=len(frames),
        wall=wall,
        mapping=mapping,
        query=query,
        other=wall - mapping - query,
        queries=sum(r["queries"] for r in frames),
        peak_mib=frames[-1]["peak_mib"],
        mission=self.recorder.time_dict,
        explored_pct=100 * (1 - float(self.voxel_map.unexplored_mask.float().mean())),
    )
    (out / "episode.json").write_text(json.dumps(data, indent=2))
    print("EPISODE", data)


if __name__ == "__main__":
    cls.update = timed_update
    renderer.render_view = timed_render
    confidence.Confidence.cal_utility = plan
    mapper.IncrementalMapper.run = episode
    runpy.run_path(os.environ["UP"] + "/main.py", run_name="__main__")
