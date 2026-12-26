from online import Mapper
from tests.regression import frame

a = frame(0)
a.rgb.fill_(128)
a.depth.fill_(1.45)
m = Mapper(steps=1, capacity=4096, pairs=250000)
m.push(a)
m.ready.synchronize()
m.check()
assert m.tile_stats[0].item() == 0
for i in range(3):
    m.steps = 15
    m.push(a)
    m.ready.synchronize()
    m.check()
    print(m.tile_stats.tolist(), m.graph_stats)
skip, total, _ = m.tile_stats.tolist()
assert 0 < skip <= total * 0.75 and m.graph_stats[1] == 2
assert not m.stats[0].item()
