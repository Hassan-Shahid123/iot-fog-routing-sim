"""The four interchangeable strategies and the basic comparison methods."""
from abc import ABC, abstractmethod
from fog_model import t_total


class Strategy(ABC):
    keeps_backup = False

    @abstractmethod
    def select(self, task, nodes, ctx):
        """Return the chosen node."""


class Nearest(Strategy):
    """Lowest RTT, skipping nodes whose queue wait exceeds Tmax/2."""
    def select(self, task, nodes, ctx):
        ok = [n for n in nodes if n.Q / n.f <= task.Tmax / 2]
        return min(ok or nodes, key=lambda n: n.rtt)


class RoundRobin(Strategy):
    def __init__(self):
        self.i = 0

    def select(self, task, nodes, ctx):
        self.i += 1
        return nodes[(self.i - 1) % len(nodes)]


class LAFNS(Strategy):
    """Smallest total latency; within 5 %, the node with fewer hops."""
    keeps_backup = True

    def estimate(self, n, task, ctx):
        return t_total(n, task)

    def select(self, task, nodes, ctx):
        est = {n.name: self.estimate(n, task, ctx) for n in nodes}
        best = min(est.values())
        close = [n for n in nodes if est[n.name] <= 1.05 * best]
        return min(close, key=lambda n: (n.hops, est[n.name]))


class PredictiveLAFNS(LAFNS):
    """LA-FNS with the reported queue replaced by a forecast."""
    def __init__(self, model):
        self.model = model

    def estimate(self, n, task, ctx):
        return t_total(n, task, self.model.queue(n))


# ----- basic selection methods used only for comparison -----
class RandomNode(Strategy):
    def __init__(self, rng):
        self.rng = rng

    def select(self, task, nodes, ctx):
        return nodes[self.rng.integers(len(nodes))]


class PlainNearest(Strategy):
    def select(self, task, nodes, ctx):
        return min(nodes, key=lambda n: n.rtt)


class FastestCPU(Strategy):
    def select(self, task, nodes, ctx):
        return max(nodes, key=lambda n: n.f)


class LeastLoaded(Strategy):
    def select(self, task, nodes, ctx):
        return min(nodes, key=lambda n: n.Q)
