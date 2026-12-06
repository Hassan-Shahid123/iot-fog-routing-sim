"""Level 1: the rule-based Meta-Selector (Table 4) and the routing step."""
from dataclasses import dataclass

from fog_model import t_total, usable
from strategies import LAFNS, Nearest, PredictiveLAFNS, RoundRobin

T_FAST = 0.05                    # P1 threshold (s)
C_LIGHT, D_LIGHT = 10e6, 1e5     # P2 thresholds (cycles, bits)
RHO_LIGHT = 0.5
CORR_MIN, MAPE_MAX = 0.7, 0.15   # P3 thresholds


@dataclass
class Decision:
    node: object                 # chosen node, None means cloud fallback
    strategy: str
    rule: str
    estimate: float = 0.0
    backup: object = None
    at_risk: bool = False


class MetaSelector:
    def __init__(self, model=None):
        self.model = model
        self.s = {"nearest": Nearest(), "rr": RoundRobin(),
                  "lafns": LAFNS()}
        if model is not None:
            self.s["ml"] = PredictiveLAFNS(model)

    def choose(self, task, ctx):
        """Rules are tested top to bottom; the first match wins."""
        if task.Tmax < T_FAST:
            return "nearest", "P1"
        if (task.C <= C_LIGHT and task.D <= D_LIGHT
                and ctx["mean_rho"] <= RHO_LIGHT):
            return "rr", "P2"
        if ("ml" in self.s and ctx.get("corr", 0) >= CORR_MIN
                and ctx.get("mape", 1) <= MAPE_MAX):
            return "ml", "P3"
        return "lafns", "P4"

    def route(self, task, nodes, ctx):
        pool = usable(nodes, task)                     # step 3: filter
        if not pool:
            return Decision(None, "cloud", "-")
        key, rule = self.choose(task, ctx)             # step 4
        strategy = self.s[key]
        node = strategy.select(task, pool, ctx)        # step 5
        est = (strategy.estimate(node, task, ctx)
               if strategy.keeps_backup else t_total(node, task))
        decision = Decision(node, key, rule, est,
                            at_risk=est > task.Tmax)
        if strategy.keeps_backup and len(pool) > 1:
            decision.backup = min(
                (n for n in pool if n is not node),
                key=lambda n: strategy.estimate(n, task, ctx))
        node.Q += task.C                               # step 6: book
        return decision
