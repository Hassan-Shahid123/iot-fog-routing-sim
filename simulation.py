"""Discrete-event simulation (SimPy): sensors -> gateway -> fog -> user."""
import time
from collections import Counter, deque

import numpy as np
import simpy

from fog_model import V, Node, Task, usable
from meta_selector import Decision, MetaSelector
from predictor import QueuePredictor, features
from strategies import (LAFNS, FastestCPU, LeastLoaded, PlainNearest,
                        PredictiveLAFNS, RandomNode, RoundRobin)

DURATION = 60.0      # simulated seconds per run
DAY = 30.0           # one compressed "day" of the arrival cycle (s)
WARMUP = 5.0         # requests before this time are not measured
STATUS = 1.0         # node status report period (s)
N_NODES = 10

# class: (share, data bits, cycles, memory MB, remaining deadline s)
CLASSES = {"alarm":   (0.10, 20e3, 1e6,   16,  0.040),
           "routine": (0.60, 2e3,  0.5e6, 8,   1.000),
           "ecg":     (0.30, 1e6,  100e6, 256, 0.200)}

# stage 1: sensor to gateway = processing + wireless transfer
SENSOR_PROC, WIRELESS_RATE = 0.002, 50e6

CLOUD = dict(d=1.5e6, R=50e6, f=8e9)      # fallback: far but never queues

BASELINES = ["Random", "Nearest node", "Highest CPU",
             "Least loaded", "Round robin"]
PROPOSED = ["LA-FNS", "Full system"]
METHODS = BASELINES + PROPOSED


def make_nodes(rng):
    """10 nodes: 1-5 GHz, 10-200 Mbps, 50 m - 2 km."""
    cpu = rng.permutation(np.linspace(1e9, 5e9, N_NODES))
    rate = rng.permutation(np.linspace(10e6, 200e6, N_NODES))
    dist = rng.permutation(np.linspace(50, 2000, N_NODES))
    nodes = []
    for i in range(N_NODES):
        hops = 1 + int(dist[i] // 600)
        rtt = 2 * dist[i] / V + 0.0005 * hops
        nodes.append(Node(f"F{i + 1}", float(dist[i]), float(rate[i]),
                          float(cpu[i]), hops, float(rtt)))
    return nodes


class FogServer:
    """The real node: one CPU serving a first-come first-served queue."""
    def __init__(self, env, info):
        self.env, self.f, self.R, self.d = env, info.f, info.R, info.d
        self.cpu = simpy.Resource(env, capacity=1)
        self.waiting = 0.0              # cycles queued or in service
        self.busy_total = 0.0
        self.started = None
        self.up = True

    def execute(self, cycles):
        self.waiting += cycles
        with self.cpu.request() as turn:
            yield turn
            self.started = self.env.now
            yield self.env.timeout(cycles / self.f)
            self.busy_total += cycles / self.f
            self.started = None
        self.waiting -= cycles

    def snapshot(self):
        """(remaining cycles, cumulative busy seconds) for a status report."""
        run = 0.0 if self.started is None else self.env.now - self.started
        return max(0.0, self.waiting - run * self.f), self.busy_total + run


class Gateway:
    def __init__(self, env, method, nodes, rng, model=None):
        self.env, self.method, self.nodes = env, method, nodes
        self.model = model
        self.servers = {n.name: FogServer(env, n) for n in nodes}
        self.noise = rng
        self.meta = MetaSelector(model)
        self.basic = {"Random": RandomNode(rng),
                      "Nearest node": PlainNearest(),
                      "Highest CPU": FastestCPU(),
                      "Least loaded": LeastLoaded(),
                      "Round robin": RoundRobin(),
                      "LA-FNS": LAFNS()}
        if model is not None:
            self.basic["LA-FNS + ML"] = PredictiveLAFNS(model)
        self.records, self.shares = [], Counter()
        self.resends = self.at_risk = self.decisions = 0
        self.decision_time = 0.0
        self.recent = deque()
        self.q_hist = {n.name: deque([0.0] * 3, maxlen=3) for n in nodes}
        self.last_x, self.log = {}, {n.name: [] for n in nodes}
        self.last_busy = {n.name: 0.0 for n in nodes}
        env.process(self.status_reports())

    # ----- node status, once per second -----
    def status_reports(self):
        while True:
            yield self.env.timeout(STATUS)
            now = self.env.now
            while self.recent and self.recent[0] < now - STATUS:
                self.recent.popleft()
            for n in self.nodes:
                s = self.servers[n.name]
                n.up = s.up
                queue, busy = s.snapshot()
                n.Q = queue
                n.rho = min(1.0, (busy - self.last_busy[n.name]) / STATUS)
                self.last_busy[n.name] = busy
                self.q_hist[n.name].append(queue)
                x = features(now, DAY, self.q_hist[n.name],
                             len(self.recent) / STATUS)
                if n.name in self.last_x:
                    self.log[n.name].append((self.last_x[n.name], queue))
                self.last_x[n.name] = x
                if self.model is not None:
                    self.model.update(n.name, x)

    # ----- decide which node executes a request -----
    def decide(self, task):
        ctx = {"mean_rho": sum(n.rho for n in self.nodes) / len(self.nodes)}
        if self.model is not None:
            ctx.update(mape=self.model.mape, corr=self.model.corr)
        if self.method == "Full system":
            return self.meta.route(task, self.nodes, ctx)
        if self.method.startswith("LA-FNS"):
            pool = usable(self.nodes, task)
        else:   # basic methods: only "node is up and the task fits"
            pool = [n for n in self.nodes if n.up and n.mem >= task.m]
        if not pool:
            return Decision(None, "cloud", "-")
        strategy = self.basic[self.method]
        node = strategy.select(task, pool, ctx)
        d = Decision(node, self.method, "-")
        if strategy.keeps_backup:
            d.estimate = strategy.estimate(node, task, ctx)
            d.at_risk = d.estimate > task.Tmax
            others = [n for n in pool if n is not node]
            if others:
                d.backup = min(others, key=lambda n:
                               strategy.estimate(n, task, ctx))
        node.Q += task.C
        return d

    # ----- send to a node and wait for the acknowledgment -----
    def send(self, task, node, cycles, done):
        s = self.servers[node.name]
        rate = s.R * self.noise.uniform(0.9, 1.1)
        yield self.env.timeout(task.D / rate + s.d / V)
        if not s.up:
            return                                  # request is lost
        yield self.env.process(s.execute(cycles))
        yield self.env.timeout(s.d / V)             # result to the user
        node.Q = max(0.0, node.Q - task.C)          # step 8: update
        node.R = 0.9 * node.R + 0.1 * rate
        if self.model is not None:
            self.model.book(node.name, -task.C)
        if not done.triggered:
            done.succeed()

    def handle(self, task, factor):
        created = self.env.now
        stage1 = SENSOR_PROC + task.D / WIRELESS_RATE
        yield self.env.timeout(stage1)
        arrived = self.env.now
        self.recent.append(arrived)
        t0 = time.perf_counter()
        d = self.decide(task)
        self.decision_time += time.perf_counter() - t0
        self.decisions += 1
        measured = created >= WARMUP
        if measured:
            self.shares[d.strategy] += 1
            self.at_risk += d.at_risk
        # real CPU demand differs from the estimate by up to 20 %
        cycles = task.C * factor
        if d.node is None:                          # cloud fallback
            yield self.env.timeout(task.D / CLOUD["R"]
                                   + 2 * CLOUD["d"] / V + cycles / CLOUD["f"])
        else:
            if self.model is not None:
                self.model.book(d.node.name, task.C)
            done = self.env.event()
            self.env.process(self.send(task, d.node, cycles, done))
            if d.backup is not None:                # step 7: timeout, resend
                yield done | self.env.timeout(2 * d.estimate)
                if not done.triggered:
                    self.resends += measured
                    d.backup.Q += task.C
                    if self.model is not None:
                        self.model.book(d.backup.name, task.C)
                    self.env.process(
                        self.send(task, d.backup, cycles, done))
            yield done
        if measured:
            completion = self.env.now - arrived
            self.records.append((task.kind, stage1 + completion, completion,
                                 completion > task.Tmax))


def run(method, load, seed, model=None, duration=DURATION):
    """Simulate one run. load = average arrival rate (requests/s)."""
    env = simpy.Environment()
    topo = np.random.default_rng(1000 + seed)   # same nodes and workload
    work = np.random.default_rng(2000 + seed)   # for every method
    noise = np.random.default_rng(3000 + seed)
    gw = Gateway(env, method, make_nodes(topo), noise, model)
    names = list(CLASSES)
    shares = [CLASSES[k][0] for k in names]
    arrivals = []

    def source():
        peak = 1.5 * load
        requests = []
        while True:                              # thinned Poisson process
            yield env.timeout(work.exponential(1 / peak))
            if env.now >= duration:
                break
            rate = load * (1 + 0.5 * np.sin(2 * np.pi * env.now / DAY))
            if work.uniform() * peak > rate:
                continue
            kind = names[work.choice(len(names), p=shares)]
            _, D, C, m, Tmax = CLASSES[kind]
            arrivals.append(env.now)
            requests.append(env.process(gw.handle(Task(D, C, m, Tmax, kind),
                                                  work.uniform(0.8, 1.2))))
        yield simpy.AllOf(env, requests)         # let every request finish

    env.run(until=env.process(source()))
    gw.arrivals = arrivals
    return gw


def train_predictor(load, seed):
    """Offline training on the gateway's own LA-FNS log (4 days)."""
    gw = run("LA-FNS", load, seed + 500, duration=4 * DAY)
    bins = np.histogram(gw.arrivals, bins=40, range=(0, 4 * DAY))[0]
    model = QueuePredictor()
    model.fit(gw.log, [bins[20:30], bins[30:40]])
    return model


def summarize(gw):
    kind = np.array([r[0] for r in gw.records])
    e2e = np.array([r[1] for r in gw.records]) * 1000
    comp = np.array([r[2] for r in gw.records]) * 1000
    miss = np.array([r[3] for r in gw.records]) * 100
    out = {"e2e": e2e.mean(), "p95": np.percentile(e2e, 95),
           "completion": comp.mean(), "miss": miss.mean(),
           "decision_us": gw.decision_time / gw.decisions * 1e6,
           "resend": gw.resends / len(kind) * 100,
           "at_risk": gw.at_risk / len(kind) * 100}
    for k in CLASSES:
        out["e2e_" + k] = e2e[kind == k].mean()
        out["miss_" + k] = miss[kind == k].mean()
    total = sum(gw.shares.values())
    for k in ("nearest", "rr", "lafns", "ml", "cloud"):
        out["share_" + k] = gw.shares[k] / total * 100
    return out
