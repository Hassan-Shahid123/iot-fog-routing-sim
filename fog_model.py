"""System model: requests, fog nodes and the latency equations (Eqs. 1-3)."""
from dataclasses import dataclass

V = 2e8          # signal speed (m/s)
RHO_MAX = 0.8    # utilization limit of the safety filter


@dataclass
class Task:
    D: float                  # data size (bits)
    C: float                  # computation (CPU cycles)
    m: float                  # memory demand (MB)
    Tmax: float               # remaining deadline at the gateway (s)
    kind: str = "generic"


@dataclass
class Node:
    """One row of the gateway's node table."""
    name: str
    d: float                  # distance (m)
    R: float                  # link rate (bits/s)
    f: float                  # CPU speed (cycles/s)
    hops: int
    rtt: float                # round-trip time (s)
    mem: float = 4096         # free memory (MB)
    Q: float = 0.0            # waiting work (cycles)
    rho: float = 0.0          # utilization, 0 to 1
    up: bool = True


def latency_parts(n, t, q=None):
    """Return (Ttx, Tprop, Tqueue, Tproc) in seconds."""
    q = n.Q if q is None else q
    return t.D / n.R, 2 * n.d / V, q / n.f, t.C / n.f


def t_total(n, t, q=None):
    """Eq. (1): total node-dependent latency."""
    return sum(latency_parts(n, t, q))


def usable(nodes, t):
    """Safety filter: node is up, not overloaded and has enough memory."""
    return [n for n in nodes
            if n.up and n.rho <= RHO_MAX and n.mem >= t.m]
