"""Working procedure on the example of Assignment 1 (Tables 5-7)."""
from fog_model import Node, Task, latency_parts, t_total
from meta_selector import MetaSelector


def example_nodes():
    #    name  d(m)  R(bit/s) f(Hz) hops rtt(s)  mem   Q(cycles) rho
    return [Node("A", 50,   20e6,  1e9, 1, 0.002, 4096, 100e6,  0.4),
            Node("B", 200,  100e6, 2e9, 2, 0.004, 4096, 100e6,  0.3),
            Node("C", 1000, 100e6, 5e9, 3, 0.008, 8192, 1000e6, 0.3),
            Node("D", 2000, 10e6,  2e9, 3, 0.010, 4096, 0.0,    0.2)]


ALARM = Task(D=20e3, C=1e6, m=16, Tmax=0.040, kind="Cardiac alarm")
SAMPLE = Task(D=2e3, C=0.5e6, m=8, Tmax=1.0, kind="Temperature sample")
ECG = Task(D=1e6, C=100e6, m=256, Tmax=0.200, kind="ECG analysis")
CTX = {"mean_rho": 0.3}


def main():
    nodes = example_nodes()
    print("ECG request: D = 1 Mb, C = 100 Mcycles, Tmax = 200 ms\n")
    print("Node   Ttx    Tprop   Tqueue  Tproc   Ttotal (ms)")
    for n in nodes:
        tx, pr, qu, pc = (x * 1000 for x in latency_parts(n, ECG))
        print(f"{n.name:4}{tx:7.1f}{pr:8.3f}{qu:9.1f}{pc:7.1f}"
              f"{t_total(n, ECG) * 1000:9.1f}")

    d = MetaSelector().route(ECG, nodes, CTX)
    print(f"\nRule {d.rule} -> {d.strategy}: node {d.node.name}, "
          f"{d.estimate * 1000:.1f} ms, backup {d.backup.name}")

    base = example_nodes()
    la = t_total(base[1], ECG) * 1000
    print("\nBasic method        Node  Latency  Reduction by LA-FNS")
    for label, n in [("Nearest node", base[0]), ("Highest CPU", base[2]),
                     ("Least loaded", base[3])]:
        t = t_total(n, ECG) * 1000
        print(f"{label:20}{n.name:4}{t:9.1f}{(t - la) / t * 100:12.1f} %")
    avg = sum(t_total(n, ECG) for n in base) / 4 * 1000
    print(f"{'Round robin (avg)':20}{'any':4}{avg:9.1f}"
          f"{(avg - la) / avg * 100:12.1f} %")

    again = MetaSelector().route(ECG, nodes, CTX)
    print(f"\nLoad booking: identical next request -> {again.node.name} "
          f"({again.estimate * 1000:.1f} ms)")

    print("\nRequest              Rule  Strategy  Node  Latency (ms)")
    for task in (ALARM, SAMPLE, ECG):
        fresh = example_nodes()
        d = MetaSelector().route(task, fresh, CTX)
        t = t_total(d.node, task, example_nodes()[
            "ABCD".index(d.node.name)].Q) * 1000
        print(f"{task.kind:21}{d.rule:6}{d.strategy:10}{d.node.name:6}{t:.1f}")

    meta, shared = MetaSelector(), example_nodes()
    order = [meta.route(SAMPLE, shared, CTX).node.name for _ in range(6)]
    print("\nRound robin order for samples:", " ".join(order))

    down = example_nodes()
    down[1].up = False
    d = MetaSelector().route(ECG, down, CTX)
    print(f"Node B down  -> filter removes it, chosen node {d.node.name}")
    for n in down:
        n.rho = 0.9
    d = MetaSelector().route(ECG, down, CTX)
    print(f"All overloaded -> {d.strategy} fallback")


if __name__ == "__main__":
    main()
