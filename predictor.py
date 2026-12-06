"""Ridge-regression forecast of each node's queue (Eq. 5)."""
import numpy as np


def features(t, day, q_hist, arrival_rate):
    """Bias, time of day (sin, cos), last 3 queue reports, arrival rate."""
    angle = 2 * np.pi * (t % day) / day
    return np.array([1.0, np.sin(angle), np.cos(angle),
                     q_hist[-1] / 1e9, q_hist[-2] / 1e9, q_hist[-3] / 1e9,
                     arrival_rate / 1000.0])


class QueuePredictor:
    def __init__(self, lam=1e-2):
        self.lam = lam
        self.w = {}
        self.pred = {}
        self.mape = 1.0
        self.corr = 0.0

    def fit(self, log, arrivals_per_day):
        """log[node] = list of (feature vector, next queue report)."""
        errors = []
        for name, rows in log.items():
            X = np.array([r[0] for r in rows])
            y = np.array([r[1] for r in rows]) / 1e9
            cut = int(0.8 * len(rows))          # last 20 % for validation
            A = X[:cut].T @ X[:cut] + self.lam * np.eye(X.shape[1])
            self.w[name] = np.linalg.solve(A, X[:cut].T @ y[:cut])
            guess = np.clip(X[cut:] @ self.w[name], 0, None)
            busy = y[cut:] > 0.01               # MAPE is undefined near 0
            errors.extend(np.abs(guess[busy] - y[cut:][busy]) / y[cut:][busy])
        self.mape = float(np.mean(errors)) if errors else 1.0
        if len(arrivals_per_day) >= 2:
            self.corr = float(np.corrcoef(arrivals_per_day[-2],
                                          arrivals_per_day[-1])[0, 1])

    def update(self, name, x):
        self.pred[name] = max(0.0, float(x @ self.w[name])) * 1e9

    def book(self, name, cycles):
        if name in self.pred:
            self.pred[name] = max(0.0, self.pred[name] + cycles)

    def queue(self, node):
        return self.pred.get(node.name, node.Q)
