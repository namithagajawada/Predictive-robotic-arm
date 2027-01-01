"""'Resting fist = Rock': a second way to answer Rock, for throws where the GRU stays unsure (pause before the throw, small downstroke, slow player).
Causal; used by rps_demo.py and checked by rock_rule_test.py."""
from collections import deque


class RestingFist:
    """True once index+middle have stayed closed and the wrist has stayed still for `hold_s`, with the hand DOWN again (not paused at the top).
    If the hand never came down, a closed still fist counts only after `fallback_s`."""
    def __init__(self, hold_s=0.35, still=0.20, closed=0.6, drop=0.5, rise=0.35, fallback_s=2.0):
        self.hold_s, self.still, self.closed, self.drop, self.rise, self.fallback_s = hold_s, still, closed, drop, rise, fallback_s
        self.start(0.0)

    def start(self, t): self.t0 = t; self.first = []; self.top = None; self.buf = deque()

    def update(self, t, wy, curl4):
        """wy = wrist height / hand size (larger = lower)."""
        if len(self.first) < 3: self.first.append(wy)
        start = sum(self.first) / len(self.first); self.top = wy if self.top is None else min(self.top, wy)
        if (curl4[0] + curl4[1]) / 2 < self.closed: self.buf.clear(); return False
        self.buf.append((t, wy))
        while len(self.buf) > 1 and t - self.buf[1][0] >= self.hold_s: self.buf.popleft()
        ys = [y for _, y in self.buf]
        if t - self.buf[0][0] < self.hold_s - 1e-6 or max(ys) - min(ys) > self.still: return False
        rose = start - self.top
        return (rose > self.rise and wy - self.top >= self.drop * rose) or t - self.t0 >= self.fallback_s
