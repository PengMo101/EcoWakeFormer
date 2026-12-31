"""Species-wise Lagrange multiplier controllers (Eq. 14)."""
import numpy as np


class PIDLagrangian:
    """mu_s = [K_P e_s + K_I sum(e_s) + K_D d(e_s)]_+ with e_s = G_s - 1."""

    def __init__(self, n, kp=0.12, ki=0.008, kd=0.05, integral_max=25.0, ema=0.9):
        self.kp, self.ki, self.kd = kp, ki, kd
        self.integral_max, self.ema = integral_max, ema
        self.integral = np.zeros(n)
        self.e_smooth = None
        self.prev_smooth = None
        self.mu = np.zeros(n)

    def update(self, utilisation):
        e = np.asarray(utilisation, dtype=float) - 1.0
        self.integral = np.clip(self.integral + e, 0.0, self.integral_max)
        self.prev_smooth = e if self.e_smooth is None else self.e_smooth
        self.e_smooth = e if self.e_smooth is None else self.ema * self.e_smooth + (1 - self.ema) * e
        deriv = self.e_smooth - self.prev_smooth
        self.mu = np.maximum(self.kp * e + self.ki * self.integral + self.kd * deriv, 0.0)
        return self.mu


class GradientAscentLagrangian:
    """Plain dual ascent with a fixed gain (ablation)."""

    def __init__(self, n, lr=0.05):
        self.lr = lr
        self.mu = np.zeros(n)

    def update(self, utilisation):
        self.mu = np.maximum(self.mu + self.lr * (np.asarray(utilisation) - 1.0), 0.0)
        return self.mu


class FixedPenalty:
    """Constant penalty weight (ablation)."""

    def __init__(self, n, weight=1.0):
        self.mu = np.full(n, weight)

    def update(self, utilisation):
        return self.mu


def make_controller(kind, n, cfg):
    if kind == "pid":
        return PIDLagrangian(n, **cfg.get("pid", {}))
    if kind == "fixed_gain":
        return GradientAscentLagrangian(n, cfg.get("fixed_gain_lr", 0.05))
    if kind == "penalty":
        return FixedPenalty(n, cfg.get("penalty_weight", 1.0))
    raise ValueError(kind)
