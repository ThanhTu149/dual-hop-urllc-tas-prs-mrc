"""Finite-blocklength dual-hop DF over independent quasi-static Rayleigh links."""

from dataclasses import dataclass, replace
from functools import lru_cache
from math import factorial

import numpy as np
from scipy.optimize import brentq
from scipy.special import gammainc, ndtr, roots_legendre


@dataclass(frozen=True)
class Link:
    antennas: int = 2
    relays: int = 2
    branches: int = 3
    bits: int = 256
    blocklength: int = 256  # k in the source equation, used in each hop's dispersion
    distance: float = 1.0
    location: float = 0.7  # d1/D
    power: float = 0.7  # P_S/P_0
    pathloss: float = 3.0

    @property
    def order(self):
        return self.antennas * self.relays

    @property
    def rate(self):
        return 2 * self.bits / self.blocklength

    def means(self, snr_db):
        total = 10.0 ** (snr_db / 10)
        d1 = self.distance * self.location
        d2 = self.distance * (1 - self.location)
        return total * self.power / d1**self.pathloss, (
            total * (1 - self.power) / d2**self.pathloss
        )


def combine(first, second, protocol="sdf"):
    if protocol == "fdf":
        # JCN Eq. (14): binary XOR of hop error indicators.
        return first * (1 - second) + (1 - first) * second
    if protocol != "sdf":
        raise ValueError(f"Unknown protocol: {protocol}")
    return first + (1 - first) * second


def cdfs(x, means, order, branches):
    first, second = means
    return (-np.expm1(-x / first)) ** order, gammainc(branches, x / second)


def normal_error(snr, rate, length):
    log_snr = np.log1p(snr)
    dispersion = -np.expm1(-2 * log_snr)
    with np.errstate(divide="ignore"):
        score = np.sqrt(length) * (log_snr - rate * np.log(2)) / np.sqrt(dispersion)
    return ndtr(-score)


@lru_cache
def linear_window(rate, length):
    center = np.expm1(rate * np.log(2))
    width = np.sqrt(2 * np.pi * np.expm1(2 * rate * np.log(2)) / length)
    return center - width / 2, center + width / 2, width


@lru_cache
def quadrature(rate, length, method, order):
    nodes, weights = roots_legendre(order)
    if method == "linear":
        low, high, width = linear_window(rate, length)
        low = max(0, low)
        return (high + low + (high - low) * nodes) / 2, weights * (high - low) / (2 * width)
    if method != "normal":
        raise ValueError(f"Unknown quadrature method: {method}")

    # Integrate F(x) times minus the derivative of the normal error kernel.
    # t = log(1+x) keeps the integration domain narrow at high code rates.
    threshold = rate * np.log(2)
    scale = np.sqrt(length)

    def score(t):
        return scale * (t - threshold) / np.sqrt(-np.expm1(-2 * t))

    low = brentq(lambda t: score(t) + 12, np.finfo(float).tiny, threshold)
    high = brentq(lambda t: score(t) - 12, threshold, threshold + 12 / scale)
    t = (high + low + (high - low) * nodes) / 2
    dispersion = -np.expm1(-2 * t)
    derivative = scale * (dispersion - (t - threshold) * np.exp(-2 * t)) / dispersion**1.5
    density = np.exp(-0.5 * score(t)**2) / np.sqrt(2 * np.pi)
    return np.expm1(t), weights * (high - low) / 2 * density * derivative


def hop_errors(link, snr_db, method="normal", nodes=128):
    x, weights = quadrature(link.rate, link.blocklength, method, nodes)
    first, second = cdfs(x, link.means(snr_db), link.order, link.branches)
    return float(first @ weights), float(second @ weights)


def asymptotic(link, snr_db, method="integral"):
    first, second = link.means(snr_db)
    if method == "midpoint":
        x = np.expm1(link.rate * np.log(2))
        return (x / first)**link.order + (x / second)**link.branches / factorial(link.branches)
    if method != "integral":
        raise ValueError(f"Unknown asymptotic method: {method}")
    x, weights = quadrature(link.rate, link.blocklength, "linear", 32)
    return float(((x / first)**link.order + (x / second)**link.branches / factorial(link.branches)) @ weights)


def optimized(link, snr_db, strategy):
    """Minimize the paper's high-SNR midpoint approximation at a fixed SNR."""
    p, m = link.order, link.branches
    exponent = link.pathloss
    total = 10.0 ** (snr_db / 10)
    threshold = np.expm1(link.rate * np.log(2))
    if strategy == "power":
        a = (threshold * (link.distance * link.location)**exponent / total)**p
        b = (threshold * (link.distance * (1 - link.location))**exponent / total)**m / factorial(m)
        fraction = brentq(lambda f: p * a * (1 - f)**(m + 1) - m * b * f**(p + 1), 0, 1, xtol=1e-14)
        return replace(link, power=fraction)
    if strategy != "location":
        raise ValueError(f"Unknown strategy: {strategy}")
    a = (threshold * link.distance**exponent / (total * link.power))**p
    b = (threshold * link.distance**exponent / (total * (1 - link.power)))**m / factorial(m)
    fraction = brentq(lambda f: p * a * f**(exponent * p - 1) - m * b * (1 - f)**(exponent * m - 1), 0, 1, xtol=1e-14)
    return replace(link, location=fraction)


def monte_carlo(link, snr_db, samples, seed, protocol="sdf"):
    """Explicit candidate fading draws and Bernoulli errors from the normal kernel."""
    rng = np.random.default_rng(seed)
    mean1, mean2 = link.means(snr_db)
    errors = 0
    first_errors = 0
    for start in range(0, samples, 50_000):
        size = min(50_000, samples - start)
        first = rng.exponential(mean1, (size, link.order)).max(axis=1)
        # PRS depends only on hop one, so a fresh i.i.d. hop-two vector has
        # the distribution of the selected relay's destination branches.
        second = rng.exponential(mean2, (size, link.branches)).sum(axis=1)
        fail1 = rng.random(size) < normal_error(first, link.rate, link.blocklength)
        fail2 = rng.random(size) < normal_error(second, link.rate, link.blocklength)
        first_errors += np.count_nonzero(fail1)
        failures = np.logical_xor(fail1, fail2) if protocol == "fdf" else fail1 | fail2
        errors += np.count_nonzero(failures)

    estimate = errors / samples
    z = 1.959963984540054
    correction = z**2 / samples
    mid = (estimate + correction / 2) / (1 + correction)
    half = z * np.sqrt(estimate * (1 - estimate) / samples + correction / (4 * samples)) / (1 + correction)
    return {
        "mc_trials": samples,
        "mc_seed": seed,
        "mc_errors": errors,
        "mc_bler": estimate,
        "mc_low95": max(0, mid - half),
        "mc_high95": min(1, mid + half),
        "mc_first_bler": first_errors / samples,
    }
