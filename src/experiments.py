"""Regenerate the report's eight benchmark figures and their numeric data."""

import argparse
import csv
from dataclasses import replace
from itertools import count
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm
import numpy as np
from scipy.optimize import brentq

from src.urllc import Link, asymptotic, combine, hop_errors, monte_carlo, optimized


ROOT = Path(__file__).resolve().parents[1]
COLORS = ("#0072B2", "#C44E00", "#007F5F")
MARKERS = ("o", "s", "^")
SNR_LABEL = r"Total transmit SNR $\bar{\gamma}$ (dB)"


class Experiments:
    def __init__(self, output, trials, seed):
        self.data = output / "data"
        self.figures = output / "figures"
        self.data.mkdir(parents=True, exist_ok=True)
        self.figures.mkdir(parents=True, exist_ok=True)
        self.trials = trials
        self.seeds = count(seed)

    def evaluate(self, link, snr, protocol, simulate):
        first, second = hop_errors(link, snr)
        row = {
            "T": link.antennas, "N": link.relays, "M": link.branches,
            "bits": link.bits, "k": link.blocklength, "D": link.distance,
            "d1_over_D": link.location, "power_fraction": link.power,
            "eta": link.pathloss,
            "snr_db": snr, "protocol": protocol,
            "normal_first": first, "normal_second": second,
            "normal_bler": combine(first, second, protocol),
            "linear_bler": combine(*hop_errors(link, snr, "linear"), protocol),
            "asym_integral": asymptotic(link, snr),
            "asym_midpoint": asymptotic(link, snr, "midpoint"),
        }
        if simulate:
            row.update(monte_carlo(link, snr, self.trials, next(self.seeds), protocol))
        return row

    def grid(self, links, values, parameter, protocol="fdf", step=2):
        rows = []
        for label, link, snr in links:
            for index, value in enumerate(values):
                if parameter == "snr_db":
                    snr = value
                else:
                    link = replace(link, **{parameter: value})
                rows.append({"series": label, **self.evaluate(link, snr, protocol, index % step == 0)})
        return rows

    def write(self, name, rows, fig=None):
        keys = list(dict.fromkeys(key for row in rows for key in row))
        with (self.data / f"{name}.csv").open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, keys)
            writer.writeheader()
            writer.writerows(rows)
        if fig is not None:
            fig.savefig(self.figures / f"{name}.pdf")
            plt.close(fig)


def chart(xlabel, ylim=(1e-6, 1)):
    fig, ax = plt.subplots(figsize=(3.42, 2.27), layout="constrained")
    ax.set(xlabel=xlabel, ylabel="End-to-end BLER", yscale="log", ylim=ylim)
    ax.grid(True, alpha=0.25)
    return fig, ax


def curve(ax, rows, x, color, label, marker, style="-", method="normal_bler"):
    ax.plot([r[x] for r in rows], [r[method] for r in rows], style, color=color, label=label)
    points = [r for r in rows if r.get("mc_errors", 0)]
    ax.plot([r[x] for r in points], [r["mc_bler"] for r in points], marker, color=color,
            markerfacecolor="white", linestyle="none", markersize=3, markeredgewidth=0.65)


def subset(rows, label):
    return [row for row in rows if row["series"] == label]


def benchmark(ex):
    # The V-A curves imply unit mean channel gains on both hops. Applying
    # literal distance loss cannot reproduce their SNR axis or antenna floor.
    base = Link(distance=10.0, pathloss=0.0)
    snrs = list(range(0, 31))
    rows = []
    fig, ax = chart(SNR_LABEL, (1e-5, 1.1))
    for t, color, marker in zip((1, 2, 3), COLORS, MARKERS):
        link = replace(base, antennas=t)
        for protocol, style in (("sdf", "-"), ("fdf", "--")):
            label = f"T={t}, {protocol.upper()}"
            series = ex.grid([(label, link, 0)], snrs, "snr_db", protocol, step=6)
            curve(ax, series, "snr_db", color, label, marker, style)
            rows.extend(series)
    ax.legend(ncol=2, loc="lower left")
    ex.write("fig2_protocols", rows, fig)

    snrs = (10, 15, 20)
    links = [(f"{snr} dB", base, snr) for snr in snrs]
    for filename, parameter, column, values, label, ylim in (
        ("fig3_source_antennas", "antennas", "T", range(1, 11), r"Source antennas $T$", (1e-5, 1)),
        ("fig5_blocklength", "blocklength", "k", range(100, 901, 25), r"Blocklength parameter $k$ (CU)", (1e-7, 1.1)),
    ):
        scenarios = links if parameter == "antennas" else [(name, replace(link, relays=4), snr) for name, link, snr in links]
        rows = ex.grid(scenarios, values, parameter, step=1 if parameter == "antennas" else 4)
        fig, ax = chart(label, ylim)
        for (name, _, _), color, marker in zip(links, COLORS, MARKERS):
            curve(ax, subset(rows, name), column, color, name, marker)
        ax.legend(loc="upper right")
        ex.write(filename, rows, fig)

    fig, axes = plt.subplots(1, 3, figsize=(7.04, 2.16), sharex=True, sharey=True, layout="constrained")
    rows = []
    for snr, ax in zip((5, 10, 15), axes):
        grid = np.zeros((6, 6))
        for n in range(1, 7):
            for m in range(1, 7):
                link = replace(base, relays=n, branches=m)
                row = ex.evaluate(link, snr, "fdf", n in (1, 3, 6) and m in (1, 3, 6))
                grid[m - 1, n - 1] = row["normal_bler"]
                rows.append({"series": f"{snr} dB", **row})
        raster = ax.imshow(grid, origin="lower", extent=(0.5, 6.5, 0.5, 6.5), interpolation="nearest",
                           cmap="viridis_r", norm=LogNorm(1e-6, 1))
        ax.set(title=f"{snr} dB", xlabel=r"Relays $N$", xticks=range(1, 7), yticks=range(1, 7))
        ax.set_xticks(np.arange(0.5, 6.5, 1), minor=True)
        ax.set_yticks(np.arange(0.5, 6.5, 1), minor=True)
        ax.grid(which="minor", alpha=0.22, color="white")
    axes[0].set_ylabel(r"Receive branches $M$")
    fig.colorbar(raster, ax=axes, label="End-to-end BLER", pad=0.02)
    ex.write("fig4_relay_receive_grid", rows, fig)

    links = [(f"$k={k}$", replace(base, relays=4, blocklength=k), 0) for k in (256, 512, 1024)]
    rows = ex.grid(links, list(range(19)) + [25, 30, 35, 40], "snr_db", step=3)
    fig, ax = chart(SNR_LABEL, (1e-6, 1.1))
    for (name, _, _), color, marker in zip(links, COLORS, MARKERS):
        series = subset(rows, name)
        curve(ax, series, "snr_db", color, name, marker, method="linear_bler")
        ax.plot([r["snr_db"] for r in series], [r["normal_bler"] for r in series], ":", color=color)
        ax.plot([r["snr_db"] for r in series], [r["asym_integral"] for r in series], "--", color=color)
    ax.set_xlim(0, 18)
    ax.legend(loc="lower left")
    ex.write("fig6_asymptotics", rows, fig)

    rows = ex.grid([("SDF", replace(base, relays=4), 20)],
                   sorted(set(range(100, 1001, 50))), "blocklength", "sdf", step=2)
    fig, axes = plt.subplots(1, 2, figsize=(7.04, 2.24), layout="constrained")
    metrics = []
    for alpha, color, marker in zip((0.5, 1.5, 2.5), COLORS, MARKERS):
        series = []
        for row in rows:
            k = row["k"]
            latency = (1 + alpha) * k * (2 - row["normal_first"])
            record = {**row, "alpha": alpha, "latency_cu": latency,
                      "goodput_bpcu": base.bits * (1 - row["normal_bler"]) / latency}
            if "mc_bler" in row:
                mc_latency = (1 + alpha) * k * (2 - row["mc_first_bler"])
                record.update(mc_latency_cu=mc_latency, mc_goodput_bpcu=base.bits * (1 - row["mc_bler"]) / mc_latency)
            series.append(record)
        for ax, metric in zip(axes, ("latency_cu", "goodput_bpcu")):
            ax.plot([r["k"] for r in series], [r[metric] for r in series], color=color, label=fr"$\alpha={alpha}$")
            points = [r for r in series if "mc_" + metric in r]
            ax.plot([r["k"] for r in points], [r["mc_" + metric] for r in points], marker,
                    color=color, markerfacecolor="white", linestyle="none", markersize=3)
        metrics.extend(series)
    for ax, ylabel in zip(axes, ("Mean latency (CU)", "Goodput (bit/CU)")):
        ax.set(xlabel=r"Blocklength parameter $k$ (CU)", ylabel=ylabel)
        ax.grid(True, alpha=0.25)
    axes[0].legend(loc="upper left")
    ex.write("fig7_latency_goodput", metrics, fig)

    comparison = []
    for label, link in (("unit_mean", base), ("distance_D1", Link()),
                        ("distance_D10", Link(distance=10.0))):
        for t in (1, 10):
            for snr in (10, 15, 20):
                comparison.append({"series": label, **ex.evaluate(replace(link, antennas=t), snr, "fdf", False)})
        for k in (100, 450, 900):
            comparison.append({"series": label, **ex.evaluate(replace(link, relays=4, blocklength=k), 20, "sdf", False)})
    ex.write("normalization", comparison)


def optimization(ex):
    summary = []
    for strategy, filename in (("power", "fig8_power"), ("location", "fig9_location")):
        fig, ax = chart(SNR_LABEL, (1e-7, 1.1))
        rows = []
        for (t, n, m), color, marker in zip(((1, 2, 2), (2, 3, 4)), COLORS, MARKERS):
            base = Link(antennas=t, relays=n, branches=m)
            baseline = replace(base, **{strategy: 0.5})
            choices = (("equal", lambda snr: baseline, "--"),
                       ("optimized", lambda snr: optimized(base, snr, strategy), "-"))
            thresholds = []
            for method, link_at, linestyle in choices:
                series = [{"series": method, **ex.evaluate(link_at(snr), snr, "fdf", snr % 7 == 0)}
                          for snr in range(-5, 36)]
                rows.extend(series)
                curve(ax, series, "snr_db", color, f"({t},{n},{m}) {method}", marker, linestyle)
                # Use SDF for an unambiguous crossing of the rare-error target.
                snr_target = brentq(lambda snr: combine(*hop_errors(link_at(snr), snr)) - 1e-5, 5, 50)
                thresholds.append(snr_target)
            equal, opt = thresholds
            best = optimized(base, opt, strategy)
            summary.append({"strategy": strategy, "T": t, "N": n, "M": m,
                            "equal_snr_db": equal, "optimized_snr_db": opt, "gain_db": equal - opt,
                            "optimized_fraction": getattr(best, strategy)})
        ax.legend(loc="lower left")
        ex.write(filename, rows, fig)
    ex.write("target_snr", summary)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trials", type=int, default=1_000_000, help="packets per marked scenario")
    parser.add_argument("--seed", type=int, default=20261204)
    parser.add_argument("--output", type=Path, default=ROOT / "results")
    args = parser.parse_args()
    if args.trials < 1 or args.seed < 0:
        parser.error("use a positive trial count and a nonnegative seed")
    plt.rcParams.update({"font.family": "serif", "font.size": 8, "axes.labelsize": 8,
                         "legend.fontsize": 6.2, "legend.framealpha": 0.95,
                         "mathtext.fontset": "dejavuserif", "pdf.fonttype": 42,
                         "lines.linewidth": 1.05})
    ex = Experiments(args.output, args.trials, args.seed)
    benchmark(ex)
    optimization(ex)


if __name__ == "__main__":
    main()
