"""Check the numeric model and the full published experiment outputs."""

import csv
from dataclasses import replace
from math import exp, factorial

import numpy as np
from scipy.integrate import quad
from scipy.optimize import brentq, minimize_scalar

from src.experiments import ROOT
from src.urllc import Link, asymptotic, combine, hop_errors, normal_error, optimized


def direct_density_average(link, snr_db):
    """Independent adaptive integration over the two probability densities."""
    mu1, mu2 = link.means(snr_db)
    p, m = link.order, link.branches

    def first(x):
        return p * (-np.expm1(-x / mu1)) ** (p - 1) * exp(-x / mu1) / mu1

    def second(x):
        return (x / mu2) ** (m - 1) * exp(-x / mu2) / (mu2 * factorial(m - 1))

    upper = np.expm1(link.rate * np.log(2) + 14 / np.sqrt(link.blocklength))
    return [quad(lambda x: normal_error(x, link.rate, link.blocklength) * density(x),
                 0, upper, epsabs=1e-22, epsrel=1e-10)[0] for density in (first, second)]


def check_model():
    for link in (Link(), Link(relays=4, blocklength=100), Link(relays=4, blocklength=1024),
                 Link(antennas=1, relays=1, branches=1), Link(branches=6)):
        for snr_db in (0, 15, 30, 40):
            reference = direct_density_average(link, snr_db)
            np.testing.assert_allclose(hop_errors(link, snr_db), reference, rtol=1e-8, atol=1e-20)
            np.testing.assert_allclose(hop_errors(link, snr_db, nodes=256), reference, rtol=1e-8, atol=1e-20)
            np.testing.assert_allclose(hop_errors(link, snr_db),
                                       hop_errors(replace(link, distance=10), snr_db + 30), rtol=1e-13)

        low = combine(*hop_errors(link, 65, "linear"))
        high = combine(*hop_errors(link, 75, "linear"))
        np.testing.assert_allclose(np.log10(low / high), min(link.order, link.branches), atol=0.015)
        np.testing.assert_allclose(high, asymptotic(link, 75), rtol=0.003, atol=0)

    for first, second in ((0.2, 0.4), (0.999, 0.998), (1e-4, 1e-5)):
        np.testing.assert_allclose(combine(first, second) - combine(first, second, "fdf"), first * second)

    latency_link = Link(relays=4, distance=10, pathloss=0, blocklength=456)
    assert combine(*hop_errors(latency_link, 20)) > 1e-5
    assert combine(*hop_errors(replace(latency_link, blocklength=457), 20)) < 1e-5


def check_optimization():
    for link in (Link(antennas=1, relays=2, branches=2), Link(relays=3, branches=4)):
        for snr_db in (5, 15, 30):
            for strategy in ("power", "location"):
                def objective(fraction):
                    return asymptotic(replace(link, **{strategy: fraction}), snr_db, "midpoint")

                solution = getattr(optimized(link, snr_db, strategy), strategy)
                reference = minimize_scalar(objective, bounds=(1e-8, 1 - 1e-8), method="bounded",
                                            options={"xatol": 1e-11})
                assert reference.success
                np.testing.assert_allclose(solution, reference.x, atol=1e-7)
                assert objective(solution) < objective(0.5)

                if link.order == link.branches:
                    p = link.order
                    if strategy == "power":
                        ratio = ((link.location / (1 - link.location)) ** (link.pathloss * p)
                                 * factorial(p)) ** (1 / (p + 1))
                    else:
                        ratio = ((link.power / (1 - link.power)) ** p
                                 / factorial(p)) ** (1 / (link.pathloss * p - 1))
                    np.testing.assert_allclose(solution, ratio / (1 + ratio), rtol=1e-12)

        for strategy in ("power", "location"):
            def bler(snr_db, fraction):
                return combine(*hop_errors(replace(link, **{strategy: fraction}), snr_db))

            def minimum_bler(snr_db):
                result = minimize_scalar(lambda fraction: bler(snr_db, fraction),
                                         bounds=(0.001, 0.999), method="bounded")
                assert result.success
                return result.fun

            target = 1e-5
            direct_snr = brentq(lambda snr: minimum_bler(snr) - target, 5, 50)
            midpoint_snr = brentq(lambda snr: combine(*hop_errors(optimized(link, snr, strategy), snr)) - target,
                                  5, 50)
            assert 0 <= midpoint_snr - direct_snr < 0.012


def check_outputs():
    counts = {2: 186, 3: 30, 4: 108, 5: 99, 6: 69, 7: 57, 8: 164, 9: 164}
    covered = 0
    comparisons = 0
    for number, expected in counts.items():
        data_file, = (ROOT / "results" / "data").glob(f"fig{number}_*.csv")
        assert (ROOT / "results" / "figures" / f"{data_file.stem}.pdf").stat().st_size > 0
        with data_file.open(encoding="utf-8", newline="") as stream:
            rows = list(csv.DictReader(stream))
        assert len(rows) == expected, (number, len(rows), expected)
        for row in rows:
            reference = float(row["normal_bler"])
            assert 0 <= reference <= 1
            if not row["mc_trials"] or (number == 7 and float(row["alpha"]) != 0.5):
                continue
            trials, errors = int(row["mc_trials"]), int(row["mc_errors"])
            lower, upper = float(row["mc_low95"]), float(row["mc_high95"])
            assert 0 <= errors <= trials
            np.testing.assert_allclose(errors / trials, float(row["mc_bler"]), rtol=0, atol=0)
            assert -1e-15 <= lower <= errors / trials + 1e-15 <= upper + 1e-15
            if trials * min(reference, 1 - reference) >= 10:
                comparisons += 1
                covered += lower <= reference <= upper
    assert comparisons >= 100 and covered / comparisons >= 0.85, (covered, comparisons)
    print(f"Pass: PDF/CSV completeness; {covered}/{comparisons} eligible MC points covered at 95%.")


if __name__ == "__main__":
    check_model()
    check_optimization()
    check_outputs()
    print("Pass: density integration, tail slope, distance shift, and optimization.")
