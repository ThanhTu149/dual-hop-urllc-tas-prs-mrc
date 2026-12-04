"""Bộ kiểm thử tự động xác thực mô hình toán học, các phần mở rộng
và toàn bộ dữ liệu CSV / hình vector PDF đã xuất bản.

Chạy từ thư mục gốc:
    python -m src.verify
"""

import csv
from dataclasses import replace
from math import exp, factorial

import numpy as np
from scipy.integrate import quad
from scipy.optimize import brentq, minimize_scalar

from src.experiments import ROOT
from src.urllc import (
    Link,
    asymptotic,
    combine,
    hop_errors,
    hop_errors_closed_form,
    newton_raphson_joint,
    newton_raphson_location,
    newton_raphson_power,
    normal_error,
    optimized,
)


def direct_density_average(link: Link, snr_db: float) -> list[float]:
    """Tích phân trực tiếp theo hàm mật độ PDF (độc lập với tích phân từng phần)."""
    mu1, mu2 = link.means(snr_db)
    p, m = link.order, link.branches

    def first(x: float) -> float:
        return p * (-np.expm1(-x / mu1)) ** (p - 1) * exp(-x / mu1) / mu1

    def second(x: float) -> float:
        return (x / mu2) ** (m - 1) * exp(-x / mu2) / (mu2 * factorial(m - 1))

    upper = np.expm1(link.rate * np.log(2.0) + 14.0 / np.sqrt(link.blocklength))
    return [
        quad(
            lambda x: normal_error(x, link.rate, link.blocklength) * density(x),
            0.0, upper, epsabs=1e-22, epsrel=1e-10,
        )[0]
        for density in (first, second)
    ]


def check_model() -> None:
    """Kiểm chứng tích phân chuẩn, công thức đóng Eqs. (11)-(12), bậc phân tập và dịch 30 dB."""
    for link in (
        Link(),
        Link(relays=4, blocklength=100),
        Link(relays=4, blocklength=1024),
        Link(antennas=1, relays=1, branches=1),
        Link(branches=6),
    ):
        for snr_db in (0, 15, 30, 40):
            reference = direct_density_average(link, snr_db)
            np.testing.assert_allclose(hop_errors(link, snr_db), reference, rtol=1e-8, atol=1e-20)
            np.testing.assert_allclose(hop_errors(link, snr_db, nodes=256), reference, rtol=1e-8, atol=1e-20)
            # Tính bất biến dịch trục 30 dB khi tăng D từ 1 lên 10 với eta = 3
            np.testing.assert_allclose(
                hop_errors(link, snr_db),
                hop_errors(replace(link, distance=10.0), snr_db + 30.0),
                rtol=1e-13,
            )

        # Kiểm chứng công thức giải tích đóng Eqs. (11)-(12) khớp cầu phương tuyến tính hóa.
        # Tổng đan dấu ở Eq. (11) có nhiễu làm tròn float64 bậc ~ 2^p * eps_mach (~1e-13 với p=8).
        for snr_db in (0, 5, 10):
            np.testing.assert_allclose(
                hop_errors_closed_form(link, snr_db),
                hop_errors(link, snr_db, "linear"),
                rtol=1e-9, atol=1e-12,
            )

        # Kiểm chứng bậc phân tập min(TN, M) ở đuôi SNR cao
        low = combine(*hop_errors(link, 65, "linear"))
        high = combine(*hop_errors(link, 75, "linear"))
        np.testing.assert_allclose(np.log10(low / high), min(link.order, link.branches), atol=0.015)
        np.testing.assert_allclose(high, asymptotic(link, 75), rtol=0.003, atol=0)

    # Kiểm chứng chênh lệch SDF - FDF_XOR = eps_1 * eps_2
    for first, second in ((0.2, 0.4), (0.999, 0.998), (1e-4, 1e-5)):
        np.testing.assert_allclose(combine(first, second) - combine(first, second, "fdf"), first * second)

    # Kiểm chứng ngưỡng chiều dài khối tối thiểu tại 20 dB cho BLER < 10^-5
    latency_link = Link(relays=4, distance=10.0, pathloss=0.0, blocklength=456)
    assert combine(*hop_errors(latency_link, 20)) > 1e-5
    assert combine(*hop_errors(replace(latency_link, blocklength=457), 20)) < 1e-5


def check_extensions_math() -> None:
    """Kiểm chứng toán học của 3 mở rộng: SC, CSI lỗi thời và tối ưu đồng thời PA-RL."""
    base = Link(antennas=2, relays=4, branches=3, distance=10.0, pathloss=0.0)

    # 1. Bộ thu SC tại đích giữ nguyên bậc phân tập M nhưng chịu tổn hao (10/M)*log10(M!) dB
    for m_val in (2, 4):
        l_mrc = replace(base, branches=m_val, receiver="mrc")
        l_sc = replace(base, branches=m_val, receiver="sc")
        snr_mrc = brentq(lambda s: combine(*hop_errors(l_mrc, s)) - 1e-7, 0, 50)
        snr_sc = brentq(lambda s: combine(*hop_errors(l_sc, s)) - 1e-7, 0, 50)
        theory_gap = (10.0 / m_val) * np.log10(factorial(m_val))
        np.testing.assert_allclose(snr_sc - snr_mrc, theory_gap, atol=0.15)

    # 2. CSI lỗi thời: rho < 1 làm sụp đổ bậc phân tập từ min(TN, M) xuống đúng 1 ở vùng SNR cao
    for rho_val in (0.95, 0.5, 0.0):
        l_out = replace(base, rho=rho_val)
        b55 = combine(*hop_errors(l_out, 55.0))
        b65 = combine(*hop_errors(l_out, 65.0))
        np.testing.assert_allclose(np.log10(b55 / b65), 1.0, atol=0.01)
        np.testing.assert_allclose(b65, asymptotic(l_out, 65.0, "integral"), rtol=0.01)

    # 3. Tối ưu đồng thời PA-RL: nghiệm phi* = s* luôn vượt trội hoặc bằng mọi tối ưu rời
    for link in (Link(antennas=1, relays=2, branches=2), Link(antennas=2, relays=3, branches=4)):
        for snr_db in (10.0, 20.0):
            s_opt, iters = newton_raphson_joint(link, snr_db)
            assert 0.0 < s_opt < 1.0 and iters < 25
            j_joint = asymptotic(replace(link, power=s_opt, location=s_opt), snr_db, "midpoint")
            # So với lưới 2D trên (0.05, 0.95)^2 để khẳng định cực tiểu toàn cục
            grid = np.linspace(0.05, 0.95, 37)
            for phi in grid:
                for s in grid:
                    j_val = asymptotic(replace(link, power=float(phi), location=float(s)), snr_db, "midpoint")
                    assert j_joint <= j_val * (1.0 + 1e-10)


def check_optimization() -> None:
    """Kiểm chứng thuật toán Newton-Raphson PA/RL (Algorithms 1-2) và trường hợp đặc biệt TN=M."""
    for link in (Link(antennas=1, relays=2, branches=2), Link(antennas=2, relays=3, branches=4)):
        for snr_db in (5, 15, 30):
            for strategy in ("power", "location"):
                def objective(fraction: float) -> float:
                    return asymptotic(replace(link, **{strategy: fraction}), snr_db, "midpoint")

                if strategy == "power":
                    solution, iters = newton_raphson_power(link, snr_db)
                else:
                    solution, iters = newton_raphson_location(link, snr_db)
                assert iters < 25
                reference = minimize_scalar(
                    objective, bounds=(1e-8, 1.0 - 1e-8), method="bounded", options={"xatol": 1e-11},
                )
                assert reference.success
                np.testing.assert_allclose(solution, reference.x, atol=1e-7)
                assert objective(solution) < objective(0.5)

                # Kiểm chứng nghiệm đóng Remark 3 & Remark 4 khi TN = M
                if link.order == link.branches:
                    p = link.order
                    if strategy == "power":
                        ratio = (
                            (link.location / (1.0 - link.location)) ** (link.pathloss * p)
                            * factorial(p)
                        ) ** (1.0 / (p + 1.0))
                    else:
                        ratio = (
                            (link.power / (1.0 - link.power)) ** p / factorial(p)
                        ) ** (1.0 / (link.pathloss * p - 1.0))
                    np.testing.assert_allclose(solution, ratio / (1.0 + ratio), rtol=1e-12)

        # Kiểm chứng chênh lệch giữa tối ưu theo mục tiêu tiệm cận và tối ưu trực tiếp SDF < 0.012 dB
        for strategy in ("power", "location"):
            def bler(snr_db: float, fraction: float) -> float:
                return combine(*hop_errors(replace(link, **{strategy: fraction}), snr_db))

            def minimum_bler(snr_db: float) -> float:
                res = minimize_scalar(lambda f: bler(snr_db, f), bounds=(0.001, 0.999), method="bounded")
                assert res.success
                return res.fun

            target = 1e-5
            direct_snr = brentq(lambda s: minimum_bler(s) - target, 5, 50)
            midpoint_snr = brentq(
                lambda s: combine(*hop_errors(optimized(link, s, strategy), s)) - target, 5, 50,
            )
            assert 0.0 <= midpoint_snr - direct_snr < 0.012


def check_outputs() -> None:
    """Kiểm tra đầy đủ 11 hình PDF, dữ liệu CSV và tỷ lệ bao phủ khoảng Wilson 95%."""
    fig_numbers = (2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12)
    covered = 0
    comparisons = 0
    for number in fig_numbers:
        matches = list((ROOT / "results" / "data").glob(f"fig{number}_*.csv"))
        assert len(matches) == 1, f"Thiếu hoặc trùng CSV cho Hình {number}: {matches}"
        data_file = matches[0]
        fig_file = ROOT / "results" / "figures" / f"{data_file.stem}.pdf"
        assert fig_file.exists() and fig_file.stat().st_size > 0, f"Thiếu hình {fig_file}"
        with data_file.open(encoding="utf-8", newline="") as stream:
            rows = list(csv.DictReader(stream))
        assert len(rows) > 0, f"CSV rỗng: {data_file}"
        for row in rows:
            if "mc_trials" not in row or not row["mc_trials"]:
                continue
            if number == 7 and float(row["alpha"]) != 0.5:
                continue
            reference = float(row["normal_bler"])
            trials, errors = int(row["mc_trials"]), int(row["mc_errors"])
            lower, upper = float(row["mc_low95"]), float(row["mc_high95"])
            assert 0 <= errors <= trials
            np.testing.assert_allclose(errors / trials, float(row["mc_bler"]), rtol=0, atol=0)
            assert -1e-15 <= lower <= errors / trials + 1e-15 <= upper + 1e-15
            if trials * min(reference, 1.0 - reference) >= 10:
                comparisons += 1
                covered += lower <= reference <= upper
    assert comparisons >= 120 and covered / comparisons >= 0.88, (covered, comparisons)
    print(f"Đạt: Đủ 11 hình PDF & CSV; {covered}/{comparisons} ({100*covered/comparisons:.1f}%) điểm MC nằm trong khoảng Wilson 95%.")


if __name__ == "__main__":
    check_model()
    check_extensions_math()
    check_optimization()
    check_outputs()
    print("Đạt: Tích phân mật độ, Eqs. (11)-(12), dốc đuôi, dịch 30 dB, Newton-Raphson và 3 mở rộng.")
