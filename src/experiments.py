"""Tái lập toàn bộ 8 hình gốc (Fig. 2-9) của bài báo JCN 2022 và 3 thí nghiệm
mở rộng mới (Hình 10-12), đồng thời xuất bảng dữ liệu CSV và đồ thị vector PDF.

Cấu trúc tệp (đọc theo thứ tự chạy):
    1. Lớp Experiments  : điều phối một điểm tính (giải tích + Monte Carlo) và ghi CSV/PDF.
    2. chart/curve/subset: tiện ích vẽ đồ thị bán log và lọc dữ liệu.
    3. benchmark()      : Fig. 2-7 (giao thức, T, (N,M), k, tiệm cận, độ trễ/Goodput).
    4. optimization()   : Fig. 8-9 (tối ưu công suất PA và vị trí relay RL).
    5. extensions()     : 3 mở rộng mới (Hình 10, 11, 12).
    6. main()           : đọc tham số dòng lệnh, cấu hình phông chữ rồi gọi 3 hàm trên.

Chạy từ thư mục gốc dự án:
    python -m src.experiments
Hoặc chạy nhanh để kiểm tra cấu trúc:
    python -m src.experiments --trials 20000 --output demo
"""

import argparse
import csv
from dataclasses import replace
from itertools import count
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm
from matplotlib.lines import Line2D
from mpl_toolkits.axes_grid1.inset_locator import inset_axes, mark_inset
import numpy as np
from scipy.optimize import brentq

from src.urllc import (
    Link,
    asymptotic,
    cdfs,
    combine,
    hop_errors,
    monte_carlo,
    newton_raphson_joint,
    newton_raphson_location,
    newton_raphson_power,
    optimized,
)


# Thư mục gốc dự án (cha của src/), dùng làm nơi lưu mặc định results/.
ROOT = Path(__file__).resolve().parents[1]
# Bảng màu thân thiện người mù màu (Okabe-Ito) và ký hiệu điểm Monte Carlo tương ứng.
COLORS = ("#0072B2", "#C44E00", "#007F5F", "#7A3E9D", "#333333")
MARKERS = ("o", "s", "^", "D", "v")
# Nhãn trục dùng chung cho mọi hình để thống nhất thuật ngữ tiếng Việt.
SNR_LABEL = r"SNR phát tổng $\bar{\gamma}$ (dB)"
BLER_LABEL = "Tỷ lệ lỗi khối đầu cuối (BLER)"


class Experiments:
    """Bộ điều phối chạy giải tích, mô phỏng Monte Carlo và lưu CSV/PDF."""

    def __init__(self, output: Path, trials: int, seed: int, adaptive: bool = True):
        """Tạo thư mục kết quả và lưu cấu hình mô phỏng.

        output   : thư mục gốc, bên trong tạo data/ (CSV) và figures/ (PDF).
        trials   : số gói cơ sở cho mỗi điểm Monte Carlo (mặc định 10^6).
        seed     : hạt giống đầu tiên; mỗi điểm MC lấy một seed kế tiếp.
        adaptive : bật dừng thích nghi ở vùng BLER nhỏ.
        """
        self.data = output / "data"
        self.figures = output / "figures"
        self.data.mkdir(parents=True, exist_ok=True)
        self.figures.mkdir(parents=True, exist_ok=True)
        self.trials = trials
        self.adaptive = adaptive
        # Bộ đếm seed tăng dần 20261204, 20261205, ... -> mỗi điểm MC có seed riêng,
        # chạy lại cùng thứ tự sẽ ra đúng cùng kết quả (tái lập hoàn toàn).
        self.seeds = count(seed)

    def evaluate(self, link: Link, snr: float, protocol: str, simulate: bool) -> dict:
        """Tính đồng thời các mức BLER giải tích và (tùy chọn) ước lượng Monte Carlo."""
        # BLER từng chặng theo xấp xỉ chuẩn Polyanskiy (cầu phương Gauss-Legendre của Eq. 7)
        first, second = hop_errors(link, snr)
        # Ghép hai chặng theo giao thức: SDF = e1 + (1-e1)e2, FDF (XOR) = e1(1-e2) + (1-e1)e2
        normal_bler = combine(first, second, protocol)
        # Một hàng CSV: tham số cấu hình + các mức BLER giải tích để so sánh trên cùng điểm
        row = {
            "T": link.antennas, "N": link.relays, "M": link.branches,
            "bits": link.bits, "k": link.blocklength, "D": link.distance,
            "d1_over_D": link.location, "power_fraction": link.power,
            "eta": link.pathloss, "rho": link.rho, "receiver": link.receiver,
            "snr_db": snr, "protocol": protocol,
            "normal_first": first, "normal_second": second,
            "normal_bler": normal_bler,
            # Tuyến tính hóa Makki -> công thức đóng Eqs. (11)-(12)
            "linear_bler": combine(*hop_errors(link, snr, "linear"), protocol),
            # Tiệm cận cách 1 (tích phân mômen A_j) và cách 2 (trung điểm Riemann, A_j ~ theta^j)
            "asym_integral": asymptotic(link, snr),
            "asym_midpoint": asymptotic(link, snr, "midpoint"),
        }
        if simulate:
            # Ở vùng đuôi BLER nhỏ (từ 2e-6 đến 1e-4), tự động tăng mẫu thích nghi
            # tới khi gặp ít nhất 40 lỗi (tối đa 10 lần trials) để chấm MC bám khít đường cong.
            min_err = 0
            max_samp = self.trials
            if self.adaptive and 2e-6 <= normal_bler <= 1e-4:
                min_err = 40
                max_samp = min(10 * self.trials, 12_000_000)
            row.update(
                monte_carlo(
                    link, snr, self.trials, next(self.seeds),
                    protocol=protocol, min_errors=min_err, max_samples=max_samp,
                )
            )
        return row

    def grid(self, links, values, parameter: str, protocol: str = "fdf", step: int = 2) -> list[dict]:
        """Quét một tham số trên danh sách cấu hình và lấy mẫu MC cách đều theo bước step."""
        rows = []
        # links là danh sách (nhãn đường cong, cấu hình Link gốc, SNR cố định)
        for label, link, snr in links:
            for index, value in enumerate(values):
                cur_link = link
                cur_snr = snr
                if parameter == "snr_db":
                    # Quét theo trục SNR: giữ nguyên Link, chỉ đổi SNR
                    cur_snr = value
                else:
                    # Quét theo tham số khác (T, k, ...): tạo bản sao Link với giá trị mới
                    cur_link = replace(link, **{parameter: value})
                rows.append({
                    "series": label,
                    # Chỉ chạy Monte Carlo ở mỗi `step` điểm để tiết kiệm thời gian;
                    # đường giải tích vẫn được tính trên toàn bộ lưới
                    **self.evaluate(cur_link, cur_snr, protocol, index % step == 0),
                })
        return rows

    def write(self, name: str, rows: list[dict], fig=None) -> None:
        """Ghi bảng dữ liệu ra CSV (UTF-8) và lưu đồ thị vector PDF (nếu có)."""
        # Hợp nhất tên cột của mọi hàng (giữ thứ tự xuất hiện) vì có hàng có cột MC, có hàng không
        keys = list(dict.fromkeys(key for row in rows for key in row))
        with (self.data / f"{name}.csv").open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, keys)
            writer.writeheader()
            writer.writerows(rows)
        if fig is not None:
            fig.savefig(self.figures / f"{name}.pdf")
            plt.close(fig)


def chart(xlabel: str, ylim=(1e-6, 1.0), figsize=(3.48, 2.38)):
    """Khởi tạo khung đồ thị bán log chuẩn cột đơn IEEE."""
    fig, ax = plt.subplots(figsize=figsize, layout="constrained")
    ax.set(xlabel=xlabel, ylabel=BLER_LABEL, yscale="log", ylim=ylim)
    ax.grid(True, which="major", alpha=0.28)
    ax.grid(True, which="minor", alpha=0.10)
    return fig, ax


def curve(ax, rows, x: str, color: str, label: str, marker: str,
          style: str = "-", method: str = "normal_bler"):
    """Vẽ đường giải tích và chồng ký hiệu rỗng Monte Carlo lên trục ax."""
    # Đường liền/đứt: giá trị giải tích (mặc định cột normal_bler)
    ax.plot([r[x] for r in rows], [r[method] for r in rows], style, color=color, label=label)
    # Ký hiệu rỗng: chỉ vẽ các điểm MC có ít nhất 1 lỗi (điểm 0 lỗi không biểu diễn được trên trục log,
    # nhưng vẫn được lưu đầy đủ trong CSV)
    points = [r for r in rows if r.get("mc_errors", 0)]
    if points:
        ax.plot(
            [r[x] for r in points], [r["mc_bler"] for r in points],
            marker, color=color, markerfacecolor="white",
            linestyle="none", markersize=3.2, markeredgewidth=0.75,
        )


def subset(rows: list[dict], label: str) -> list[dict]:
    """Lọc các bản ghi thuộc cùng một chuỗi series."""
    return [row for row in rows if row["series"] == label]


def benchmark(ex: Experiments) -> None:
    """Tái lập 6 kịch bản đánh giá hiệu năng (Hình 2-7) và bảng chuẩn hóa khoảng cách."""
    # Các đường cong Mục V-A trong [3] tương ứng độ lợi trung bình đơn vị trên hai chặng
    # (đặt pathloss=0.0). Bảng normalization.csv đối chiếu song song với D=1 và D=10 (eta=3).
    base = Link(distance=10.0, pathloss=0.0)

    # --- Hình 2: So sánh giao thức SDF và FDF (XOR) với T = 1, 2, 3 ---
    snrs = list(range(0, 31))  # lưới SNR 0..30 dB, bước 1 dB
    rows = []
    fig, ax = chart(SNR_LABEL, (1e-5, 1.15))
    series_cache = []  # giữ lại dữ liệu để vẽ lại trong ô phóng to
    for t, color, marker in zip((1, 2, 3), COLORS, MARKERS):
        link = replace(base, antennas=t)
        # Mỗi T vẽ 2 đường: SDF (nét liền) và FDF-XOR (nét đứt); MC mỗi 6 dB
        for protocol, style in (("sdf", "-"), ("fdf", "--")):
            label = f"T={t}, {protocol.upper()}"
            series = ex.grid([(label, link, 0)], snrs, "snr_db", protocol, step=6)
            curve(ax, series, "snr_db", color, label, marker, style)
            rows.extend(series)
            series_cache.append((series, color, style))
    ax.legend(ncol=2, loc="lower left")
    # Thêm ô phóng to tại 10-14 dB để quan sát rõ vùng hội tụ giữa SDF và FDF như bài gốc
    axins = inset_axes(ax, width="34%", height="34%", loc="upper right", borderpad=0.8)
    for series, color, style in series_cache:
        axins.plot([r["snr_db"] for r in series], [r["normal_bler"] for r in series],
                   style, color=color, linewidth=0.95)
    axins.set(xlim=(10, 14), ylim=(2e-2, 2.5e-1), yscale="log")
    axins.tick_params(labelsize=6)
    axins.grid(True, alpha=0.25)
    mark_inset(ax, axins, loc1=2, loc2=4, fc="none", ec="0.45", lw=0.6, ls=":")
    ex.write("fig2_protocols", rows, fig)

    # --- Hình 3 (ảnh hưởng T) và Hình 5 (ảnh hưởng k) ---
    # Hai hình dùng chung khung: 3 đường ứng với SNR = 10, 15, 20 dB, chỉ khác tham số quét
    snrs_sel = (10, 15, 20)
    links = [(f"{snr} dB", base, snr) for snr in snrs_sel]
    for filename, parameter, column, values, label, ylim in (
        ("fig3_source_antennas", "antennas", "T", range(1, 11), r"Số anten phát $T$", (1e-5, 1.0)),
        ("fig5_blocklength", "blocklength", "k", range(100, 901, 25), r"Chiều dài khối $k$ (CU)", (1e-7, 1.1)),
    ):
        # Fig. 3 giữ (N,M)=(2,3) mặc định; Fig. 5 dùng (T,N,M)=(2,4,3) nên đặt relays=4
        scenarios = (
            links if parameter == "antennas"
            else [(name, replace(link, relays=4), snr) for name, link, snr in links]
        )
        rows = ex.grid(scenarios, values, parameter, step=1 if parameter == "antennas" else 4)
        fig, ax = chart(label, ylim)
        for (name, _, _), color, marker in zip(links, COLORS, MARKERS):
            curve(ax, subset(rows, name), column, color, name, marker)
        ax.legend(loc="upper right")
        ex.write(filename, rows, fig)

    # --- Hình 4: Bản đồ nhiệt BLER theo (N, M) tại 5, 10, 15 dB (ghi giá trị ở các ô mốc) ---
    fig, axes = plt.subplots(1, 3, figsize=(7.05, 2.30), sharex=True, sharey=True, layout="constrained")
    rows = []
    annotated_cells = {(1, 1), (6, 1), (1, 6), (3, 3), (6, 6)}
    for snr, ax in zip((5, 10, 15), axes):
        grid = np.zeros((6, 6))  # hàng = M (anten thu), cột = N (số relay)
        for n in range(1, 7):
            for m in range(1, 7):
                link = replace(base, relays=n, branches=m)
                # Chạy MC tại 9 ô (N, M thuộc {1,3,6}) để kiểm chứng bản đồ nhiệt
                row = ex.evaluate(link, snr, "fdf", n in (1, 3, 6) and m in (1, 3, 6))
                grid[m - 1, n - 1] = row["normal_bler"]
                rows.append({"series": f"{snr} dB", **row})
        raster = ax.imshow(
            grid, origin="lower", extent=(0.5, 6.5, 0.5, 6.5),
            interpolation="nearest", cmap="viridis_r", norm=LogNorm(1e-6, 1.0),
        )
        # In giá trị định lượng lên 5 ô mốc giúp đọc rõ biến thiên ở 5 dB và 10 dB
        for (n, m) in annotated_cells:
            val = grid[m - 1, n - 1]
            txt = f"{val:.2f}" if val >= 0.01 else f"{val:.1e}".replace("e-0", "e-")
            txt_color = "white" if val > 1.5e-3 else "black"
            ax.text(n, m, txt, ha="center", va="center", fontsize=5.6, color=txt_color, fontweight="bold")
        ax.set(title=f"SNR = {snr} dB", xlabel=r"Số relay $N$", xticks=range(1, 7), yticks=range(1, 7))
        ax.set_xticks(np.arange(0.5, 6.5, 1), minor=True)
        ax.set_yticks(np.arange(0.5, 6.5, 1), minor=True)
        ax.grid(which="minor", alpha=0.25, color="white")
    axes[0].set_ylabel(r"Số anten thu $M$")
    fig.colorbar(raster, ax=axes, label=BLER_LABEL, pad=0.02)
    ex.write("fig4_relay_receive_grid", rows, fig)

    # --- Hình 6: Đối chiếu Tuyến tính hóa, Xấp xỉ chuẩn, Tiệm cận và Monte Carlo ---
    # Lưới SNR 0..18 dB để vẽ, thêm 25..40 dB để đo độ dốc tiệm cận (bậc phân tập) ghi vào CSV
    links = [(f"$k={k}$ CU", replace(base, relays=4, blocklength=k), 0) for k in (256, 512, 1024)]
    rows = ex.grid(links, list(range(19)) + [25, 30, 35, 40], "snr_db", step=3)
    fig, ax = chart(SNR_LABEL, (1e-6, 2.2))
    for (name, _, _), color, marker in zip(links, COLORS, MARKERS):
        series = subset(rows, name)
        # Nét liền + MC: tuyến tính hóa (11)-(12); chấm: xấp xỉ chuẩn (7); gạch: tiệm cận tích phân
        curve(ax, series, "snr_db", color, name, marker, method="linear_bler")
        ax.plot([r["snr_db"] for r in series], [r["normal_bler"] for r in series], ":", color=color)
        ax.plot([r["snr_db"] for r in series], [r["asym_integral"] for r in series], "--", color=color)
    ax.set_xlim(0, 18)
    leg_k = ax.legend(loc="lower left", title="Độ dài khối", title_fontsize=6.2)
    ax.add_artist(leg_k)
    # Chú giải phụ giải thích kiểu nét ngay trên hình
    style_handles = [
        Line2D([0], [0], color="0.25", lw=1.05, ls="-", label="Tuyến tính hóa (Eq. 11–12)"),
        Line2D([0], [0], color="0.25", lw=1.05, ls=":", label="Xấp xỉ chuẩn (Eq. 7)"),
        Line2D([0], [0], color="0.25", lw=1.05, ls="--", label="Tiệm cận tích phân"),
        Line2D([0], [0], color="0.25", marker="o", mfc="white", ls="none", ms=3.0, label="Mô phỏng MC"),
    ]
    ax.legend(handles=style_handles, loc="upper right", fontsize=5.3, borderpad=0.35, handlelength=1.8)
    ex.write("fig6_asymptotics", rows, fig)

    # --- Hình 7: Độ trễ trung bình và Thông lượng hữu ích theo k (có nhãn (a), (b)) ---
    rows = ex.grid(
        [("SDF", replace(base, relays=4), 20)],
        sorted(set(range(100, 1001, 50))), "blocklength", "sdf", step=2,
    )
    fig, axes = plt.subplots(1, 2, figsize=(7.05, 2.38), layout="constrained")
    metrics = []
    # BLER chỉ cần tính một lần theo k; độ trễ và Goodput được suy ra cho từng hệ số giải mã alpha
    for alpha, color, marker in zip((0.5, 1.5, 2.5), COLORS, MARKERS):
        series = []
        for row in rows:
            k = row["k"]
            # Độ trễ kỳ vọng SDF: tau = (1+alpha) k (2 - e1)  [chặng 2 chỉ diễn ra khi relay giải đúng]
            latency = (1.0 + alpha) * k * (2.0 - row["normal_first"])
            # Goodput: g = beta (1 - BLER_SDF) / tau  (bit hữu ích trên mỗi CU)
            record = {
                **row, "alpha": alpha, "latency_cu": latency,
                "goodput_bpcu": base.bits * (1.0 - row["normal_bler"]) / latency,
            }
            if "mc_bler" in row:
                # Cùng công thức nhưng thay BLER giải tích bằng ước lượng Monte Carlo
                mc_latency = (1.0 + alpha) * k * (2.0 - row["mc_first_bler"])
                record.update(
                    mc_latency_cu=mc_latency,
                    mc_goodput_bpcu=base.bits * (1.0 - row["mc_bler"]) / mc_latency,
                )
            series.append(record)
        for ax, metric in zip(axes, ("latency_cu", "goodput_bpcu")):
            ax.plot([r["k"] for r in series], [r[metric] for r in series],
                    color=color, label=fr"$\alpha={alpha}$")
            points = [r for r in series if "mc_" + metric in r]
            ax.plot([r["k"] for r in points], [r["mc_" + metric] for r in points],
                    marker, color=color, markerfacecolor="white", linestyle="none", markersize=3.2)
        metrics.extend(series)
    # Vẽ đường mốc dọc k = 457 CU (ngưỡng đạt BLER <= 10^-5 tại 20 dB)
    for ax in axes:
        ax.axvline(457, color="0.45", ls=":", lw=0.85)
    axes[0].text(472, 6200, r"$k=457$ (BLER$<10^{-5}$)", fontsize=6.2, color="0.30")
    axes[0].set(title=r"(a) Độ trễ kỳ vọng đầu cuối", xlabel=r"Chiều dài khối $k$ (CU)",
                ylabel="Độ trễ trung bình (CU)")
    axes[1].set(title=r"(b) Thông lượng hữu ích (Goodput)", xlabel=r"Chiều dài khối $k$ (CU)",
                ylabel="Thông lượng hữu ích (bit/CU)", ylim=(0.0, 0.82))
    for ax in axes:
        ax.grid(True, alpha=0.25)
    axes[0].legend(loc="upper left")
    axes[1].legend(loc="upper right")
    ex.write("fig7_latency_goodput", metrics, fig)

    # --- Bảng đối chiếu quy ước chuẩn hóa kênh (unit_mean vs D=1 vs D=10) ---
    # So sánh 3 quy ước: độ lợi đơn vị (dùng cho Fig. 2-7), luật d^-3 với D=1, và D=10 như ghi
    # trong Mục V-A của [3]. Kết quả cho thấy chỉ quy ước độ lợi đơn vị khớp trục SNR của bài gốc.
    comparison = []
    for label, link in (("unit_mean", base), ("distance_D1", Link()), ("distance_D10", Link(distance=10.0))):
        for t in (1, 10):
            for snr in (10, 15, 20):
                comparison.append({"series": label, **ex.evaluate(replace(link, antennas=t), snr, "fdf", False)})
        for k in (100, 450, 900):
            comparison.append({"series": label, **ex.evaluate(replace(link, relays=4, blocklength=k), 20, "sdf", False)})
    ex.write("normalization", comparison)


def optimization(ex: Experiments) -> None:
    """Tái lập Hình 8 (tối ưu công suất PA) và Hình 9 (tối ưu vị trí relay RL)."""
    summary = []
    # strategy = "power" -> tối ưu phi (Fig. 8, giữ s=0.7); "location" -> tối ưu s (Fig. 9, giữ phi=0.7)
    for strategy, filename in (("power", "fig8_power"), ("location", "fig9_location")):
        fig, ax = chart(SNR_LABEL, (1e-7, 1.15))
        rows = []
        series_map = {}
        # Hai cấu hình của bài gốc: (1,2,2) có TN = M (nghiệm đóng), (2,3,4) cần lặp Newton-Raphson
        for (t, n, m), color, marker in zip(((1, 2, 2), (2, 3, 4)), COLORS, MARKERS):
            base = Link(antennas=t, relays=n, branches=m)  # mặc định D=1, eta=3, phi=s=0.7
            # Mốc so sánh: chia đều (phi=0.5 hoặc s=0.5)
            baseline = replace(base, **{strategy: 0.5})
            # Mỗi lựa chọn là hàm snr -> Link, vì nghiệm tối ưu nói chung phụ thuộc SNR
            choices = (
                ("equal", "Mốc đều", lambda snr: baseline, "--"),
                ("optimized", "Tối ưu", lambda snr: optimized(base, snr, strategy), "-"),
            )
            thresholds = []
            for method, label_vi, link_at, linestyle in choices:
                # Lưới -5..35 dB, chạy MC mỗi 7 dB
                series = [
                    {"series": method, **ex.evaluate(link_at(snr), snr, "fdf", snr % 7 == 0)}
                    for snr in range(-5, 36)
                ]
                rows.extend(series)
                curve(ax, series, "snr_db", color, f"({t},{n},{m}) {label_vi}", marker, linestyle)
                series_map[(t, n, m, method)] = (series, color, linestyle)
                # Tìm SNR cần thiết để BLER_SDF = 10^-5 bằng phương pháp Brent trên [5, 50] dB
                snr_target = brentq(lambda snr: combine(*hop_errors(link_at(snr), snr)) - 1e-5, 5, 50)
                thresholds.append(snr_target)
            equal, opt = thresholds
            # Ghi lại nghiệm tối ưu và số bước lặp Newton-Raphson tại chính SNR mục tiêu
            if strategy == "power":
                frac, iters = newton_raphson_power(base, opt)
            else:
                frac, iters = newton_raphson_location(base, opt)
            summary.append({
                "strategy": strategy, "T": t, "N": n, "M": m,
                "equal_snr_db": equal, "optimized_snr_db": opt,
                "gain_db": equal - opt, "optimized_fraction": frac,
                "newton_iterations": iters,
            })
        ax.legend(loc="lower left")
        # Thêm ô phóng to cho Hình 9 tại vùng BLER 10^-5 của (1,2,2) để thấy rõ lợi 0.32 dB
        if strategy == "location":
            axins = inset_axes(ax, width="36%", height="34%", loc="upper right", borderpad=0.8)
            for method in ("equal", "optimized"):
                ser, col, ls = series_map[(1, 2, 2, method)]
                axins.plot([r["snr_db"] for r in ser], [r["normal_bler"] for r in ser],
                           ls, color=col, lw=1.05)
            axins.axhline(1e-5, color="0.45", ls=":", lw=0.7)
            axins.set(xlim=(23.5, 26.5), ylim=(5e-6, 2.5e-5), yscale="log")
            axins.tick_params(which="both", labelsize=5.5)
            axins.grid(True, alpha=0.25)
            mark_inset(ax, axins, loc1=2, loc2=4, fc="none", ec="0.45", lw=0.6, ls=":")
        ex.write(filename, rows, fig)
    ex.write("target_snr", summary)


def extensions(ex: Experiments) -> None:
    """Ba nghiên cứu mở rộng mới bổ sung ngoài bài báo gốc (Hình 10-12)."""
    # =========================================================================
    # MỞ RỘNG 1 (Hình 10): Tối ưu đồng thời PA-RL (phi* = s*) & Contour lồi 2D
    # =========================================================================
    fig, axes = plt.subplots(1, 2, figsize=(7.05, 2.45), layout="constrained")
    ax_left, ax_right = axes
    ext1_rows = []       # dữ liệu đường cong Hình 10(a)
    joint_summary = []   # bảng ngưỡng SNR @ 10^-5 cho 5 chiến lược

    # (a) So sánh 4 chiến lược trên cấu hình (2,3,4) với D=1, eta=3
    base_234 = Link(antennas=2, relays=3, branches=4, distance=1.0, pathloss=3.0)
    strategies = (
        ("equal_both", r"Đều ($\phi=0.5, s=0.5$)", lambda snr: replace(base_234, power=0.5, location=0.5), COLORS[4], ":", "v"),
        ("pa_only", r"Chỉ PA ($s=0.7$)", lambda snr: optimized(replace(base_234, location=0.7), snr, "power"), COLORS[1], "--", "s"),
        ("rl_only", r"Chỉ RL ($\phi=0.7$)", lambda snr: optimized(replace(base_234, power=0.7), snr, "location"), COLORS[0], "-.", "^"),
        ("joint_opt", r"Đồng thời PA–RL ($\phi^*=s^*$)", lambda snr: optimized(base_234, snr, "joint"), COLORS[2], "-", "o"),
    )
    snrs_ext = list(range(0, 15))
    for key, label, link_at, color, ls, mk in strategies:
        ser = [{"series": key, **ex.evaluate(link_at(snr), snr, "sdf", snr % 3 == 0)} for snr in snrs_ext]
        ext1_rows.extend(ser)
        curve(ax_left, ser, "snr_db", color, label, mk, ls)

    # Tổng hợp ngưỡng SNR mục tiêu 10^-5 cho cả hai cấu hình (1,2,2) và (2,3,4)
    for (t, n, m) in ((1, 2, 2), (2, 3, 4)):
        b = Link(antennas=t, relays=n, branches=m, distance=1.0, pathloss=3.0)
        # Mỗi dòng brentq giải BLER_SDF(snr) = 10^-5 cho một chiến lược:
        #   eq: (0.5,0.5) | asym: (0.7,0.7) của bài gốc | pa: chỉ tối ưu phi | rl: chỉ tối ưu s | jt: đồng thời
        eq_snr = brentq(lambda snr: combine(*hop_errors(replace(b, power=0.5, location=0.5), snr)) - 1e-5, 0, 45)
        asym_snr = brentq(lambda snr: combine(*hop_errors(replace(b, power=0.7, location=0.7), snr)) - 1e-5, 0, 45)
        pa_snr = brentq(lambda snr: combine(*hop_errors(optimized(replace(b, location=0.7), snr, "power"), snr)) - 1e-5, 0, 45)
        rl_snr = brentq(lambda snr: combine(*hop_errors(optimized(replace(b, power=0.7), snr, "location"), snr)) - 1e-5, 0, 45)
        jt_snr = brentq(lambda snr: combine(*hop_errors(optimized(b, snr, "joint"), snr)) - 1e-5, 0, 45)
        s_star, iters = newton_raphson_joint(b, jt_snr)
        joint_summary.append({
            "T": t, "N": n, "M": m,
            "asym_07_07_snr_db": asym_snr, "equal_05_05_snr_db": eq_snr,
            "pa_only_snr_db": pa_snr, "rl_only_snr_db": rl_snr,
            "joint_snr_db": jt_snr, "gain_vs_equal_db": eq_snr - jt_snr,
            "gain_vs_asym_db": asym_snr - jt_snr, "s_star_eq_phi_star": s_star,
            "newton_iterations": iters,
        })

    ax_left.set(title=r"(a) So sánh chiến lược tối ưu cho $(2,3,4)$", xlabel=SNR_LABEL,
                ylabel=BLER_LABEL, yscale="log", ylim=(1e-7, 1.0), xlim=(0, 14))
    ax_left.axhline(1e-5, color="0.45", ls=":", lw=0.75)
    ax_left.grid(True, alpha=0.25)
    ax_left.legend(loc="lower left", fontsize=6.0)

    # (b) Mặt mức hàm mục tiêu lồi chặt log10(J(phi, s)) cho (2,3,4) tại SNR = 10 dB
    grid_vals = np.linspace(0.15, 0.92, 160)
    P, S = np.meshgrid(grid_vals, grid_vals)  # P = phi (trục hoành), S = s (trục tung)
    theta = np.expm1(base_234.rate * np.log(2.0))  # ngưỡng SNR theta = 2^r - 1
    g10 = 10.0 ** (10.0 / 10.0)                    # SNR 10 dB ở thang tuyến tính
    p_ord, m_ord = base_234.order, base_234.branches  # p = TN = 6, M = 4
    # Hàm mục tiêu tiệm cận (Eq. f_obj) với D=1, eta=3:
    #   J = [theta s^3 / (phi g)]^p + (1/M!) [theta (1-s)^3 / ((1-phi) g)]^M,  M! = 4! = 24
    Z = (theta * S**3.0 / (P * g10)) ** p_ord + (theta * (1.0 - S) ** 3.0 / ((1.0 - P) * g10)) ** m_ord / 24.0
    levels = np.linspace(-6.0, -2.5, 15)
    cf = ax_right.contourf(P, S, np.log10(Z), levels=levels, cmap="viridis_r", extend="both")
    ax_right.contour(P, S, np.log10(Z), levels=levels, colors="white", linewidths=0.35, alpha=0.55)
    ax_right.plot(grid_vals, grid_vals, "--", color="#111111", lw=1.0, label=r"Đường $\phi = s$")
    # Đánh dấu nghiệm của từng chiến lược tại 10 dB để thấy cực tiểu toàn cục nằm trên đường chéo
    s_opt10, _ = newton_raphson_joint(base_234, 10.0)
    phi_pa10, _ = newton_raphson_power(replace(base_234, location=0.7), 10.0)
    s_rl10, _ = newton_raphson_location(replace(base_234, power=0.7), 10.0)
    ax_right.plot(0.5, 0.5, "v", color="#FFD166", ms=5.0, mec="black", mew=0.6, label="Đều (0.5, 0.5)")
    ax_right.plot(phi_pa10, 0.7, "s", color="#FF7F50", ms=4.5, mec="black", mew=0.6, label=r"Chỉ PA ($s=0.7$)")
    ax_right.plot(0.7, s_rl10, "^", color="#72EFDD", ms=4.8, mec="black", mew=0.6, label=r"Chỉ RL ($\phi=0.7$)")
    ax_right.plot(s_opt10, s_opt10, "*", color="#FF0054", ms=8.5, mec="white", mew=0.6, label=r"Toàn cục $(\phi^*, s^*)$")
    ax_right.set(title=r"(b) Mặt mức $\log_{10} J(\phi, s)$ tại 10 dB",
                 xlabel=r"Hệ số công suất $\phi = P_S/P_0$", ylabel=r"Vị trí relay $s = d_1/D$",
                 xlim=(0.15, 0.92), ylim=(0.15, 0.92))
    ax_right.legend(loc="lower right", fontsize=5.5, framealpha=0.94)
    fig.colorbar(cf, ax=ax_right, label=r"$\log_{10} J(\phi, s)$", pad=0.02)
    ex.write("fig10_joint_opt", ext1_rows, fig)
    ex.write("joint_summary", joint_summary)

    # =========================================================================
    # MỞ RỘNG 2 (Hình 11): So sánh MRC vs. SC tại đích & Ảnh hưởng CSI lỗi thời
    # =========================================================================
    fig, axes = plt.subplots(1, 2, figsize=(7.05, 2.42), layout="constrained")
    ax_a, ax_b = axes
    ext2_rows = []
    base_unit = Link(antennas=2, relays=4, branches=3, distance=10.0, pathloss=0.0)

    # (a) MRC vs. SC cho M = 2 và M = 4 (giữ T=2, N=4 -> p=8 > M nên chặng 2 quyết định bậc phân tập)
    snrs_rx = list(range(0, 29, 2))
    rx_specs = (
        ("M=2, MRC", replace(base_unit, branches=2, receiver="mrc"), COLORS[0], "-", "o"),
        ("M=2, SC", replace(base_unit, branches=2, receiver="sc"), COLORS[0], "--", "s"),
        ("M=4, MRC", replace(base_unit, branches=4, receiver="mrc"), COLORS[1], "-", "^"),
        ("M=4, SC", replace(base_unit, branches=4, receiver="sc"), COLORS[1], "--", "D"),
    )
    rx_summary = []
    for label, link_rx, color, ls, mk in rx_specs:
        ser = [{"series": label, **ex.evaluate(link_rx, snr, "sdf", snr % 4 == 0)} for snr in snrs_rx]
        ext2_rows.extend(ser)
        curve(ax_a, ser, "snr_db", color, label, mk, ls)
        # SNR tại BLER = 10^-5; hiệu SC - MRC được so với lý thuyết (10/M) log10(M!) dB
        snr_1e5 = brentq(lambda s: combine(*hop_errors(link_rx, s)) - 1e-5, 0, 50)
        rx_summary.append({"panel": "mrc_vs_sc", "case": label, "snr_1e5_db": snr_1e5})
    ax_a.set(title=r"(a) Bộ thu đích MRC và SC ($T=2, N=4$)", xlabel=SNR_LABEL,
             ylabel=BLER_LABEL, yscale="log", ylim=(1e-6, 1.1), xlim=(0, 28))
    ax_a.axhline(1e-5, color="0.45", ls=":", lw=0.75)
    ax_a.grid(True, alpha=0.25)
    ax_a.legend(loc="lower left", fontsize=6.2)

    # (b) CSI lỗi thời ở chặng 1 PRS với rho = 1.0, 0.95, 0.85, 0.5, 0.0 trên (2,4,3)
    snrs_csi = list(range(0, 31, 2))
    rho_specs = (
        (1.00, r"$\rho = 1.00$ (Hoàn hảo)", COLORS[2], "-", "o"),
        (0.95, r"$\rho = 0.95$", COLORS[0], "--", "s"),
        (0.85, r"$\rho = 0.85$", COLORS[1], "-.", "^"),
        (0.50, r"$\rho = 0.50$", COLORS[3], ":", "D"),
        (0.00, r"$\rho = 0.00$ (Ngẫu nhiên)", COLORS[4], "-", "v"),
    )
    for rho_val, label, color, ls, mk in rho_specs:
        # rho = hệ số tương quan công suất giữa CSI lúc chọn relay và kênh lúc phát (Eq. f_outdated)
        link_csi = replace(base_unit, rho=rho_val)
        ser = [{"series": f"rho={rho_val:.2f}", **ex.evaluate(link_csi, snr, "sdf", snr % 6 == 0)}
               for snr in snrs_csi]
        ext2_rows.extend(ser)
        curve(ax_b, ser, "snr_db", color, label, mk, ls)
        # Đo dốc đuôi thực nghiệm trên 25-35 dB: dốc = log10(BLER_25 / BLER_35) vì 10 dB = 1 decade SNR
        b25 = combine(*hop_errors(link_csi, 25.0))
        b35 = combine(*hop_errors(link_csi, 35.0))
        rx_summary.append({
            "panel": "outdated_csi", "case": f"rho={rho_val:.2f}",
            "bler_20db": combine(*hop_errors(link_csi, 20.0)),
            "measured_diversity_25_35db": float(np.log10(b25 / b35)),
        })
    ax_b.set(title=r"(b) Ảnh hưởng CSI lỗi thời ở PRS ($(2,4,3)$)", xlabel=SNR_LABEL,
             ylabel=BLER_LABEL, yscale="log", ylim=(1e-6, 1.1), xlim=(0, 30))
    ax_b.grid(True, alpha=0.25)
    ax_b.legend(loc="lower left", fontsize=6.0)
    ex.write("fig11_mrc_sc_outdated", ext2_rows, fig)
    ex.write("ext2_summary", rx_summary)

    # =========================================================================
    # MỞ RỘNG 3 (Hình 12): Sai số xấp xỉ gói siêu ngắn & Miền khả thi URLLC
    # =========================================================================
    fig, axes = plt.subplots(1, 2, figsize=(7.05, 2.45), layout="constrained")
    ax_err, ax_feas = axes
    ext3_rows = []

    # (a) Sai số tương đối (%) của Tuyến tính hóa & Riemann theo k (giữ cố định r = 2 bit/CU -> beta = k)
    k_vals = list(range(30, 301, 10))
    for snr_db, color, mk in zip((15, 20), (COLORS[0], COLORS[1]), ("o", "s")):
        err_lin, err_rie = [], []
        for k in k_vals:
            lk = replace(base_unit, bits=k, blocklength=k)  # giữ r = 2*k/k = 2 bit/CU
            # Chuẩn so sánh: xấp xỉ chuẩn Polyanskiy tính bằng cầu phương (Eq. 7)
            exact = combine(*hop_errors(lk, snr_db, "normal"))
            # Xấp xỉ 1: tuyến tính hóa Makki (công thức đóng Eqs. 11-12)
            lin = combine(*hop_errors(lk, snr_db, "linear"))
            # Xấp xỉ 2: Riemann bậc nhất epsilon_i ~ F_i(theta), dùng CDF chính xác tại theta = 2^r - 1
            theta_val = np.expm1(lk.rate * np.log(2.0))
            r1, r2 = cdfs(theta_val, lk.means(snr_db), lk.order, lk.branches)
            rie = combine(float(r1), float(r2), "sdf")
            # Sai số tương đối (%) so với xấp xỉ chuẩn
            rel_lin = abs(lin - exact) / exact * 100.0
            rel_rie = abs(rie - exact) / exact * 100.0
            err_lin.append(rel_lin)
            err_rie.append(rel_rie)
            ext3_rows.append({
                "panel": "approx_error", "snr_db": snr_db, "k": k, "bits": k,
                "normal_bler": exact, "linear_bler": lin, "riemann_bler": rie,
                "rel_err_linear_pct": rel_lin, "rel_err_riemann_pct": rel_rie,
            })
        ax_err.plot(k_vals, err_lin, "-", color=color, marker=mk, markevery=3, ms=3.0, mfc="white",
                    label=f"Tuyến tính hóa ({snr_db} dB)")
        ax_err.plot(k_vals, err_rie, "--", color=color, label=f"Riemann $F(\\theta)$ ({snr_db} dB)")
    ax_err.axvline(100, color="0.35", ls=":", lw=0.9)
    ax_err.text(106, 18.5, r"Mốc $k=100$ CU", fontsize=6.0, color="0.30")
    ax_err.set(title=r"(a) Sai số tương đối khi $k$ siêu ngắn ($r=2$)",
               xlabel=r"Chiều dài khối $k$ (CU)", ylabel="Sai số tương đối (%)",
               xlim=(30, 300), ylim=(0, 23))
    ax_err.grid(True, alpha=0.25)
    ax_err.legend(loc="upper right", fontsize=5.6)

    # (b) Bản đồ miền khả thi URLLC trên (beta, k) tại SNR = 20 dB, (2,4,3), alpha = 1.5, 3 us/CU
    betas = np.arange(32, 321, 8)
    ks = np.arange(100, 761, 15)
    # Ô NaN = không khả thi (BLER > 10^-5), sẽ tô màu xám trên bản đồ
    gp_map = np.full((len(betas), len(ks)), np.nan)
    tau_ms_map = np.zeros((len(betas), len(ks)))
    # Cấu hình tốt nhất dạng (goodput, k, beta, BLER, tau_ms) cho 2 ràng buộc độ trễ
    best_5ms = (-1.0, 0, 0, 0.0, 0.0)
    best_10ms = (-1.0, 0, 0, 0.0, 0.0)
    alpha_val = 1.5
    cu_us = 3.0  # 3 microsecond / CU như ví dụ của [3]

    for bi, beta in enumerate(betas):
        for ki, k in enumerate(ks):
            lk = replace(base_unit, bits=int(beta), blocklength=int(k))
            e1, e2 = hop_errors(lk, 20.0)
            bler = combine(e1, e2, "sdf")
            tau_cu = (1.0 + alpha_val) * k * (2.0 - e1)  # độ trễ kỳ vọng (CU)
            tau_ms = tau_cu * cu_us / 1000.0              # đổi sang mili-giây
            tau_ms_map[bi, ki] = tau_ms
            gp = beta * (1.0 - bler) / tau_cu
            # Chỉ xét Goodput ở các ô đạt độ tin cậy URLLC (BLER <= 10^-5)
            if bler <= 1e-5:
                gp_map[bi, ki] = gp
                if tau_ms <= 5.0 and gp > best_5ms[0]:
                    best_5ms = (gp, int(k), int(beta), bler, tau_ms)
                if tau_ms <= 10.0 and gp > best_10ms[0]:
                    best_10ms = (gp, int(k), int(beta), bler, tau_ms)
            # Lưu thưa (mỗi 4 ô theo mỗi chiều) để CSV gọn nhưng vẫn đủ để vẽ lại
            if bi % 4 == 0 and ki % 4 == 0:
                ext3_rows.append({
                    "panel": "feasible_map", "snr_db": 20, "k": int(k), "bits": int(beta),
                    "normal_bler": bler, "tau_ms": tau_ms, "goodput_bpcu": gp,
                    "feasible_1e5": int(bler <= 1e-5),
                })

    KK, BB = np.meshgrid(ks, betas)
    cmap_f = plt.cm.plasma.copy()
    cmap_f.set_bad(color="#EFEFEF")
    im = ax_feas.pcolormesh(KK, BB, gp_map, shading="auto", cmap=cmap_f, vmin=0.02, vmax=0.14)
    # Đường biên trễ 3 ms, 5 ms, 10 ms
    cs = ax_feas.contour(KK, BB, tau_ms_map, levels=[3.0, 5.0, 10.0], colors="black", linestyles="--", linewidths=0.85)
    texts = ax_feas.clabel(cs, fmt=lambda v: f"{v:.0f} ms", fontsize=5.8, inline=True)
    for t in texts:
        t.set_bbox(dict(facecolor="white", alpha=0.80, edgecolor="none", pad=0.8))
    ax_feas.plot(best_5ms[1], best_5ms[2], "*", color="#00F5D4", ms=8.0, mec="black", mew=0.6,
                 label=rf"Max $g$ ($\tau\leq 5$ ms): $k={best_5ms[1]}, \beta={best_5ms[2]}$")
    ax_feas.plot(best_10ms[1], best_10ms[2], "D", color="#FFD166", ms=4.8, mec="black", mew=0.6,
                 label=rf"Max $g$ ($\tau\leq 10$ ms): $k={best_10ms[1]}, \beta={best_10ms[2]}$")
    ax_feas.set(title=r"(b) Miền khả thi URLLC ($\mathrm{BLER}\leq 10^{-5}$, 20 dB)",
                xlabel=r"Chiều dài khối $k$ (CU)", ylabel=r"Tải tin $\beta$ (bit)")
    ax_feas.legend(loc="upper left", fontsize=5.3, framealpha=0.92)
    fig.colorbar(im, ax=ax_feas, label="Goodput (bit/CU)", pad=0.02)
    ex.write("fig12_short_urllc_feasible", ext3_rows, fig)
    ex.write("ext3_feasible_opt", [
        {"constraint": "tau<=5ms", "goodput_bpcu": best_5ms[0], "k": best_5ms[1],
         "beta": best_5ms[2], "bler": best_5ms[3], "tau_ms": best_5ms[4]},
        {"constraint": "tau<=10ms", "goodput_bpcu": best_10ms[0], "k": best_10ms[1],
         "beta": best_10ms[2], "bler": best_10ms[3], "tau_ms": best_10ms[4]},
    ])


def main() -> None:
    """Điểm vào chương trình: đọc tham số, cấu hình phông chữ và chạy toàn bộ thí nghiệm."""
    # Tham số dòng lệnh (giá trị mặc định chính là cấu hình sinh kết quả trong báo cáo)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trials", type=int, default=1_000_000, help="Số gói cơ sở mỗi điểm Monte Carlo")
    parser.add_argument("--seed", type=int, default=20261204, help="Seed khởi đầu đảm bảo tái lập")
    parser.add_argument("--output", type=Path, default=ROOT / "results", help="Thư mục lưu CSV và hình PDF")
    parser.add_argument("--no-adaptive", action="store_true", help="Tắt dừng thích nghi ở vùng BLER nhỏ")
    args = parser.parse_args()
    if args.trials < 1 or args.seed < 0:
        parser.error("Cần truyền số gói dương và seed không âm.")

    # Cấu hình phông Times New Roman khớp tuyệt đối với văn bản LaTeX IEEE tiếng Việt
    plt.rcParams.update({
        "font.family": "serif",
        "font.serif": ["Times New Roman", "DejaVu Serif"],
        "font.size": 8,
        "axes.labelsize": 8,
        "axes.titlesize": 8.2,
        "legend.fontsize": 6.2,
        "legend.framealpha": 0.94,
        "mathtext.fontset": "stix",
        "pdf.fonttype": 42,
        "lines.linewidth": 1.1,
    })

    ex = Experiments(args.output, args.trials, args.seed, adaptive=not args.no_adaptive)
    # Thứ tự cố định để chuỗi seed luôn giống nhau giữa các lần chạy
    benchmark(ex)      # Fig. 2-7 + bảng chuẩn hóa
    optimization(ex)   # Fig. 8-9 + target_snr.csv
    extensions(ex)     # Hình 10-12 + các bảng tóm tắt mở rộng


if __name__ == "__main__":
    main()
