"""Mô hình giải tích và mô phỏng Monte Carlo cho mạng chuyển tiếp hai chặng DF
dùng kỹ thuật TAS/PRS/MRC trong truyền thông gói tin ngắn (URLLC).

Các phương trình gốc đối chiếu với bài báo:
  N. T. Y. Linh, N. H. Tu, P. N. Son, and V. N. Q. Bao,
  "Dual-hop relaying networks for short-packet URLLCs: Performance analysis and
  optimization," J. Commun. Netw., vol. 24, no. 4, pp. 408-418, Aug. 2022.

Bổ sung các mở rộng của đồ án:
  - Công thức giải tích đóng Eqs. (11)-(12) của bài báo gốc.
  - Thuật toán lặp Newton-Raphson (Algorithms 1-2) và nghiệm đóng TN = M.
  - Tối ưu đồng thời công suất và vị trí relay (Joint PA-RL, phi* = s*).
  - So sánh bộ thu kết hợp chọn lọc SC tại đích và ảnh hưởng CSI lỗi thời (rho < 1).
  - Mô phỏng Monte Carlo thích nghi (adaptive) ở vùng BLER nhỏ.
"""

from dataclasses import dataclass, replace
from functools import lru_cache
from math import comb, factorial

import numpy as np
from scipy.optimize import brentq
from scipy.special import gammainc, ndtr, roots_legendre


@dataclass(frozen=True)
class Link:
    """Cấu hình toàn bộ tham số vật lý của mạng chuyển tiếp hai chặng.

    Thuộc tính:
        antennas (T): Số anten phát tại nguồn S (dùng TAS chọn 1 anten tốt nhất).
        relays (N): Số nút chuyển tiếp đơn anten R_n (dùng PRS chọn R_b).
        branches (M): Số anten thu tại đích D (dùng MRC hoặc mở rộng SC).
        bits (beta): Số bit thông tin trong mỗi gói ngắn.
        blocklength (k): Tham số độ dài khối (đơn vị CU - channel uses).
        distance (D): Tổng khoảng cách chuẩn hóa giữa nguồn S và đích D.
        location (s): Vị trí tương đối của cụm relay, s = d_1 / D thuộc (0, 1).
        power (phi): Tỷ lệ công suất cấp cho nguồn S, phi = P_S / P_0 thuộc (0, 1).
        pathloss (eta): Hệ số suy hao đường truyền (đặt 0.0 cho độ lợi đơn vị).
        rho: Hệ số tương quan công suất CSI ở chặng 1 (rho=1.0: CSI hoàn hảo;
             0 <= rho < 1: CSI lỗi thời trong phân tích mở rộng).
        receiver: Kỹ thuật kết hợp tại đích ("mrc" như bài gốc hoặc "sc" mở rộng).
    """

    antennas: int = 2
    relays: int = 2
    branches: int = 3
    bits: int = 256
    blocklength: int = 256  # k dùng trong hạng phân tán V(x)/k theo Eq. (7) bài gốc
    distance: float = 1.0
    location: float = 0.7  # s = d_1 / D
    power: float = 0.7  # phi = P_S / P_0
    pathloss: float = 3.0
    rho: float = 1.0
    receiver: str = "mrc"

    @property
    def order(self) -> int:
        """Tổng số cặp nhánh độc lập ở chặng đầu p = T * N (TAS kết hợp PRS)."""
        return self.antennas * self.relays

    @property
    def rate(self) -> float:
        """Tốc độ mã hóa hiệu dụng r = 2 * beta / k (bit/CU) theo mục III-A [3]."""
        return 2 * self.bits / self.blocklength

    def means(self, snr_db: float) -> tuple[float, float]:
        """Tính SNR trung bình mỗi nhánh (mu_1, mu_2) từ tổng SNR phát (dB).

        Theo mô hình suy hao đơn giản hóa Omega_i = d_i^(-eta) (Eq. (2) & Mục IV-A):
            mu_1 = phi * gamma_bar * (D * s)^(-eta),
            mu_2 = (1 - phi) * gamma_bar * (D * (1 - s))^(-eta).
        """
        total = 10.0 ** (snr_db / 10.0)          # đổi dB -> tuyến tính: gamma_bar = 10^(dB/10)
        d1 = self.distance * self.location       # khoảng cách S -> R
        d2 = self.distance * (1.0 - self.location)  # khoảng cách R -> D
        # pathloss = 0 cho d^0 = 1 -> độ lợi trung bình đơn vị (quy ước tái lập Fig. 2-7)
        return (
            total * self.power / d1**self.pathloss,
            total * (1.0 - self.power) / d2**self.pathloss,
        )


def combine(first, second, protocol: str = "sdf"):
    """Ghép xác suất lỗi từng chặng thành BLER đầu cuối theo giao thức DF.

    - SDF (Eq. (13) [3]): Relay chỉ phát khi giải mã đúng chặng 1:
        eps_SDF = eps_1 + (1 - eps_1) * eps_2.
    - FDF (Eq. (14) [3]): Quy tắc XOR nhị phân của hai biến cố lỗi chặng:
        eps_FDF = eps_1 * (1 - eps_2) + (1 - eps_1) * eps_2.
    """
    if protocol == "fdf":
        return first * (1.0 - second) + (1.0 - first) * second
    if protocol != "sdf":
        raise ValueError(f"Giao thức không hỗ trợ: {protocol}")
    return first + (1.0 - first) * second


def cdf_first_hop(x, mu1: float, order: int, rho: float = 1.0):
    """Hàm phân bố tích lũy (CDF) của SNR đầu ra chặng 1 X_1 = max_{t,n} gamma_{t,n}.

    - Trường hợp CSI hoàn hảo (rho = 1.0, Eq. (4) [3]):
        F_1(x) = [1 - exp(-x / mu_1)]^p, với p = T * N.
      Dùng (-expm1) để tránh triệt tiêu chữ số khi x / mu_1 rất nhỏ.
    - Trường hợp CSI lỗi thời (0 <= rho < 1, Mở rộng 2):
        F_1^out(x; rho) = sum_{n=0}^{p-1} (-1)^n C(p, n+1) [1 - exp(-x / mu_{1,n})],
      với mu_{1,n} = mu_1 * (n*(1 - rho) + 1) / (n + 1).
    """
    x_arr = np.asarray(x, dtype=float)
    if rho >= 1.0:
        # CSI hoàn hảo: CDF của cực đại p biến mũ i.i.d. = tích p CDF giống nhau
        return (-np.expm1(-x_arr / mu1)) ** order
    if not (0.0 <= rho < 1.0):
        raise ValueError(f"Hệ số tương quan rho phải nằm trong [0, 1], nhận {rho}")
    # CSI lỗi thời: cộng dồn p số hạng mũ với trung bình hiệu dụng mu_{1,n} (Eq. f_cdf_outdated)
    cdf = np.zeros_like(x_arr, dtype=float)
    for n in range(order):
        weight = ((-1.0) ** n) * comb(order, n + 1)  # hệ số đan dấu (-1)^n C(p, n+1)
        mu_n = mu1 * (n * (1.0 - rho) + 1.0) / (n + 1.0)
        cdf += weight * (-np.expm1(-x_arr / mu_n))
    # Kẹp về [0, 1] để loại sai số làm tròn của tổng đan dấu
    return np.clip(cdf, 0.0, 1.0)


def cdf_second_hop(x, mu2: float, branches: int, receiver: str = "mrc"):
    """Hàm phân bố tích lũy (CDF) của SNR đầu ra chặng 2 tại đích D.

    - MRC (Eq. (6) [3]): Tổng M biến mũ i.i.d. -> phân bố Gamma(M, mu_2),
      CDF bằng hàm Gamma không đầy đủ chuẩn hóa P(M, x / mu_2) = gammainc(M, x / mu_2).
    - SC (Mở rộng 2): Chọn nhánh lớn nhất trong M anten thu -> [1 - exp(-x / mu_2)]^M.
    """
    x_arr = np.asarray(x, dtype=float)
    if receiver == "mrc":
        return gammainc(branches, x_arr / mu2)
    if receiver == "sc":
        return (-np.expm1(-x_arr / mu2)) ** branches
    raise ValueError(f"Bộ thu không hỗ trợ: {receiver}")


def cdfs(x, means: tuple[float, float], order: int, branches: int,
         rho: float = 1.0, receiver: str = "mrc"):
    """Trả về cặp CDF (F_1(x), F_2(x)) của chặng 1 và chặng 2."""
    first, second = means
    return (
        cdf_first_hop(x, first, order, rho=rho),
        cdf_second_hop(x, second, branches, receiver=receiver),
    )


def normal_error(snr, rate: float, length: int):
    """Xác suất lỗi khối có điều kiện theo xấp xỉ chuẩn Polyanskiy (Eq. (7) [3]).

    q(x) = Q( (log_2(1 + x) - r) / sqrt(V(x) / k) ),
    với V(x) = [1 - (1 + x)^(-2)] / (ln 2)^2 là độ phân tán kênh (channel dispersion).
    Viết lại theo log tự nhiên ln(1 + x) giúp rút gọn hệ số ln 2 và ổn định số học.
    """
    log_snr = np.log1p(snr)                       # ln(1 + x), chính xác cả khi x rất nhỏ
    dispersion = -np.expm1(-2.0 * log_snr)  # 1 - (1 + snr)^(-2)
    # Tại x = 0 phép chia 0/0 sinh cảnh báo; bỏ qua vì ndtr(-score) vẫn cho q = 1 đúng giới hạn
    with np.errstate(divide="ignore", invalid="ignore"):
        score = np.sqrt(length) * (log_snr - rate * np.log(2.0)) / np.sqrt(dispersion)
    # Q(u) = ndtr(-u): ndtr là CDF chuẩn tắc của SciPy
    return ndtr(-score)


@lru_cache(maxsize=256)
def linear_window(rate: float, length: int) -> tuple[float, float, float]:
    """Tính cận dưới rho_L, cận trên rho_H và độ rộng w của tuyến tính hóa Makki (Eq. (8)).

    Đặt theta = 2^r - 1, v = 1 / sqrt(2 * pi * (2^(2r) - 1)),
    w = 1 / (v * sqrt(k)) = sqrt(2 * pi * (2^(2r) - 1) / k),
    rho_L = theta - w / 2,  rho_H = theta + w / 2.
    """
    center = np.expm1(rate * np.log(2.0))  # theta = 2^r - 1 (viết qua expm1 để chính xác)
    width = np.sqrt(2.0 * np.pi * np.expm1(2.0 * rate * np.log(2.0)) / length)
    return center - width / 2.0, center + width / 2.0, width


@lru_cache(maxsize=256)
def quadrature(rate: float, length: int, method: str, order: int):
    """Sinh các nút x và trọng số Gauss-Legendre để tích phân từng phần BLER trung bình.

    - method="linear": Tính tích phân (1 / w) * int_{max(0, rho_L)}^{rho_H} F_i(x) dx (Eq. (10)).
    - method="normal": Tính tích phân chính xác int_0^inf F_i(x) [-q'(x)] dx bằng cách
      đổi biến t = ln(1 + x) trên cửa sổ đối số Q trong [-12, 12] (sai số cắt đuôi <= 2*Q(12)).
    """
    nodes, weights = roots_legendre(order)  # nút/trọng số chuẩn trên [-1, 1]
    if method == "linear":
        low, high, width = linear_window(rate, length)
        low = max(0.0, low)  # cắt cận dưới về 0 khi k nhỏ làm rho_L < 0
        # Ánh xạ [-1, 1] -> [low, high]; trọng số đã nhân sẵn hệ số 1/w của Eq. (10)
        return (
            (high + low + (high - low) * nodes) / 2.0,
            weights * (high - low) / (2.0 * width),
        )
    if method != "normal":
        raise ValueError(f"Phương pháp tích phân không hỗ trợ: {method}")

    threshold = rate * np.log(2.0)  # r ln 2: vị trí q = 1/2 trên trục t = ln(1 + x)
    scale = np.sqrt(length)

    def score(t: float) -> float:
        """Đối số hàm Q theo biến t: xi(t) = sqrt(k) (t - r ln2) / sqrt(1 - e^{-2t})."""
        return scale * (t - threshold) / np.sqrt(-np.expm1(-2.0 * t))

    # Tìm khoảng [low, high] của biến t tương ứng đối số hàm Q đi từ -12 đến +12
    low = brentq(lambda t: score(t) + 12.0, np.finfo(float).tiny, threshold)
    high = brentq(lambda t: score(t) - 12.0, threshold, threshold + 12.0 / scale)
    t = (high + low + (high - low) * nodes) / 2.0  # nút Gauss-Legendre trên [low, high]
    dispersion = -np.expm1(-2.0 * t)
    # Đạo hàm d(score)/dt nhân mật độ chuẩn để tạo hạt nhân -dq/dt
    derivative = scale * (dispersion - (t - threshold) * np.exp(-2.0 * t)) / dispersion**1.5
    density = np.exp(-0.5 * score(t) ** 2) / np.sqrt(2.0 * np.pi)
    # Trả về nút theo x = e^t - 1 và trọng số đã gộp hạt nhân -q'(x)dx -> epsilon = sum F(x_j) w_j
    return np.expm1(t), weights * (high - low) / 2.0 * density * derivative


def hop_errors(link: Link, snr_db: float, method: str = "normal",
               nodes: int = 128) -> tuple[float, float]:
    """Tính BLER trung bình từng chặng (eps_1, eps_2) bằng cầu phương Gauss-Legendre.

    method="normal" cho xấp xỉ chuẩn (Eq. 7), method="linear" cho tuyến tính hóa (Eqs. 11-12).
    """
    # Nút/trọng số được cache theo (r, k, method, nodes) nên dùng lại cho mọi SNR
    x, weights = quadrature(link.rate, link.blocklength, method, nodes)
    first, second = cdfs(
        x, link.means(snr_db), link.order, link.branches,
        rho=link.rho, receiver=link.receiver,
    )
    # epsilon_i = sum_j F_i(x_j) * w_j (tích vô hướng)
    return float(first @ weights), float(second @ weights)


def hop_errors_closed_form(link: Link, snr_db: float) -> tuple[float, float]:
    """Tính BLER tuyến tính hóa bằng công thức đóng trực tiếp Eqs. (11)-(12) của [3].

    - Chặng 1 (Eq. (11)): khai triển nhị thức Newton của [1 - exp(-x / mu_1)]^p.
    - Chặng 2 (Eq. (12)): tổng M hàm Gamma không đầy đủ chuẩn hóa P(m, x / mu_2).
    Chú ý: dùng để đối chiếu toán học; ở SNR cực cao và p lớn, tổng đan dấu (11)
    có thể bị triệt tiêu dấu phẩy động nên cầu phương trên expm1 vẫn ổn định hơn.
    """
    if link.rho < 1.0 or link.receiver != "mrc":
        raise ValueError("Công thức đóng Eqs. (11)-(12) chỉ áp dụng cho CSI hoàn hảo và MRC.")
    mu1, mu2 = link.means(snr_db)
    rho_l, rho_h, width = linear_window(link.rate, link.blocklength)
    low = max(0.0, rho_l)
    span_ratio = (rho_h - low) / width  # Bằng đúng 1 khi rho_L >= 0

    # Eq. (11): tích phân từng số hạng trong khai triển nhị thức Newton
    p = link.order
    hop1 = span_ratio
    for n in range(1, p + 1):
        coeff = ((-1.0) ** (n - 1)) * comb(p, n) * (mu1 / n)
        hop1 += (coeff / width) * (np.exp(-n * rho_h / mu1) - np.exp(-n * low / mu1))

    # Eq. (12): tích phân tổng hữu hạn phân bố Erlang -> hàm Gamma không đầy đủ
    m_branches = link.branches
    gamma_sum = sum(
        gammainc(m, rho_h / mu2) - gammainc(m, low / mu2)
        for m in range(1, m_branches + 1)
    )
    hop2 = span_ratio - (mu2 / width) * gamma_sum
    return float(hop1), float(hop2)


def asymptotic(link: Link, snr_db: float, method: str = "integral") -> float:
    """Tính BLER đầu cuối tiệm cận ở vùng SNR cao theo hai cách tiếp cận [3].

    - method="integral" (Cách 1, Eqs. (15)-(19)): thay F_i(x) bằng hạng vô cùng bé
      bậc thấp nhất rồi lấy tích phân trên [max(0, rho_L), rho_H].
    - method="midpoint" (Cách 2 - Riemann bậc nhất, Eqs. (20)-(22)): xấp xỉ
      tích phân bằng giá trị tại điểm giữa theta = 2^r - 1.
    Hỗ trợ đầy đủ bộ thu SC (bỏ hệ số 1/M!) và CSI lỗi thời rho < 1 (bậc 1 ở chặng 1).
    """
    mu1, mu2 = link.means(snr_db)
    p, m = link.order, link.branches
    # MRC có hệ số 1/M! trong F_2(x) ~ (x/mu_2)^M / M!; SC không có (F_2 ~ (x/mu_2)^M)
    hop2_scale = 1.0 / factorial(m) if link.receiver == "mrc" else 1.0

    # Hệ số bậc 1 khi CSI lỗi thời rho < 1: c_out = sum_{n=0}^{p-1} (-1)^n C(p, n+1) * (n+1)/(n*(1-rho)+1)
    if link.rho < 1.0:
        c_out = sum(
            ((-1.0) ** n) * comb(p, n + 1) * (n + 1.0) / (n * (1.0 - link.rho) + 1.0)
            for n in range(p)
        )

    if method == "midpoint":
        theta = np.expm1(link.rate * np.log(2.0))
        # Chặng 1: bậc p nếu CSI hoàn hảo, chỉ còn bậc 1 nếu CSI lỗi thời
        term1 = c_out * (theta / mu1) if link.rho < 1.0 else (theta / mu1) ** p
        term2 = hop2_scale * (theta / mu2) ** m
        return float(term1 + term2)

    if method != "integral":
        raise ValueError(f"Phương pháp tiệm cận không hỗ trợ: {method}")

    # 32 nút đủ chính xác vì hàm dưới dấu tích phân chỉ là đa thức bậc p hoặc M trên đoạn hẹp
    x, weights = quadrature(link.rate, link.blocklength, "linear", 32)
    term1_vec = c_out * (x / mu1) if link.rho < 1.0 else (x / mu1) ** p
    term2_vec = hop2_scale * (x / mu2) ** m
    return float((term1_vec + term2_vec) @ weights)


def newton_raphson_power(link: Link, snr_db: float, tol: float = 1e-13,
                         max_iter: int = 1000) -> tuple[float, int]:
    """Thuật toán 1 (Algorithm 1, Eq. (42) [3]): Tìm phân bổ công suất tối ưu phi*.

    Giải phương trình đơn điệu g(phi) = phi + Z_1 * phi^((p+1)/(M+1)) - 1 = 0
    (dạng chuẩn hóa theo phi = P_S / P_0 của Eq. (42)) bằng lặp Newton-Raphson.
    Trả về (phi_opt, số bước lặp thực tế để hội tụ).
    """
    p, m = link.order, link.branches
    eta = link.pathloss
    total = 10.0 ** (snr_db / 10.0)
    theta = np.expm1(link.rate * np.log(2.0))
    d1 = link.distance * link.location
    d2 = link.distance * (1.0 - link.location)

    # Nghiệm dạng đóng chính xác khi p = M (Remark 3, Eq. (47) [3])
    if p == m:
        z1 = ((1.0 / factorial(m)) * (d2 / d1) ** (eta * m)) ** (1.0 / (m + 1.0))
        return float(1.0 / (1.0 + z1)), 0

    # Hằng số Z_1 chuẩn hóa theo tổng công suất P_0 -> total = P_0 / sigma^2
    c1 = (theta * d1**eta / total) ** p
    c2 = (theta * d2**eta / total) ** m / factorial(m)
    z1 = (m * c2 / (p * c1)) ** (1.0 / (m + 1.0))
    exp_ratio = (p + 1.0) / (m + 1.0)

    # Khởi tạo an toàn trong (0, 1) và lặp Newton-Raphson với bước giảm chấn nếu vượt biên
    phi = 0.5
    for it in range(1, max_iter + 1):
        f_val = phi + z1 * phi**exp_ratio - 1.0      # g(phi)
        if abs(f_val) < tol:
            return float(phi), it
        df_val = 1.0 + z1 * exp_ratio * phi ** (exp_ratio - 1.0)  # g'(phi) > 0
        step = f_val / df_val                         # bước Newton: g / g'
        cand = phi - step
        # Giảm chấn: chia đôi bước cho tới khi điểm mới còn nằm trong (0, 1)
        while not (0.0 < cand < 1.0):
            step *= 0.5
            cand = phi - step
        phi = cand
        if abs(step) < tol:
            return float(phi), it
    return float(phi), max_iter


def newton_raphson_location(link: Link, snr_db: float, tol: float = 1e-13,
                            max_iter: int = 1000) -> tuple[float, int]:
    """Thuật toán 2 (Algorithm 2, Eq. (53) [3]): Tìm vị trí relay tối ưu s* = d_1* / D.

    Giải phương trình đơn điệu h(s) = s + Z_2 * s^((p*eta - 1)/(M*eta - 1)) - 1 = 0
    (dạng chuẩn hóa theo s = d_1 / D của Eq. (53)) bằng lặp Newton-Raphson.
    Trả về (s_opt, số bước lặp thực tế để hội tụ).
    """
    p, m = link.order, link.branches
    eta = link.pathloss
    total = 10.0 ** (snr_db / 10.0)
    theta = np.expm1(link.rate * np.log(2.0))

    # Nghiệm dạng đóng chính xác khi p = M (Remark 4, Eq. (55) [3])
    if p == m:
        z2 = (
            factorial(m) * ((1.0 - link.power) / link.power) ** m
        ) ** (1.0 / (m * eta - 1.0))
        return float(1.0 / (1.0 + z2)), 0

    # c1, c2: hệ số của hai số hạng trong J(s) = c1 s^{p eta} + c2 (1-s)^{M eta}
    c1 = (theta * link.distance**eta / (total * link.power)) ** p
    c2 = (theta * link.distance**eta / (total * (1.0 - link.power))) ** m / factorial(m)
    z2 = (p * c1 / (m * c2)) ** (1.0 / (m * eta - 1.0))
    exp_ratio = (p * eta - 1.0) / (m * eta - 1.0)

    # Vòng lặp Newton-Raphson giống hệt Thuật toán 1, chỉ khác hệ số (Z_2, kappa)
    s = 0.5
    for it in range(1, max_iter + 1):
        f_val = s + z2 * s**exp_ratio - 1.0
        if abs(f_val) < tol:
            return float(s), it
        df_val = 1.0 + z2 * exp_ratio * s ** (exp_ratio - 1.0)
        step = f_val / df_val
        cand = s - step
        while not (0.0 < cand < 1.0):
            step *= 0.5
            cand = s - step
        s = cand
        if abs(step) < tol:
            return float(s), it
    return float(s), max_iter


def newton_raphson_joint(link: Link, snr_db: float, tol: float = 1e-13,
                         max_iter: int = 1000) -> tuple[float, int]:
    """Mở rộng 1 (Thuật toán 3): Tối ưu đồng thời công suất và vị trí relay (Joint PA-RL).

    Khi (eta - 1) * min(p, M) > 1, hàm mục tiêu J(phi, s) lồi chặt đồng thời theo (phi, s).
    Hệ điều kiện KKT cấp một rút gọn chính xác về đẳng thức phi* = s*, đưa bài toán 2D về
    phương trình đơn điệu 1D:
        s + Z_3 * s^(((eta - 1)*p - 1) / ((eta - 1)*M - 1)) - 1 = 0.
    Trả về (s_opt = phi_opt, số bước lặp).
    """
    p, m = link.order, link.branches
    eta = link.pathloss
    if (eta - 1.0) * min(p, m) <= 1.0:
        raise ValueError("Điều kiện lồi chặt đồng thời (eta - 1) * min(TN, M) > 1 không thỏa.")
    total = 10.0 ** (snr_db / 10.0)
    theta = np.expm1(link.rate * np.log(2.0))

    # Trường hợp đối xứng bậc phân tập p = M: nghiệm đóng độc lập SNR!
    if p == m:
        z3 = factorial(m) ** (1.0 / ((eta - 1.0) * m - 1.0))
        return float(1.0 / (1.0 + z3)), 0

    c1 = (theta * link.distance**eta / total) ** p
    c2 = (theta * link.distance**eta / total) ** m / factorial(m)
    z3 = (p * c1 / (m * c2)) ** (1.0 / ((eta - 1.0) * m - 1.0))
    exp_ratio = ((eta - 1.0) * p - 1.0) / ((eta - 1.0) * m - 1.0)

    # Cùng dạng u + Z u^kappa - 1 = 0 nên dùng lại đúng vòng lặp Newton-Raphson có giảm chấn
    s = 0.5
    for it in range(1, max_iter + 1):
        f_val = s + z3 * s**exp_ratio - 1.0
        if abs(f_val) < tol:
            return float(s), it
        df_val = 1.0 + z3 * exp_ratio * s ** (exp_ratio - 1.0)
        step = f_val / df_val
        cand = s - step
        while not (0.0 < cand < 1.0):
            step *= 0.5
            cand = s - step
        s = cand
        if abs(step) < tol:
            return float(s), it
    return float(s), max_iter


def optimized(link: Link, snr_db: float, strategy: str) -> Link:
    """Trả về cấu hình Link tối ưu theo chiến lược 'power', 'location' hoặc 'joint'."""
    if strategy == "power":
        phi_opt, _ = newton_raphson_power(link, snr_db)
        return replace(link, power=phi_opt)
    if strategy == "location":
        s_opt, _ = newton_raphson_location(link, snr_db)
        return replace(link, location=s_opt)
    if strategy == "joint":
        s_opt, _ = newton_raphson_joint(link, snr_db)
        return replace(link, power=s_opt, location=s_opt)
    raise ValueError(f"Chiến lược tối ưu không hỗ trợ: {strategy}")


def monte_carlo(link: Link, snr_db: float, samples: int, seed: int,
                protocol: str = "sdf", min_errors: int = 0,
                max_samples: int | None = None) -> dict:
    """Mô phỏng Monte Carlo theo từng gói trên kênh Rayleigh giả tĩnh (có dừng thích nghi).

    Quy trình mỗi lô (batch = 50,000 gói):
      1. Chặng 1 (TAS/PRS):
         - CSI hoàn hảo (rho = 1): lấy cực đại của p = T * N mẫu mũ Exp(mu_1).
         - CSI lỗi thời (rho < 1): sinh ma trận kênh phức h_hat ~ CN(0, mu_1),
           chọn cặp tốt nhất theo |h_hat|^2 rồi phát qua kênh h = sqrt(rho)*h_hat + sqrt(1-rho)*e.
      2. Chặng 2 (MRC hoặc SC):
         - MRC: tổng M biến mũ Exp(mu_2).
         - SC: cực đại M biến mũ Exp(mu_2).
      3. Phép thử Bernoulli theo xấp xỉ chuẩn q(X_i) (Eq. (7)) rồi ghép theo SDF/FDF.
      4. Nếu min_errors > 0, tiếp tục tăng mẫu cho đến khi đạt min_errors hoặc max_samples.
    """
    rng = np.random.default_rng(seed)  # bộ sinh số ngẫu nhiên PCG64 riêng cho điểm này
    mean1, mean2 = link.means(snr_db)
    # Trần số gói: bằng `samples` nếu không thích nghi, hoặc tới `max_samples` nếu thích nghi
    target_max = max(samples, max_samples) if max_samples is not None else samples
    errors = 0         # số gói lỗi đầu cuối
    first_errors = 0   # số gói lỗi ở chặng 1 (dùng tính độ trễ SDF)
    total_samples = 0
    batch_size = 50_000  # xử lý theo lô để vector hóa NumPy mà vẫn ít tốn RAM

    while total_samples < target_max:
        # Chạy đủ 'samples' tối thiểu; sau đó dừng sớm ngay khi đạt đủ 'min_errors'
        if total_samples >= samples and (min_errors <= 0 or errors >= min_errors):
            break
        size = min(batch_size, target_max - total_samples)

        # Sinh SNR tức thời chặng 1 (có hỗ trợ CSI lỗi thời rho < 1)
        if link.rho >= 1.0:
            # p = T*N độ lợi kênh × SNR trung bình ~ Exp(mu_1); TAS+PRS chọn nhánh lớn nhất
            first = rng.exponential(mean1, (size, link.order)).max(axis=1)
        else:
            # Mỗi thành phần thực/ảo có phương sai mu_1/2 -> |h|^2 có trung bình mu_1
            sigma_c = np.sqrt(mean1 / 2.0)
            # h_hat: kênh ước lượng (lỗi thời) tại thời điểm chọn relay
            h_hat = (
                rng.normal(0.0, sigma_c, (size, link.order))
                + 1j * rng.normal(0.0, sigma_c, (size, link.order))
            )
            # Chọn cặp (anten, relay) theo kênh ước lượng, KHÔNG theo kênh thật
            best_idx = np.argmax(h_hat.real**2 + h_hat.imag**2, axis=1)
            h_best = h_hat[np.arange(size), best_idx]
            # Kênh thật lúc phát = phần tương quan sqrt(rho) h_hat + phần mới độc lập sqrt(1-rho) e
            innov = rng.normal(0.0, sigma_c, size) + 1j * rng.normal(0.0, sigma_c, size)
            h_act = np.sqrt(link.rho) * h_best + np.sqrt(1.0 - link.rho) * innov
            first = h_act.real**2 + h_act.imag**2  # SNR tức thời thực tế của chặng 1

        # Sinh SNR tức thời chặng 2 (MRC lấy tổng, SC lấy cực đại)
        hop2_draws = rng.exponential(mean2, (size, link.branches))
        second = hop2_draws.sum(axis=1) if link.receiver == "mrc" else hop2_draws.max(axis=1)

        # Gieo biến cố lỗi chặng theo xác suất điều kiện q(X_i) và ghép đầu cuối:
        # gói lỗi nếu số ngẫu nhiên U ~ U(0,1) nhỏ hơn q(SNR tức thời) (phép thử Bernoulli)
        fail1 = rng.random(size) < normal_error(first, link.rate, link.blocklength)
        fail2 = rng.random(size) < normal_error(second, link.rate, link.blocklength)
        first_errors += int(np.count_nonzero(fail1))
        # FDF (XOR): lỗi khi đúng 1 chặng lỗi | SDF: lỗi nếu chặng 1 lỗi HOẶC chặng 2 lỗi
        failures = np.logical_xor(fail1, fail2) if protocol == "fdf" else (fail1 | fail2)
        errors += int(np.count_nonzero(failures))
        total_samples += size

    # Ước lượng BLER và khoảng tin cậy Wilson 95% (chính xác ngay cả khi số lỗi nhỏ)
    estimate = errors / total_samples
    z = 1.959963984540054  # phân vị 97.5% của phân bố chuẩn tắc
    correction = z**2 / total_samples
    # Tâm và nửa độ rộng khoảng Wilson (Eq. f_wilson trong báo cáo)
    mid = (estimate + correction / 2.0) / (1.0 + correction)
    half = (
        z
        * np.sqrt(estimate * (1.0 - estimate) / total_samples + correction / (4.0 * total_samples))
        / (1.0 + correction)
    )
    return {
        "mc_trials": total_samples,
        "mc_seed": seed,
        "mc_errors": errors,
        "mc_bler": estimate,
        "mc_low95": max(0.0, mid - half),
        "mc_high95": min(1.0, mid + half),
        "mc_first_bler": first_errors / total_samples,
    }
