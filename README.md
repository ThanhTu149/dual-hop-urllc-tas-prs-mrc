# Mạng chuyển tiếp hai chặng TAS/PRS/MRC cho truyền gói ngắn URLLC

Đồ án cá nhân học phần **Mô phỏng hệ thống truyền thông** (Mã HP: `012012500803`), Viện Đào tạo Chất lượng cao, Trường Đại học Giao thông vận tải TP. Hồ Chí Minh (UTH).  
**Sinh viên thực hiện:** Lê Thanh Tú (MSSV: `049206004778`) · **GVHD:** Võ Tấn Sang.

[Báo cáo chi tiết chuẩn UTH — 54 trang (PDF)](report/full/BaoCao_CaNhan.pdf) · [Bài báo tóm tắt IEEE — 11 trang (PDF)](report/ieee/paper.pdf) · [Mã nguồn Python](src/) · [Số liệu CSV & Hình vector](results/)

## Tổng quan

Đồ án trình bày cơ sở lý thuyết, chứng minh toán học chi tiết từng bước và tái lập trọn vẹn tám kịch bản (Hình 2–9) của bài báo [*Dual-hop Relaying Networks for Short-Packet URLLCs: Performance Analysis and Optimization*](https://doi.org/10.23919/JCN.2022.000020) (Linh *và cộng sự*, JCN 2022), đồng thời bổ sung **ba hướng mở rộng mới (Hình 10–12)**:

1. **Mở rộng 1 — Tối ưu đồng thời PA–RL (`fig10_joint_opt.pdf`):** Chứng minh tính lồi chặt đồng thời dưới điều kiện $(\eta-1)\min(TN,M)>1$ và rút gọn nghiệm tối ưu toàn cục về đẳng thức $\phi^*=s^*$ (tiết kiệm tới $2.25$ dB so với cấu hình bất đối xứng $(0.7, 0.7)$).
2. **Mở rộng 2 — Bộ thu SC và CSI lỗi thời (`fig11_mrc_sc_outdated.pdf`):** Định lượng đánh đổi phần cứng SC/MRC ($\frac{10}{M}\log_{10}(M!)$ dB) và chứng minh giải tích + mô phỏng sự sụp đổ bậc phân tập về $1$ khi CSI chặng đầu bị lỗi thời ($\rho < 1$).
3. **Mở rộng 3 — Gói siêu ngắn & Miền khả thi URLLC (`fig12_short_urllc_feasible.pdf`):** Định lượng sai số xấp xỉ tuyến tính hóa / Riemann khi $k \in [30, 300]$ CU ($13.05\%$ ở $k=30$ CU giảm còn $4.16\%$ ở $k=100$ CU) và xây dựng bản đồ tối đa hóa Goodput thỏa đồng thời $\mathrm{BLER}\le 10^{-5}$ và độ trễ $\tau\le 5, 10$ ms.

## Cấu trúc thư mục

- `src/urllc.py`: Mô hình `Link`, CDF hai chặng (MRC, SC, CSI lỗi thời), cầu phương Gauss–Legendre 128 nút, công thức đóng Eqs. (11)–(12), hai phép tiệm cận, thuật toán Newton–Raphson thống nhất và bộ mô phỏng Monte Carlo dừng thích nghi (chú thích tiếng Việt theo từng phương trình).
- `src/experiments.py`: Sinh toàn bộ 11 hình vector PDF tiếng Việt (Hình 2–12) và các tệp dữ liệu CSV chuẩn trong `results/`.
- `src/verify.py`: Bộ kiểm thử tự động xác thực tích phân mật độ, Eqs. (11)–(12), bậc phân tập, dịch trục 30 dB, hội tụ Newton–Raphson, 3 mở rộng và tỷ lệ bao phủ khoảng tin cậy Wilson 95%.
- `report/full/`: **Báo cáo chi tiết đồ án cá nhân chuẩn mẫu UTH** (**54 trang**, biên dịch 0 lỗi, 0 cảnh báo, 0 Overfull) gồm trang bìa đôi chính thức UTH+SHAPE, tóm tắt, mục lục, danh mục hình/bảng/ký hiệu, 6 chương đầy đủ (cơ sở lý thuyết, mô hình hệ thống TikZ, chứng minh toán học từng bước, lưu đồ mô phỏng Monte Carlo TikZ, kết quả tái lập & 3 mở rộng, kết luận), 2 phụ lục và tệp xuất `BaoCao_CaNhan.pdf`.
- `report/ieee/`: **Bài báo tóm tắt chuẩn `IEEEtran` 2 cột** (**11 trang**, biên dịch 0 lỗi, 0 cảnh báo, 0 Overfull) gồm `paper.tex`, `system.tex`, `analysis.tex`, `optimization.tex`, `evaluation.tex`, `discussion.tex`, `references.tex` và tệp xuất `paper.pdf`.

## Hướng dẫn chạy tái lập

Chạy từ thư mục gốc với Python 3.11+:

```powershell
python -m venv .venv
.\.venv\Scripts\python -m pip install -r requirements.txt
.\.venv\Scripts\python -m src.experiments
.\.venv\Scripts\python -m src.verify
```

Mặc định mỗi điểm mô phỏng sinh cơ sở $10^6$ gói từ seed `20261204` và tự động tăng mẫu thích nghi (tối đa $10^7$ gói đến khi đủ 40 lỗi) ở vùng BLER nhỏ ($2\times 10^{-6}\le\epsilon\le 10^{-4}$). Có thể chạy nhanh để thử nghiệm bằng `python -m src.experiments --trials 20000 --no-adaptive --output demo`.

Biên dịch lại báo cáo chi tiết UTH (3 lần) và bài báo tóm tắt IEEE (2 lần) bằng MiKTeX / XeLaTeX:

```powershell
Set-Location report\full
1..3 | ForEach-Object { xelatex -halt-on-error -interaction=nonstopmode BaoCao_CaNhan.tex }

Set-Location ..\ieee
1..2 | ForEach-Object { xelatex -halt-on-error -interaction=nonstopmode paper.tex }
```

## Tóm tắt kết quả kiểm chứng chính

- **Kiểm chứng Monte Carlo:** **228/239 điểm (95.4%)** thỏa điều kiện kỳ vọng $\ge 10$ có khoảng tin cậy Wilson 95% bao phủ đúng BLER giải tích.
- **Tối ưu PA / RL / Đồng thời tại $\epsilon_{\mathrm{SDF}}=10^{-5}$ ($D=1,\eta=3$):**
  - PA ($s=0.7$): lợi **2.13 dB** cho $(1,2,2)$ và **2.26 dB** cho $(2,3,4)$ (4 bước lặp Newton–Raphson).
  - RL ($\phi=0.7$): lợi **0.32 dB** cho $(1,2,2)$ và **1.86 dB** cho $(2,3,4)$ (5 bước lặp Newton–Raphson).
  - Đồng thời PA–RL ($\phi^*=s^*$): đạt **24.48 dB** ($s^*=0.4425$) và **7.92 dB** ($s^*=0.5178$), tiết kiệm **2.25 dB** và **1.82 dB** so với mốc $(0.7, 0.7)$.
- **Đối chiếu bài gốc:** Tổng hợp sáu điểm hiệu chỉnh (phương sai MRC, cận $\rho_H$ ở Eq. (8), quy tắc XOR ở Eq. (14), đảo chú thích trễ ở Eq. (30), lỗi in $d_1^\eta$ ở Eq. (38), hạng ma trận $\mathbf{A}$ ở Eq. (58)) cùng bảng `normalization.csv` đối chiếu chuẩn hóa khoảng cách $D=10$.
