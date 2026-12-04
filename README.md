# Mạng chuyển tiếp hai chặng TAS/PRS/MRC cho URLLC

Đồ án cá nhân học phần Mô phỏng hệ thống truyền thông, Trường Đại học Giao thông vận tải TP. Hồ Chí Minh. Tác giả **Lê Thanh Tú**.

[Báo cáo IEEE hai cột (PDF)](report/ieee/paper.pdf) · [Mã LaTeX](report/ieee/paper.tex) · [Số liệu và hình vector](results/)

Đồ án tái lập tám kịch bản Hình 2–9 của bài báo [*Dual-hop Relaying Networks for Short-Packet URLLCs: Performance Analysis and Optimization*](https://doi.org/10.23919/JCN.2022.000020). Các phép tính gồm xấp xỉ chuẩn ở độ dài khối hữu hạn, tuyến tính hóa, Monte Carlo theo gói, phân tích tiệm cận, độ trễ, thông lượng hữu ích và tối ưu công suất hoặc vị trí relay.

## Chạy lại

Chạy các lệnh sau từ thư mục gốc với Python 3.11 trở lên.

```powershell
python -m venv .venv
.\.venv\Scripts\python -m pip install -r requirements.txt
.\.venv\Scripts\python -m src.experiments
.\.venv\Scripts\python -m src.verify
```

Mặc định mô phỏng một triệu gói tại mỗi điểm được chọn, với seed đầu `20261204`. Có thể chạy nhanh tại thư mục riêng bằng `python -m src.experiments --trials 10000 --output demo`. Các cột `mc_trials`, `mc_seed`, `mc_errors`, `mc_bler`, `mc_low95` và `mc_high95` lưu số mẫu, seed, số lỗi, ước lượng BLER và khoảng Wilson 95%. Giá trị rỗng biểu thị một điểm giải tích không lấy mẫu Monte Carlo. Điểm có 0 lỗi nằm trong CSV và được bỏ dấu trên trục log.

Biên dịch báo cáo bằng XeLaTeX với lớp `IEEEtran`, `fontspec`, Times New Roman, TeX Gyre Termes, TikZ, `graphicx`, `booktabs`, `amsmath`, `amssymb` và `hyperref`.

```powershell
Set-Location report\ieee
xelatex -halt-on-error -interaction=nonstopmode paper.tex
xelatex -halt-on-error -interaction=nonstopmode paper.tex
```

## Đối chiếu số liệu

- Hình 2–7 dùng độ lợi trung bình đơn vị ở hai chặng, phù hợp với các mốc BLER đọc từ Hình 3 và 5 của bài báo. `normalization.csv` ghi song song kết quả khi áp dụng luật suy hao với $D=1$ và $D=10$.
- Quy tắc XOR của FDF được dùng để đối chiếu hình gốc. SDF được dùng để đánh giá độ tin cậy gói và tính độ trễ kỳ vọng theo xác suất chuyển tiếp.
- Tại BLER $10^{-5}$, mức lợi SNR của tối ưu công suất là 2,13 và 2,26 dB. Tối ưu vị trí đạt 0,32 và 1,86 dB. Các ngưỡng SNR và hệ số tối ưu nằm trong `target_snr.csv`.
