# S2 · Kết quả và Phân tích (`2A202603727`)

## 1. Bảng dự đoán so với số đo thực tế (`n_workers = 8`)

| Workload | Executor | Dự đoán (`submission/s2/predictions.yaml`) | Thực tế (`results/s2/matrix.json`) | Thời gian đo | Giải thích chênh lệch |
|---|---|---:|---:|---:|---|
| **W1** (`route_cost`, Python thuần) | `threads` | 1.0× | **0.93×** | 1.95 s (vs 1.81 s) | Khớp dự đoán: GIL chặn không cho 2 thread chạy bytecode Python song song, cộng thêm chi phí chuyển ngữ cảnh nên chậm hơn tuần tự một chút. |
| **W1** (`route_cost`, Python thuần) | `processes` | 6.0× | **2.08×** | 0.87 s | **Đoán cao hơn thực tế:** Trên Windows dùng `spawn`, chi phí khởi tạo 8 process mới, import lại module và pickle dữ liệu mất một phần đáng kể thời gian (~0.5–0.6 s) so với tổng thời gian tính thuần 1.81 s. |
| **W1** (`route_cost`, Python thuần) | `async` | 1.0× | **0.93×** | 1.96 s | Khớp dự đoán: `async` chạy trên một event loop đơn luồng, không tăng tốc tác vụ CPU thuần. |
| **W2** (`checksum`, `sha256` 160 MB) | `threads` | 6.5× | **7.66×** | 0.17 s (vs 1.32 s) | Rất sát (thậm chí tốt hơn dự đoán): thư viện C `hashlib.sha256` nhả GIL khi băm khối lớn, và thread dùng chung bộ nhớ nên hầu như không tốn overhead khởi tạo. |
| **W2** (`checksum`, `sha256` 160 MB) | `processes` | 6.0× | **1.84×** | 0.71 s | **Đoán cao hơn thực tế:** Dù 8 process băm song song nhanh (~0.17 s tính toán), chi phí `spawn` 8 process trên Windows + truyền tham số/kết quả chiếm ~0.54 s nên speed-up tổng thể bị kéo xuống 1.84×. |
| **W2** (`checksum`, `sha256` 160 MB) | `async` | 1.0× | **1.01×** | 1.30 s | Khớp dự đoán: hàm băm đồng bộ chạy tuần tự trong một luồng event loop. |
| **W3** (`remote_call`, IO 60 ms) | `threads` | 7.5× | **7.39×** | 0.87 s (vs 6.44 s) | Khớp dự đoán: khi chờ socket I/O, Python nhả GIL nên 8 thread chờ song song gần tối đa 8×. |
| **W3** (`remote_call`, IO 60 ms) | `processes` | 6.5× | **4.92×** | 1.31 s | Chậm hơn dự đoán một chút do thời gian `spawn` 8 process trên Windows (~0.4–0.5 s) cộng vào tổng thời gian 6.44 s. |
| **W3** (`remote_call`, IO 60 ms) | `async` | 7.8× | **6.93×** | 0.93 s | Gần khớp dự đoán: `asyncio` + `Semaphore(8)` ghép kênh I/O hiệu quả trên 1 luồng mà không cần tạo thread/process; chênh nhẹ do overhead lập lịch event loop và HTTP client trên Windows. |

---

## 2. Định luật Amdahl cho W1 (`processes`, `n = 1, 2, 4, 8`)

Số đo từ `results/s2/scale_w1_processes.json`:

| `n` (processes) | Thời gian (s) | Speed-up đo `S(n)` | Hiệu suất `S(n)/n` |
|---:|---:|---:|---:|
| 1 | 2.237 s | 1.00× | 100% |
| 2 | 1.350 s | 1.66× | 83% |
| 4 | 0.940 s | 2.38× | 59% |
| 8 | 0.852 s | 2.63× | 33% |

- Fit theo định luật Amdahl $S(n) = \frac{1}{s + (1 - s)/n}$ (hồi quy bình phương tối thiểu trên $1/S(n) - 1/n = s(1 - 1/n)$):
  - **`s ≈ 0.2555` (~25.6% phần không song song được)**.
- **Ý nghĩa:** Với workload ngắn (~2.2 s) chạy bằng `spawn` trên Windows, khoảng **25.6%** tổng thời gian đến từ các phần không thể song song hóa (khởi động Python worker mới, import module, tuần tự hóa/pickle task và gom kết quả ở process cha). Do đó, ngay cả khi tăng số worker lên vô hạn ($n \to \infty$), speed-up lý thuyết tối đa chỉ đạt $1/s \approx \mathbf{3.91\times}$; từ $n = 4$ lên $n = 8$, hiệu suất giảm mạnh từ 59% xuống 33%.

---

## 3. So sánh Autoscaler: `policy_cpu` vs `policy_queue`

Chạy mô phỏng trên `results/s2/autoscale_cpu_sim.json` và `results/s2/autoscale_queue_sim.json` (cùng trace `seed = 1051`, `cold_s = 0.15 s` từ `results/s1.json`, tổng `1,611` tác vụ):

| Chỉ số | `policy_cpu` (HPA theo CPU) | `policy_queue` (theo hàng đợi) | Nhận xét |
|---|---:|---:|---|
| **p95 wait (SLO = 2.0 s)** | **122.0 s** | **2.0 s** | `policy_queue` đạt đúng SLO 2.0 s; `policy_cpu` vi phạm nặng. |
| **SLO violation rate** | 94.04% | **0.06%** | `policy_queue` giảm tỷ lệ trễ từ 94% xuống gần 0%. |
| **Late task-seconds** | 96,621.0 s | **1.0 s** | Hàng đợi của `policy_cpu` phình tới >1,000 tác vụ vì không scale. |
| **Worker-seconds** | 205.0 | 315.0 | `policy_queue` tốn thêm 110 worker-seconds để đáp ứng tải đỉnh. |
| **Tổng chi phí (`cost`)** | **19,529.2** | **315.2** | `policy_queue` rẻ hơn **~62×** tổng chi phí phạt + tài nguyên. |
| **Scale changes** | 0 | 6 | `policy_cpu` giữ nguyên 1 worker suốt toàn bộ trace. |

- **Vì sao `policy_cpu` thất bại trên workload IO-bound?** Mỗi worker IO-bound khi bận 100% chỉ sử dụng khoảng **15% CPU** (`CPU_PER_BUSY = 0.15`), luôn thấp hơn nhiều so với ngưỡng mục tiêu `0.60` của `policy_cpu`. Do đó `policy_cpu` không bao giờ kích hoạt scale-up dù hàng đợi đã vượt quá 1,000 tác vụ.
- **Cơ chế của `policy_queue` (`lab/s2/policy.py`):** Tính số worker cần thiết trực tiếp từ độ sâu hàng đợi (`obs.waiting + obs.running`) chia cho năng lực xử lý trong cửa sổ SLO (`obs.capacity * 2.0`), tính cả số worker đang `starting` (`cur = obs.ready + obs.starting`) để tránh cấp phát trùng, bỏ qua các gai tải nhỏ mà worker hiện tại tự xả được, và dùng cửa sổ cooldown theo `obs.cold_s` khi scale-down để không bị trả giá cold start lặp lại. Trên bộ seed công khai của `run.py grade` (với `T_cold` từ 10 s đến 40 s), chi phí của `policy_queue` đạt `0.52× – 0.81×` so với policy tham chiếu.
