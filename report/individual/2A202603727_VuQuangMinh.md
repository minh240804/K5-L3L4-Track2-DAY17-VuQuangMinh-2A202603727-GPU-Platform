# Báo cáo cá nhân · Lab 17

## 1. Thông tin học viên

- Họ và tên: Vũ Quang Minh
- MSSV: 2A202603727
- Lớp: L3B
- Email: vuquangminh240804@gmail.com
- Link repo bài nộp: https://github.com/minh240804/K5-L3L4-Track2-DAY17-VuQuangMinh-2A202603727-GPU-Platform.git
- Ngày học Day17 theo lịch lớp: 01/12
- Môi trường S1 và laptop S2: Windows 10/11 (AMD64, 16 CPU cores), Python 3.11.9 (`.venv`), GPU `NVIDIA GeForce RTX 4060 Laptop GPU` (8188 MiB, `sm_89`, Driver `610.74`), PyTorch `2.11.0+cu128`, cuDNN `91900` ([env.json](../../results/env.json), [local.json](../../results/local.json)).
- Nguồn S1: Số đo thật trên GPU local (`RTX 4060 Laptop GPU`, `valid: true`), không dùng fixture dự phòng.

## 2. Tóm tắt cách làm

Bài lab đi theo chuỗi từ phần cứng đến hệ thống phân tán và thiết kế scale:
1. **CP1 (Chuẩn bị):** Thiết lập `.venv` Python 3.11.9 hỗ trợ CUDA 12.8, kiểm tra `check env`, tải dữ liệu `cifar10k.npz` và kiểm tra `check local` (`spawn_ok: true`, `io_ok: true`, `suggested_n_workers: 8`).
2. **CP2 (S1 — Một GPU):** Profile `baseline` để tách thời gian chờ dữ liệu (`4.18 ms`) và tính toán (`18.31 ms`), tối ưu tuần tự từng yếu tố trong [pipeline.py](../../lab/s1/pipeline.py) (`batch128`, thử nghiệm `workers4` không hiệu quả, `amp_fp16`, `gpu_preproc`) và export lượt tốt nhất (`gpu_preproc`).
3. **CP3–CP4 (S2 — Cụm worker):** Ghi dự đoán trước khi đo `matrix`, sửa lỗi `spawn` và `pickle`/`async` trong [demo_spawn.py](../../lab/s2/demo_spawn.py) và [executors.py](../../lab/s2/executors.py), đo scaling W1 (`n = 1, 2, 4, 8`), sửa lỗi chia shard trong [shard.py](../../lab/s2/shard.py), và cài đặt `policy_queue` trong [policy.py](../../lab/s2/policy.py).
4. **CP5 (S3 — Thiết kế scale 100×):** Thiết kế hệ thống **LogiX-VN Smart Parcel Classifier** phục vụ 100 trạm (`peak_rps = 1,500`, `slo_p95_ms = 200`) dựa trực tiếp trên số đo thật từ S1 và S2, kèm 3 file Kubernetes manifest và 3 kịch bản xử lý sự cố.

Đã hoàn thành đầy đủ **CP1 → CP5** (`14/14` trên `run.py status`, `22/22` trên `run.py s3 check`). Phần bonus YOLOX và stretch S2 chưa thực hiện do tập trung hoàn thiện phần lõi.

## 3. Kết quả và bằng chứng

### S1 — GPU

- Phân tích stack & câu hỏi: [STACK.md](../../submission/s1/STACK.md)
- Nhật ký tối ưu & giải thích: [OPTIMISE.md](../../submission/s1/OPTIMISE.md)
- Kết quả export: [s1.json](../../results/s1.json)
- Các lượt đo raw:
  - Profile: [profile_baseline_summary.json](../../results/s1/profile_baseline_summary.json) (`waiting for data: 4.18 ms`, `move+compute: 18.31 ms`)
  - Baseline (`baseline`): [bench_baseline.json](../../results/s1/bench_baseline.json) — Train `686 img/s` (`14.57 s`), Infer `1812 img/s` (`p95 = 6.27 ms`, `cold = 0.14 s`)
  - Tối ưu #1 (`batch128`): [bench_batch128.json](../../results/s1/bench_batch128.json) — Train `2392 img/s` (`3.49×`), Infer `3820 img/s` (`2.11×`, `agreement = 1.000`)
  - Thử nghiệm không giúp ích (`workers4`): [bench_workers4.json](../../results/s1/bench_workers4.json) — Train `468 img/s` (`0.68×`), Infer `116 img/s` (`0.06×`, `cold = 15.76 s`) do chi phí `spawn` 4 process trên Windows và load lại `cifar10k.npz` vượt xa lợi ích trên tập dữ liệu 30 MB đã nằm trong RAM.
  - Tối ưu #2 (`amp_fp16`): [bench_amp_fp16.json](../../results/s1/bench_amp_fp16.json) — Train `2041 img/s`, Infer `3760 img/s` (`agreement = 0.999`)
  - Tối ưu #3 — **lượt được export** (`gpu_preproc`): [bench_gpu_preproc.json](../../results/s1/bench_gpu_preproc.json) — Train `3678 img/s` (`2.72 s`, **5.36×**), Infer `15645 img/s` (`p50 = 5.95 ms`, `p95 = 12.34 ms`, `cold = 0.15 s`, **8.63×**, `agreement = 0.998`).

### S2 — Cụm worker

- Dự đoán ban đầu (lưu trước khi chạy `matrix`, `n_workers = 8`): [predictions.yaml](../../submission/s2/predictions.yaml)
- Phân tích chi tiết: [FINDINGS.md](../../submission/s2/FINDINGS.md)
- Kết quả export tổng hợp: [s2.json](../../results/s2.json)
- Bằng chứng từng phần:
  - Spawn: `python run.py s2 spawn` chạy sạch với `if __name__ == "__main__":`
  - Matrix 12/12 ô: [matrix.json](../../results/s2/matrix.json) (`W1 processes: 2.08×`, `W2 threads: 7.66×`, `W3 threads: 7.39×`, `W3 async: 6.93×`)
  - Scaling W1 (`n=1,2,4,8`): [scale_w1_processes.json](../../results/s2/scale_w1_processes.json) (`1.00×, 1.66×, 2.38×, 2.63×` → hệ số Amdahl **`s ≈ 0.2555`**)
  - Shard: [shard.json](../../results/s2/shard.json) (`6000/6000` kiện xử lý đúng 1 lần, `duplicates = 0`, `missing = 0`, `imbalance = 1.03×`)
  - Autoscaler: [autoscale_cpu_sim.json](../../results/s2/autoscale_cpu_sim.json) (`p95 wait = 122.0 s`, `cost = 19,529.2`) vs [autoscale_queue_sim.json](../../results/s2/autoscale_queue_sim.json) (`p95 wait = 2.0 s`, `cost = 315.2`, rẻ hơn `0.52×–0.81×` so với policy tham chiếu trên bộ seed công khai).

### S3 — Thiết kế scale

- Ứng dụng chọn: **LogiX-VN Smart Parcel Classifier (100× Scale)**
- Thông số định lượng & sizing: [design.yaml](../../submission/s3/design.yaml)
- Tài liệu trả lời 8 câu hỏi: [DESIGN.md](../../submission/s3/DESIGN.md)
- Manifests Kubernetes:
  - [01-gpu-classifier-deployment.yaml](../../submission/s3/manifests/01-gpu-classifier-deployment.yaml) (`Deployment` + `Service`, `nvidia.com/gpu: 1`, `readinessProbe /readyz`)
  - [02-api-gateway-deployment.yaml](../../submission/s3/manifests/02-api-gateway-deployment.yaml) (`Deployment` + `Service`, `readinessProbe /healthz`)
  - [03-keda-scaledobject.yaml](../../submission/s3/manifests/03-keda-scaledobject.yaml) (KEDA `ScaledObject` theo `queue_depth` Redis)

## 4. Quyết định kỹ thuật

- **Quyết định giữ `NUM_WORKERS = 0` và chuyển tiền xử lý lên GPU (`gpu_preproc`):** Khi bật `amp_fp16` đơn lẻ, tốc độ không tăng thêm so với `batch128` (`2041` vs `2392 img/s`) vì CPU resize PIL và đồng bộ `.item()` đã trở thành nút thắt mới. Chuyển dataset về `uint8` 32×32 (`pin_memory=True`, `non_blocking=True`) và resize/normalize trên GPU giúp train tăng lên `3678 img/s` và infer tăng lên `15645 img/s`.
- **Quyết định chọn `queue_depth` thay cho CPU để autoscale tầng GPU & IO:** Số đo S2 cho thấy worker IO-bound chỉ đạt tối đa `15%` CPU khi bão hòa, khiến `policy_cpu` không scale và làm `p95_wait` lên `122.0 s`. `policy_queue` giải quyết triệt để vấn đề này (`p95_wait = 2.0 s`).
- **Con số bảo vệ trong vấn đáp:** **`X_gpu = 15,645.49 img/s`** (đo tại `results/s1/bench_gpu_preproc.json` ở `batch=128`, đơn vị `images/second`, với `p95 = 12.34 ms`, `agreement = 0.998`). Trong S3, để giữ micro-batch nhỏ (`<= 32`) và trừ hao độ trễ mạng/dynamic batching nhằm bảo vệ SLO end-to-end `200 ms`, thiết kế chỉ lấy mức bền vững an toàn **`X = 600 req/s`** mỗi GPU replica (`replicas_peak = ceil(1500 / (600 * 0.7)) = 4`). Nếu nâng `X` lên `1200 req/s` (batch lớn hơn), số GPU peak giảm từ `4` xuống `2` nhưng `p95` độ trễ chờ gom batch sẽ tăng.

## 5. Khó khăn và cách xử lý

1. **Xung đột môi trường Python 3.14 và PyTorch CUDA trên Windows:** Ban đầu `.venv` tạo nhầm bằng Python 3.14 trong khi thư viện `numpy`/`torch` biên dịch cho `cp311`, gây lỗi `ImportError` khi `check env` (`torch: null`). Đã tạo lại `.venv` sạch bằng Python `3.11.9` và cài `torch 2.11.0+cu128`, sau đó `check env` nhận đầy đủ RTX 4060.
2. **Lỗi `libkineto` không mở được file trace khi chạy `s1 profile --tag baseline` đầu tiên:** Do `lab/s1/bench.py` (`FROZEN`) chưa tạo sẵn thư mục `results/s1/` trong hàm `profile()`. Đã tạo trước thư mục `results/s1` bằng PowerShell trước khi chạy lại `profile` và ghi nhận thành công `profile_baseline_summary.json`.

## 6. Tự đánh giá

- **Đối chiếu CP1–CP5:** Hoàn thành toàn bộ `14/14` mục trên `python run.py status` và `22/22` kiểm tra tính nhất quán trên `python run.py s3 check`.
- **Kết quả `python run.py grade`:** Đạt **`67/67` điểm phần script ước tính** (`S1: 25/25`, `S2: 30/30`, `S3 consistency: 12/12`). Điểm chính thức còn phụ thuộc vào **`33` điểm đánh giá nội dung thiết kế, phân tích và vấn đáp của TA** theo [RUBRIC.md](../../RUBRIC.md).
- **Sử dụng công cụ AI:** Có sử dụng trợ lý AI hỗ trợ kiểm tra lỗi môi trường, gợi ý cấu trúc tối ưu S1, triển khai hàm trong S2 và kiểm tra tính nhất quán S3; toàn bộ các lệnh đo (`check env`, `check local`, `s1 profile/bench/report/export`, `s2 spawn/matrix/scale/shard/autoscale/export`, `s3 check`, `status`, `grade`) đều được chạy trực tiếp trên máy cá nhân để đối chiếu số liệu thật.

## 7. Tài liệu tham khảo

- Tài liệu hướng dẫn trong repo: [docs/README.md](../../docs/README.md), [docs/setup.md](../../docs/setup.md), [docs/s1-gpu.md](../../docs/s1-gpu.md), [docs/s2-cluster.md](../../docs/s2-cluster.md), [docs/s3-design.md](../../docs/s3-design.md).
- Dữ liệu CIFAR-10 chuẩn bị qua `torchvision.datasets.CIFAR10` (seed 17) thành `data/cifar10k.npz`.
- Tài liệu chính thức PyTorch AMP (`torch.amp.autocast`, `GradScaler`), Python `multiprocessing` (`spawn`), `asyncio` và Kubernetes / KEDA `ScaledObject`.
