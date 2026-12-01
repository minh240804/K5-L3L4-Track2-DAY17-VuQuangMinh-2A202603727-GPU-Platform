# S1 · Nhật ký tối ưu (`2A202603727`)

## 0. Baseline (`--tag baseline`)

- **Số liệu profile (`results/s1/profile_baseline_summary.json`):**
  - `waiting for data`: `4.18 ms / step`
  - `move+compute`: `18.31 ms / step` (~81.4% thời gian mỗi step nằm ở phần di chuyển + tính toán trên GPU)
- **Số liệu benchmark (`results/s1/bench_baseline.json`):**
  - **Train:** `686 img/s` (`14.57 s/epoch`, `625 steps` với `BATCH_SIZE = 16`)
  - **Infer:** `1812 img/s`, `p50 = 4.25 ms`, `p95 = 6.27 ms`, `cold_start = 0.14 s`, `agreement = 1.000`
- **Nhận định nút thắt ban đầu:**
  - `move+compute` lớn gấp ~4.4 lần `waiting for data` vì `BATCH_SIZE = 16` quá nhỏ so với 8 GB VRAM của RTX 4060 (lãng phí SM và tốn overhead launch kernel tới 625 lần/epoch), chạy FP32 chưa tận dụng Tensor Cores (`sm_89`), và `train_one_epoch` gọi `loss.item()` mỗi step gây đồng bộ CPU–GPU liên tục.
  - Ngoài ra, ở tầng dữ liệu, `ParcelImages.__getitem__` dùng PIL resize từng ảnh 32×32 → 64×64 trên CPU và đẩy `float32` qua PCIe (tốn gấp 4 lần băng thông so với `uint8`).

---

## 1. Tag `batch128` — Tối ưu #1: Tăng batch size (`BATCH_SIZE = 128`, `INFER_BATCH = 128`)

- **Nút thắt mình thấy:** `move+compute` (`18.31 ms`) chiếm đa số thời gian với `BATCH_SIZE = 16` (625 steps/epoch), GPU RTX 4060 (8 GB VRAM) chưa được lấp đầy.
- **Mình đổi gì:** Tăng `BATCH_SIZE = 128` và `INFER_BATCH = 128` trong `lab/s1/pipeline.py`.
- **Số trước / sau (`results/s1/bench_batch128.json`):**
  - Train: `686 img/s` (`14.57 s`) → **`2392 img/s` (`4.18 s`, 3.49×)**
  - Infer: `1812 img/s` (`p95 = 6.27 ms`, `cold = 0.14 s`) → **`3820 img/s` (`p95 = 6.36 ms`, `cold = 0.15 s`, 2.11×, `agreement = 1.000`)**
- **Vì sao:** Batch lớn hơn giảm số lần launch kernel từ 625 xuống 79 steps/epoch, giảm số lần gọi `loss.item()` đồng bộ CPU–GPU, và tăng mức độ song song trên các SM của GPU.

---

## 2. Tag `workers4` — Thay đổi không giúp ích: Tăng `NUM_WORKERS = 4`

- **Nút thắt mình thấy:** Kiểm chứng xem tăng số worker đọc dữ liệu có giúp giảm `waiting for data` nữa hay không.
- **Mình đổi gì:** Đổi `NUM_WORKERS = 4` trong `lab/s1/pipeline.py` (giữ `BATCH_SIZE = 128`).
- **Số trước / sau (`results/s1/bench_workers4.json`):**
  - Train: `2392 img/s` (`4.18 s`) → **`468 img/s` (`21.36 s`, 0.68× so với baseline)**
  - Infer: `3820 img/s` (`p95 = 6.36 ms`, `cold = 0.15 s`) → **`116 img/s` (`p95 = 98.14 ms`, `cold = 15.76 s`, 0.06× so với baseline, `agreement = 1.000`)**
- **Vì sao (giải thích bằng số đo):** Trên Windows dùng cơ chế `spawn`, mỗi lần tạo `DataLoader` với `NUM_WORKERS = 4` phải khởi động 4 tiến trình Python mới, import lại PyTorch/torchvision và load lại file `cifar10k.npz` (~30 MB, 10k ảnh) trong từng worker. Chi phí `spawn` khiến `cold_start` tăng vọt từ **0.15 s lên 15.76 s** (>100×) và thời gian epoch tăng gấp 5 lần (`4.18 s → 21.36 s`). → **Hoàn nguyên `NUM_WORKERS = 0`** trước khi làm bước tối ưu tiếp theo.

---

## 3. Tag `amp_fp16` — Tối ưu #2: Mixed Precision (AMP `fp16`)

- **Nút thắt mình thấy:** GPU RTX 4060 (`sm_89`) có Tensor Cores cho FP16 nhưng đang tính toán hoàn toàn ở FP32.
- **Mình đổi gì:** Bật `torch.amp.autocast("cuda", dtype=torch.float16)` + `torch.amp.GradScaler("cuda")` trong `train_one_epoch`, và dùng `model.half()` + `x.half()` cho inference trên CUDA.
- **Số trước / sau (`results/s1/bench_amp_fp16.json`):**
  - Train: `2392 img/s` (`4.18 s`) → **`2041 img/s` (`4.90 s`, 2.97× so với baseline)**
  - Infer: `3820 img/s` (`p95 = 6.36 ms`) → **`3760 img/s` (`p95 = 6.90 ms`, `cold = 0.17 s`, 2.07× so với baseline, `agreement = 0.999`)**
- **Vì sao:** Khi chỉ bật `amp_fp16` mà vẫn giữ tiền xử lý PIL trên CPU và `loss.item()` mỗi step, phần tính toán trên GPU đã rất nhanh khiến **CPU tiền xử lý (PIL resize từng ảnh) + đồng bộ + overhead `GradScaler`** trở thành nút thắt chi phối hoàn toàn, nên throughput chưa tăng thêm cho tới khi giải phóng nút thắt CPU/PCIe ở bước 4.

---

## 4. Tag `gpu_preproc` — Tối ưu #3: Tiền xử lý trên GPU + truyền `uint8` + giảm sync `.item()`

- **Nút thắt mình thấy:** `ParcelImages.__getitem__` dùng PIL resize từng ảnh 32×32 → 64×64 trên CPU rồi chuyển sang `float32` mới gửi qua PCIe; đồng thời `train_one_epoch` gọi `loss.item()` mỗi step.
- **Mình đổi gì:** Trả về tensor `uint8` `(3, 32, 32)` trực tiếp từ `ParcelImages` (bỏ PIL resize ở CPU), bật `pin_memory=True` cho `DataLoader`, đẩy `non_blocking=True` lên GPU rồi thực hiện `F.interpolate(..., size=(64, 64), mode="bilinear", antialias=True)` + chuẩn hóa trên GPU; đồng thời giữ `loss.detach()` trên GPU và chỉ gọi `.cpu()` một lần ở cuối epoch.
- **Số trước / sau (`results/s1/bench_gpu_preproc.json`):**
  - Train: `2041 img/s` (`4.90 s`) → **`3678 img/s` (`2.72 s`, 5.36× so với baseline)**
  - Infer: `3760 img/s` (`p95 = 6.90 ms`, `cold = 0.17 s`) → **`15645 img/s` (`p50 = 5.95 ms`, `p95 = 12.34 ms`, `cold = 0.15 s`, 8.63× so với baseline, `agreement = 0.998`)**
- **Vì sao:** Truyền `uint8` 32×32 qua PCIe nhẹ hơn `float32` 64×64 tới **16 lần**, giải phóng CPU khỏi việc resize từng ảnh PIL và bỏ các điểm nghẽn đồng bộ `.item()`, giúp AMP FP16 phát huy tối đa sức mạnh Tensor Cores trên RTX 4060.

---

## 5. Tổng kết & Export (`results/s1.json`)

- Lượt chọn export (`python run.py s1 export --tag gpu_preproc`):
  - `X_gpu_img_s`: `15645.49 img/s`
  - `batch`: `128`
  - `p50_ms`: `5.95 ms`, `p95_ms`: `12.34 ms`
  - `T_cold_s`: `0.15 s`
