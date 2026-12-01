# S1 · Nhật ký tối ưu (`2A202603727`)

## 0. Baseline (`--tag baseline`)

- **Số liệu profile (`results/s1/profile_baseline_summary.json`):**
  - `waiting for data`: `4.18 ms / step`
  - `move+compute`: `18.31 ms / step` (~81.4% thời gian mỗi step nằm ở phần di chuyển + tính toán trên GPU)
- **Số liệu benchmark (`results/s1/bench_baseline.json`):**
  - **Train:** `686 img/s` (`14.57 s/epoch`, `625 steps` với `BATCH_SIZE = 16`)
  - **Infer:** `1812 img/s`, `p50 = 4.25 ms`, `p95 = 6.27 ms`, `cold_start = 0.143 s`, `agreement = 1.000`
- **Nhận định nút thắt ban đầu:**
  - `move+compute` lớn gấp ~4.4 lần `waiting for data` vì `BATCH_SIZE = 16` quá nhỏ so với 8 GB VRAM của RTX 4060 (lãng phí SM và tốn overhead launch kernel tới 625 lần/epoch), chạy FP32 chưa tận dụng Tensor Cores (`sm_89`), và `train_one_epoch` gọi `loss.item()` mỗi step gây đồng bộ CPU–GPU liên tục.
  - Ngoài ra, ở tầng dữ liệu, `ParcelImages.__getitem__` dùng PIL resize từng ảnh 32×32 → 64×64 trên CPU và đẩy `float32` qua PCIe (tốn gấp 4 lần băng thông so với `uint8`).

---

## 1. Tag `batch128` — Tối ưu #1: Tăng batch size (`BATCH_SIZE = 128`, `INFER_BATCH = 128`)

- **Nút thắt mình thấy:** `move+compute` (`18.31 ms`) chiếm đa số thời gian với `BATCH_SIZE = 16` (625 steps/epoch), GPU RTX 4060 (8 GB VRAM) chưa được lấp đầy.
- **Mình đổi gì:** Tăng `BATCH_SIZE = 128` và `INFER_BATCH = 128` trong `lab/s1/pipeline.py` (chỉ sửa đúng 1 yếu tố này).
- **Số trước / sau:**
  - Train: `686 img/s` (`14.57 s`) → `2392` img/s (`4.18` s)
  - Infer: `1812 img/s` (`p95 = 6.27 ms`) → `3819` img/s (`p95 = 6.36` ms, `agreement = true`)
- **Vì sao:** Batch lớn hơn giảm số lần launch kernel từ 625 xuống 79 steps/epoch, giảm số lần gọi `loss.item()` đồng bộ CPU–GPU, và tăng mức độ song song trên các SM của GPU. *(Lưu ý đánh đổi: throughput tăng nhưng p95 latency mỗi batch cũng tăng theo kích thước batch).*