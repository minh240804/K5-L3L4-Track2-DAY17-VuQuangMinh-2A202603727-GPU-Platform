# LogiX-VN Smart Parcel Classifier · Thiết kế Scale 100× (`2A202603727`)

## 1. Ứng dụng và tải

- **Ứng dụng:** Dịch vụ phân loại ảnh kiện hàng thời gian thực cho băng chuyền tự động tại **100 trạm phân loại LogiX-VN** trên toàn quốc (mở rộng từ 1 trạm thử nghiệm chạy ResNet-18 FP16 ở Phần ①).
- **Luồng 1 request:** Camera tại băng chuyền chụp ảnh kiện hàng → gửi HTTP POST tới `api-gateway-preproc` → đẩy vào hàng đợi (Redis/NATS) → `parcel-classifier-gpu` gom micro-batch (`batch <= 32–128`), resize/normalize trên GPU và suy luận ResNet-18 FP16 → trả nhãn về cổng gạt cơ khí; đồng thời 20% ảnh có độ tin cậy thấp được gửi bất đồng bộ tới `audit-log-worker` để kiểm tra và lưu trữ.
- **Giả định tải:**
  - 1 trạm hiện tại xử lý trung bình ~3 req/s và cao điểm ~15 req/s. Khi mở rộng **100×** (100 trạm):
  - **$\lambda_{\text{peak}} = 1,500\text{ req/s}$**, trung bình ngày $\approx 300\text{ req/s}$ (**`peak_to_avg = 5.0`** vào khung giờ cao điểm buổi tối 18:00–24:00).
  - **SLO end-to-end:** `p95 <= 200 ms` (vì kiện hàng di chuyển trên băng chuyền chỉ có tối đa ~250 ms trước khi tới cần gạt).

---

## 2. Nút thắt nằm ở đâu, và bạn biết bằng cách nào

- **Tầng GPU (`parcel-classifier-gpu`, GPU-bound):** Ở S1, baseline FP32 chỉ đạt `1,812 img/s` (`p95 = 6.27 ms`) do batch nhỏ và tiền xử lý PIL trên CPU; sau khi tối ưu (`gpu_preproc` + AMP FP16 + `uint8` PCIe), 1 GPU RTX 4060 đạt **`X_gpu = 15,645.49 img/s`** (`p50 = 5.95 ms`, `p95 = 12.34 ms`, `T_cold_model = 0.1471 s`). Tuy nhiên nếu không gom batch hoặc để CPU resize ảnh, CPU và PCIe sẽ nghẽn trước khi GPU chạy hết công suất.
- **Tầng Gateway (`api-gateway-preproc`, IO-bound):** Chủ yếu chờ mạng và hàng đợi. Kết quả W3 ở S2 cho thấy `threads` (`7.39×`) và `async` (`6.93×`) giải quyết tốt IO-bound mà không cần spawn nhiều process.
- **Tầng Audit (`audit-log-worker`, CPU-bound):** Băm/kiểm tra dữ liệu và lưu log; theo S2 `scale_w1_processes`, đường scaling Python `processes` có phần tuần tự **`s ≈ 0.2555`** (hiệu suất giảm còn 33% ở `n = 8`), nên ưu tiên chạy tác vụ nhẹ qua thư viện C nhả GIL (`threads` đạt `7.66×` ở W2) hoặc giới hạn `<= 4` process mỗi pod.

---

## 3. Sizing (theo `submission/s3/design.yaml`)

Công thức: $\text{replicas}_{\text{peak}} = \lceil \lambda \cdot \text{share} / (X \cdot \rho) \rceil$, Little's Law $L = \lambda \cdot W$.

| Tầng | Bound | $\lambda \cdot \text{share}$ | $X$ (req/s) | $\rho$ | Replicas (min / peak) | $W$ (s) | $L = \lambda W$ | $T_{\text{cold}}$ (s) | Headroom $\lambda \cdot T_{\text{cold}}$ |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `api-gateway-preproc` | IO | 1,500 | 400 | 0.75 | 2 / **5** | 0.020 | 30.0 | 3.0 | 4,500 req |
| `parcel-classifier-gpu` | GPU | 1,500 | 600* | 0.70 | 1 / **4** | 0.025 | 37.5 | 15.0 | 22,500 req |
| `audit-log-worker` | CPU | 300 | 150 | 0.80 | 1 / **3** | 0.050 | 15.0 | 2.0 | 600 req |

*\*Ghi chú về $X_{\text{gpu}} = 600\text{ req/s}$:* Dù S1 đo được `15,645 img/s` ở `batch=128` (`p95 = 12.34 ms`), ở môi trường serving thực tế cần giới hạn micro-batch nhỏ hơn (`<= 32`) để tránh chờ gom batch quá lâu và cộng thêm chi phí decode/mạng nhằm giữ `W = 25 ms` (an toàn cho SLO `200 ms`).

---

## 4. Kiến trúc

```mermaid
flowchart LR
  C["100 Trạm Camera<br/>(peak 1,500 req/s)"] --> G["api-gateway-preproc<br/>Deployment · concurrency (2–5 pods)"]
  G -->|"enqueue uint8 frame"| Q["Redis / NATS Queue"]
  Q -->|"pull micro-batch"| M["parcel-classifier-gpu<br/>Deployment · KEDA queue_depth (1–4 GPU pods)"]
  M -->|"nhãn < 25ms"| G
  M -.->|"20% low-confidence"| A["audit-log-worker<br/>Deployment · queue_depth (1–3 pods)"]
```

- **Tại sao không scale theo CPU ở tầng GPU và Gateway?** Theo bằng chứng S2 (`results/s2.json`), worker IO-bound hoặc chờ GPU chỉ sử dụng ~15% CPU khi bận 100%, nên `policy_cpu` giữ nguyên 1 worker khiến `p95_wait` vọt lên **`122.0 s`**. Trong khi đó, `policy_queue` giữ `p95_wait = 2.0 s` — do đó tầng `parcel-classifier-gpu` và `audit-log-worker` bắt buộc scale theo **`queue_depth`** (KEDA).

---

## 5. GPU: loại nào, bao nhiêu, chia sẻ thế nào

- **Loại & số lượng:** **1–4 GPU NVIDIA L4 (24 GB VRAM)** (hoặc RTX 4060/T4 tương đương).
- **Cơ chế chia sẻ:** **Dedicated (`1` GPU / pod)** thay vì time-slicing hay MPS. Lý do: bài toán cần SLO `p95 <= 200 ms` cho băng chuyền cơ khí; chạy chung GPU qua time-slicing làm tăng tail latency (p95) do tranh chấp context-switch, trong khi 1 pod L4 riêng biệt giá chỉ `$0.70/giờ` đã xử lý gọn tải thấp điểm.
- **Multi-team & Quota:** Nếu dùng chung cluster với team training, phân tách bằng **Kueue `ClusterQueue` / `ResourceQuota`**: cấp `guaranteed = 2 GPUs` cho `prod-serving` (ưu tiên cao, không bị preempt), phần GPU dư cho `batch-training` mượn với cơ chế preemption.

---

## 6. Manifest (`submission/s3/manifests/`)

Đã tạo 3 file YAML hợp lệ:
- `01-gpu-classifier-deployment.yaml`: `Deployment` + `Service` cho `parcel-classifier-gpu`, khai báo `nvidia.com/gpu: 1` (số nguyên) và `readinessProbe` kiểm tra `/readyz` (chỉ pass sau khi load model FP16 + chạy warmup thành công).
- `02-api-gateway-deployment.yaml`: `Deployment` + `Service` cho `api-gateway-preproc` với `readinessProbe` `/healthz`.
- `03-keda-scaledobject.yaml`: `ScaledObject` của KEDA scale `parcel-classifier-gpu` từ `1` đến `4` replicas dựa trên `queue_depth`.

---

## 7. Khi nó hỏng (3 tình huống riêng của ứng dụng)

1. **Tải tăng đột biến 3× giờ cao điểm làm hàng đợi phình, dynamic batching vượt SLO 200 ms:**
   - *Phát hiện:* Cảnh báo `queue_depth > 75` (`> 2 × L_gpu`) hoặc `gpu_tier_p95_wait_ms > 50 ms`.
   - *Phản ứng:* KEDA scale-up `parcel-classifier-gpu` ngay lập tức, tự động giảm `max_batch_wait_ms` xuống `5 ms` và chuyển bớt nhánh phụ sang hàng đợi chậm.
2. **Pod GPU mới khởi động chưa warmup xong đã nhận request hoặc gặp CUDA OOM:**
   - *Phát hiện:* `readinessProbe /readyz` fail hoặc metric `cuda_oom_errors_total > 0`.
   - *Phản ứng:* Kubernetes giữ pod ngoài Service Endpoints cho đến khi warmup pass thành công; giới hạn cứng `INFER_BATCH <= 128`.
3. **Camera trạm gửi frame ảnh lỗi (0 byte / sai định dạng) làm kẹt tiền xử lý batch:**
   - *Phát hiện:* `gateway_decode_error_rate > 1%` theo từng `station_id`.
   - *Phản ứng:* `api-gateway-preproc` loại bỏ frame lỗi trước khi đẩy vào queue GPU và trả mã `MANUAL_SORT` để gạt kiện hàng sang nhánh kiểm tra thủ công.

---

## 8. Chi phí và phương án rẻ hơn

- **Chi phí hiện tại (NVIDIA L4 @ `$0.70 / GPU-giờ`):**
  - Mức tối thiểu (1 GPU × 24h): **`24.0 GPU-giờ/ngày`** (`$16.80/ngày`).
  - Mức có cao điểm (6h cao điểm × 4 GPU + 18h thấp điểm × 1 GPU): **`42.0 GPU-giờ/ngày`** (`$29.40/ngày`).
  - Tổng lượng request ước tính/ngày: $18\times 3600\times 300 + 6\times 3600\times 1200 \approx 45.36\text{ triệu requests}$ → **`$0.00065 / 1,000 requests`**.
- **Phương án rẻ hơn & cái giá phải trả:**
  - Chuyển `parcel-classifier-gpu` sang **CPU-only `c7i.2xlarge` + ONNX Runtime INT8** hoặc **GPU Spot/Preemptible + Time-slicing** (giảm ~50–60% chi phí hạ tầng).
  - *Cái giá phải trả:* Với Spot GPU có rủi ro bị thu hồi node giữa giờ cao điểm (tốn thêm $T_{\text{cold}} = 15\text{ s}$); còn với CPU INT8, p95 latency tăng từ `12.3 ms` lên ~`45–80 ms` và biên độ an toàn cho SLO `200 ms` bị thu hẹp mạnh khi tải tăng đột biến.
