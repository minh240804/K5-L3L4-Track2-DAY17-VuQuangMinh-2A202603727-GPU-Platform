# S1 · GPU Stack (`2A202603727`)

Thông số lấy từ `results/env.json` trên máy thực hành:

## 1. Chuỗi Stack từ phần cứng đến framework

```text
[Phần cứng GPU] NVIDIA GeForce RTX 4060 Laptop GPU (8188 MiB VRAM · Ada Lovelace · Compute Capability 8.9 / sm_89)
       ▲
       │ PCIe / giao tiếp thiết bị ở tầng nhân hệ điều hành (Windows 10/11 · AMD64 · 16 CPU cores)
       ▼
[NVIDIA Driver] 610.74 (cung cấp CUDA Driver API)
       ▲
       │ ABI / Driver API
       ▼
[CUDA Runtime] CUDA 12.8 (đóng gói kèm wheel PyTorch +cu128)
       ▲
       │
[Thư viện tăng tốc] cuDNN 91900 (9.19.0 — tối ưu Conv2d, BatchNorm, pooling)
       ▲
       │
[Framework] PyTorch 2.11.0+cu128 (Python 3.11.9)
```

---

## 2. Trả lời hai câu hỏi

### Câu 1: Một wheel PyTorch build cho CUDA mới hơn mức driver hỗ trợ sẽ báo lỗi gì, và lỗi đó nằm ở tầng nào?

- **Lỗi gặp phải:** Khi khởi tạo CUDA context hoặc gọi các tác vụ GPU, CUDA/PyTorch báo lỗi **`CUDA driver version is insufficient for CUDA runtime version`** (`cudaErrorInsufficientDriver`), hoặc `torch.cuda.is_available()` trả về `False`.
- **Tầng xảy ra lỗi:** Lỗi nằm ở **tầng giao tiếp giữa CUDA Runtime (trong wheel PyTorch) và NVIDIA Driver (trên hệ điều hành)**. Mỗi phiên bản CUDA Runtime yêu cầu một phiên bản Driver tối thiểu; nếu Driver cũ hơn mức Runtime cần, Driver không hiểu hoặc không đáp ứng được các lời gọi API mới hơn từ Runtime.

### Câu 2: Một image chỉ build cho `sm_90` chạy trên GPU của bạn sẽ ra sao?

- GPU của máy là **RTX 4060 Laptop GPU**, có Compute Capability **`8.9` (`sm_89`)**.
- Nếu một image/binary chỉ biên dịch mã máy (SASS) cho **`sm_90`** (kiến trúc Hopper, ví dụ H100) mà **không** đính kèm mã trung gian PTX tương thích ngược để JIT-compile, khi thực thi kernel trên GPU `sm_89` sẽ báo lỗi:
  **`CUDA error: no kernel image is available for execution on the device`** (`cudaErrorNoKernelImageForDevice`), vì GPU `sm_89` không thể chạy trực tiếp tập lệnh SASS của kiến trúc `sm_90`.
