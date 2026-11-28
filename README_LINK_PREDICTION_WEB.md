# Hướng dẫn chạy web Dự đoán liên kết & Phân tích đồ thị (Wikipedia Talk)

Project có 2 trang web local chạy bằng Flask cho dữ liệu Wikipedia Talk (`edges_filtered.csv`, artifacts có sẵn):

- **Dự đoán liên kết (Temporal Link Prediction):** [web_app_link_prediction.py](web_app_link_prediction.py) — mặc định [http://127.0.0.1:5000/](http://127.0.0.1:5000/)
- **Phân tích & trực quan hóa đồ thị:** [web_graph_analysis.py](web_graph_analysis.py) — mặc định [http://127.0.0.1:5001/](http://127.0.0.1:5001/)
- **Chạy cả 2 trang cùng lúc:** [run_all_webapps.py](run_all_webapps.py)
- Dữ liệu node gốc: [edges_filtered.csv](edges_filtered.csv)
- Artifacts/model có sẵn: [wiki_talk_tiger_artifacts/artifacts](wiki_talk_tiger_artifacts/artifacts) (config, mappings, dữ liệu xử lý, checkpoints trong `saved_models/`)

Hai trang có liên kết điều hướng qua lại ở đầu trang.

## 1. Yêu cầu

- **Python 3.8+** (Windows PowerShell)
- Các file/thư mục trên phải nằm trong cùng project (giữ nguyên cấu trúc).
- Cài các thư viện web từ [requirements.txt](requirements.txt):
  ```powershell
  pip install -r requirements.txt
  ```
- App tự tìm artifacts/checkpoint theo cấu trúc thư mục ở trên; **không cần nạp model thủ công**.
  - Chế độ TIGER: khi `torch`, `torch_scatter`, mã nguồn TIGER và checkpoint `.pth` tương thích đều sẵn có, app tự chọn checkpoint trong `saved_models/`.
  - Chế độ fallback: nếu thiếu dependency hoặc TIGER không khởi tạo/chấm điểm được, app vẫn dự đoán bằng heuristic từ `ml_wiki_talk.csv` (lịch sử tương tác, tần suất và độ phổ biến node). Đây **không phải** checkpoint TIGER và kết quả không nên diễn giải như dự đoán của TIGER. Giao diện cho biết engine đang dùng; lỗi TIGER lúc chấm điểm cũng được ghi log.
  - Nếu chỉ có file ZIP artifacts, giải nén để có đúng đường dẫn `wiki_talk_tiger_artifacts\artifacts\config.json`, `ml_wiki_talk.csv`, `ml_wiki_talk.npy`, `ml_wiki_talk_node.npy` và các file mapping. Checkpoint trong `saved_models\` chỉ cần cho chế độ TIGER; fallback không cần checkpoint.
  - `requirements.txt` chỉ cài dependencies cho web/fallback. Muốn chạy checkpoint TIGER, cần cài thêm `torch` và `torch_scatter` tương thích với nhau và môi trường CPU/GPU đang dùng.

## 2. Chạy cả 2 trang cùng lúc (khuyến nghị)

1. Mở PowerShell và chuyển vào thư mục gốc project:
   ```powershell
   cd C:\Users\HP\Downloads\Phuong\www2023tiger
   ```

2. (Tuỳ chọn) tạo/kích hoạt môi trường ảo nếu bạn dùng venv:
   ```powershell
   python -m venv .venv
   .\.venv\Scripts\Activate.ps1
   pip install -r requirements.txt
   ```

3. Chạy cả hai trang web bằng một lệnh:
   ```powershell
   python run_all_webapps.py
   ```

4. Mở trình duyệt và truy cập:
   - Dự đoán liên kết: http://127.0.0.1:5000/
   - Phân tích & trực quan hóa đồ thị: http://127.0.0.1:5001/

   Lưu ý: trang **Phân tích đồ thị** cần thời gian tiền tính toán các độ đo trước khi sẵn sàng (khoảng vài chục giây đến ~1 phút tuỳ máy), trong khi trang **Dự đoán liên kết** thường sẵn sàng sớm hơn.

5. Dừng cả hai server: nhấn **Ctrl+C** trong cửa sổ terminal đang chạy `run_all_webapps.py`.

### Tuỳ chọn khi chạy cả hai

```powershell
python run_all_webapps.py [--host 127.0.0.1] [--link-port 5000] [--graph-port 5001]
```

- `--host`: địa chỉ bind (mặc định `127.0.0.1`).
- `--link-port`: cổng trang dự đoán liên kết (mặc định `5000`).
- `--graph-port`: cổng trang phân tích đồ thị (mặc định `5001`). Hai cổng phải khác nhau.

> Nếu đổi cổng, các liên kết điều hướng giữa hai trang (đang trỏ mặc định 5000/5001) có thể cần chỉnh lại trong mã nguồn.

## 2b. Chạy riêng từng trang

Chỉ chạy trang **Dự đoán liên kết**:
```powershell
python web_app_link_prediction.py --host 127.0.0.1 --port 5000
```
Mở: http://127.0.0.1:5000/

Chỉ chạy trang **Phân tích & trực quan hóa đồ thị**:
```powershell
python web_graph_analysis.py --host 127.0.0.1 --port 5001
```
Mở: http://127.0.0.1:5001/ (chờ tiền tính toán metric xong). Dừng server bằng **Ctrl+C**.

## 3. Tuỳ chọn dòng lệnh

**Dự đoán liên kết** (`web_app_link_prediction.py`):
```powershell
python web_app_link_prediction.py [--host 127.0.0.1] [--port 5000] [--original-csv PATH] [--debug]
```

- `--host`: địa chỉ bind (mặc định `127.0.0.1`, chỉ truy cập local).
- `--port`: cổng web (mặc định `5000`). Ví dụ đổi cổng:
  ```powershell
  python web_app_link_prediction.py --host 127.0.0.1 --port 8000
  ```
  rồi mở http://127.0.0.1:8000/
- `--original-csv`: đường dẫn tới file `edges_filtered.csv` gốc (mặc định dùng file trong thư mục project).
- `--debug`: bật chế độ debug Flask (chỉ dùng khi phát triển).

**Phân tích đồ thị** (`web_graph_analysis.py`):
```powershell
python web_graph_analysis.py [--host 127.0.0.1] [--port 5001] [--csv PATH]
```

- `--csv`: đường dẫn tới `edges_filtered.csv` (mặc định dùng file trong thư mục project).
- Trang tính toán sẵn các độ đo toàn cục/theo node khi khởi động (có thể mất thời gian).

## 4. Cách sử dụng giao diện

- Trang load **toàn bộ node** từ `edges_filtered.csv` và hiển thị trong **một bảng tổng hợp duy nhất** (không lặp).
- **Chọn node nguồn `u`**: bấm **Dự đoán (u)** (hoặc Chọn u) trên bảng. Khi đã chọn `u`, bảng hiển thị **rank, xác suất liên kết `u → v`** và trạng thái đã/ chưa liên kết cho toàn bộ node đích.
- **Chọn node đích `v`**: bấm **Chọn v** để xem xác suất dự đoán cho cặp `(u, v, t)`.
- **Bộ lọc/lựa chọn**: tìm theo ID/tên, tổng tương tác tối thiểu, loại đích đã liên kết với `u`, xác suất tối thiểu, sắp xếp, giới hạn hiển thị (`all` để xem toàn bộ), và thời điểm truy vấn `t`.
- Thông tin **Out / In / Tổng** của mỗi node được thống kê từ `edges_filtered.csv`.

## 5. Xử lý sự cố nhanh

- **Không mở được trang / lỗi kết nối**: kiểm tra server đang chạy và đúng host/port; thử đổi `--port` nếu cổng 5000 đang bận.
- **Thiếu thư viện web/đồ thị**: chạy `pip install -r requirements.txt`.
- **Thiếu `torch_scatter`**: app vẫn chạy fallback bằng heuristic trên `ml_wiki_talk.csv`, nhưng không chạy trực tiếp checkpoint TIGER `.pth`. Giao diện sẽ ghi rõ engine đang dùng.
- **Thiếu artifacts**: giải nén gói artifacts vào `wiki_talk_tiger_artifacts\` và kiểm tra có `artifacts\config.json`, `artifacts\ml_wiki_talk.csv`, mappings và hai file `.npy`. Muốn chạy TIGER thì bổ sung checkpoint `.pth` trong `artifacts\saved_models\`.
- **Sai đường dẫn dữ liệu/model**: chạy lệnh từ đúng thư mục gốc project (`C:\Users\HP\Downloads\Phuong\www2023tiger`) để app tự tìm `edges_filtered.csv` và `wiki_talk_tiger_artifacts/artifacts`.
- **Muốn chạy lại khi đã có server cũ**: dừng tiến trình server cũ (Ctrl+C) hoặc chạy trên một cổng khác.
