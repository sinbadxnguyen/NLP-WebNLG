# Task B · Trích xuất bộ ba từ văn bản tiếng Anh

Qwen2.5-1.5B-Instruct được tinh chỉnh bằng QLoRA trên WebNLG+ 2020 để sinh mảng JSON gồm các bộ ba `[subject, predicate, object]`. Task B chạy độc lập với A và C.

**[Tải adapter B2 trên Kaggle](https://www.kaggle.com/datasets/nguyenpham126/nlp-webnlg-task-b-qwen-lora-adapter)** · [Notebook huấn luyện V5](B_Kaggle_v5.ipynb) · [Kết quả](results/metrics.csv)

## Chạy trên Windows với GPU NVIDIA

Mở PowerShell tại thư mục `Task_B`. Dùng Python 3.12 và driver NVIDIA tương thích CUDA 12.6. Nếu đã cài môi trường, bỏ qua bước tạo và cài đặt.

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install torch==2.7.1 --index-url https://download.pytorch.org/whl/cu126
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -c "import torch; print(torch.cuda.is_available())"
```

### Đặt adapter

Tải gói Kaggle ở đầu trang và giải nén. Tạo thư mục `adapter` cạnh `demo.py` và đặt hai tệp sau trực tiếp trong đó. Tránh lồng thành `adapter/adapter/`.

- `adapter/adapter_config.json`
- `adapter/adapter_model.safetensors`

Lần đầu cần Internet để tải mô hình nền và tokenizer từ Hugging Face. Có thể dùng ngay adapter đã huấn luyện.

### Thử một câu

```powershell
.\.venv\Scripts\python.exe demo.py "The leader of Aarhus is Jacob Bundsgaard." --adapter adapter
```

Kiểm tra trường `parse_ok` và các bộ ba trong `predictions`. Nếu chỉ có CPU, thêm `--cpu` cho lệnh trên.

### Chạy 10 mẫu rồi đánh giá toàn bộ tập test

`demo_dataset.py` yêu cầu CUDA (lệnh kiểm tra ở trên trả về `True`). Chương trình chuẩn bị dữ liệu nếu thiếu. Với GPU 6 GB, bắt đầu với batch 1 để giảm nhu cầu bộ nhớ.

```powershell
.\.venv\Scripts\python.exe demo_dataset.py --split test --limit 10 --batch 1
.\.venv\Scripts\python.exe demo_dataset.py --split test --batch 1
```

Kết quả đầy đủ nằm trong `runs/local_B2/<12 ký tự đầu của mã băm trọng số>/`, gồm `test.jsonl`, `test_metrics.json` và `test_errors.jsonl`. Kết quả 10 mẫu nằm riêng trong `sample_10/`. Chạy lại cùng lệnh để tiếp tục nếu bị gián đoạn.

## Dữ liệu và kết quả V5

WebNLG+ tiếng Anh được đảo chiều từ văn bản sang bộ ba. Train dùng 35.426 văn bản. Validation và test lấy câu diễn đạt đầu tiên của mỗi mục, lần lượt có 1.667 và 1.779 văn bản.

| Cấu hình | Phương pháp | Micro F1 validation | Micro F1 test |
|---|---|---:|---:|
| B0 | Qwen gốc | 0,03% | — |
| B1 | QLoRA với thứ tự bộ ba gốc | 91,40% | — |
| **B2** | **QLoRA với bộ ba sắp xếp theo thứ tự từ điển** | **92,52%** | **46,69%** |
| B3 | Adapter B2 với ràng buộc JSON | 88,17% | — |

Chỉ B2 được đánh giá trên test vì đạt Micro F1 validation cao nhất. Micro Precision đạt 44,98%, Micro Recall 48,54%, Macro F1 47,49%, Exact-set Accuracy 29,06% và tỷ lệ lỗi định dạng 1,69%.

## Cấu trúc mã nguồn

| Tệp | Vai trò |
|---|---|
| `webnlg.py` | Chuẩn bị dữ liệu, phân tích JSON và chấm điểm |
| `model_b.py` | Prompt, tokenizer, mô hình nền và LoRA |
| `train.py`, `evaluate.py` | Huấn luyện và đánh giá |
| `demo.py`, `demo_dataset.py` | Suy luận trên câu nhập hoặc dataset |
| [results/part_B.md](results/part_B.md) | Thông số, phân tích và ví dụ |
| [results/B_for_C.jsonl](results/B_for_C.jsonl) | Dự đoán test dùng cho bộ chấm chung |

## Tái lập huấn luyện trên Kaggle

Mở [B_Kaggle_v5.ipynb](B_Kaggle_v5.ipynb). Notebook chứa mã nguồn V5 và tự tạo cấu hình chạy. Thí nghiệm dùng Tesla T4, 1 epoch, giới hạn 512 token và lượng tử hóa NF4 4-bit.

Nhập notebook v5 vào Kaggle, chọn GPU khả dụng, bật Internet và chạy Run All trong Edit. Cấu hình ở ô đầu. Notebook tự tạo môi trường Python, cài PyTorch 2.7.1 CUDA 12.6 cùng requirements.txt, kiểm tra dữ liệu, chọn microbatch, train, đánh giá rồi xuất kết quả. Một GPU vẫn dùng được. Trong Output, STATUS.json ghi trạng thái thực tế.

## Tiếp tục phiên
Dùng Add Input để gắn Output trước. Đặt RESTORE trỏ đến B_resume.zip hoặc thư mục runs từ đúng v5. Dùng nguồn do bạn tạo và giữ nguyên cấu hình train. Mỗi nhánh giữ hai checkpoint gần nhất, gồm LoRA, AdamW, lịch learning rate, scaler, trạng thái ngẫu nhiên Torch và lịch sử. Tên tệp READY đánh dấu checkpoint đã ghi xong. Không nạp checkpoint v3 bằng v5. Nếu đổi epoch hoặc mã huấn luyện, dùng phiên sạch. Đóng phiên đột ngột có thể mất Output chưa công bố. Khi chạy nền, chọn ngân sách giờ ngắn hơn thời gian còn lại.

## Thực nghiệm
B0 là mốc Qwen gốc. B1 học thứ tự gốc, B2 học thứ tự từ điển. B3 dùng adapter B2 với ràng buộc JSON. Số epoch, batch và phiên bản thực tế có trong plan.json và từng config.json. AdamW fused, cosine, warmup 5%, LR 2e-4, seed 42, nhóm 16 mẫu, LoRA rank 16 alpha 32 dropout 0,05. Tính cross-entropy trên token câu trả lời và EOS. Nhóm theo độ dài trong cửa sổ 2.048 mẫu, giới hạn 1.536 token mỗi microbatch, padding bên phải. Lưu checkpoint mỗi 50 bước. Dự đoán greedy tối đa 384 token mới. Chọn epoch tốt nhất theo Micro F1 validation cho B1 và B2, ưu tiên epoch sớm nếu hòa. Trong B1–B3 chọn điểm cao nhất và ưu tiên theo thứ tự B1, B2, B3 nếu hòa. Chỉ chạy test cho cấu hình đã chọn. Tính điểm theo tập bộ ba khớp đủ ba trường, không phân biệt thứ tự và bỏ trùng. JSON sai tính là tập rỗng.

Gửi C tệp B_for_C.jsonl, stats.json và selection.json. Mỗi dòng có id, raw_output, predictions, parse_ok. Giữ nguyên đầu ra thô. Thứ tự ID theo GEM. Các tệp metrics.csv, breakdown.csv, part_B.md, B1/loss.png, B2/loss.png và comparison.png dành cho báo cáo. Thời gian tiến trình có thể chồng lấn, không dùng thay số giờ Kaggle tính quota.
- Nguồn dữ liệu GEM WebNLG+ English (Gardent et al., Castro Ferreira et al., GEM Consortium), CC BY-NC 4.0. https://huggingface.co/datasets/GEM/web_nlg và https://creativecommons.org/licenses/by-nc/4.0/ . Gói nguồn giữ JSON gốc, chương trình đổi chiều thành Text-to-Triples, giữ từng câu train và câu đầu mỗi validation/test theo script GEM. Tám văn bản chung train–validation sau chuẩn hóa khoảng trắng và hoa thường, giữ nguyên split chính thức. Chương trình kiểm tra SHA-256 dữ liệu gốc, số token được kiểm tra trên train/validation.
- Qwen Team, https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct . Revision và prompt trong model_b.py. Phương pháp QLoRA: https://arxiv.org/abs/2305.14314 .
