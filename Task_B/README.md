# Phần B · Qwen2.5-1.5B-Instruct trên WebNLG+ 2020

Hệ thống nhận đoạn tiếng Anh và sinh mảng JSON gồm các bộ ba [subject, predicate, object].
Dùng độc lập. Chỉ phụ thuộc vào WebNLG, Qwen và thư viện Python. Dữ liệu và pilot_cpu không có sẵn trong repo. Chỉ chạy demo pilot_cpu sau khi tạo adapter. Hai adapter QLoRA chính thức được tạo khi chạy trên GPU.

## Kaggle (ưu tiên)

1. Vào https://www.kaggle.com/code, tạo notebook, dùng File → Import Notebook và chọn B_Kaggle.ipynb. Bật Internet và chọn GPU T4 nếu có. Notebook tự ghi mã nguồn, chỉ dùng GPU đầu tiên. Cần Python 3.10–3.13, driver tương thích CUDA 12.6 và dung lượng đĩa đủ cho môi trường PyTorch, Qwen và các checkpoint.
2. Chạy ô cài đặt, tạo mã nguồn, chuẩn bị dữ liệu, rồi smoke. Các ô dùng subprocess có kiểm tra mã thoát. Khi gặp lỗi hãy dừng ở ô đó. Sau đó chạy B1, B2, B0, B3 và ô final theo thứ tự. B0 có thể chạy trước B1. Mỗi nhánh train bắt đầu từ Qwen gốc. B3 dùng adapter B2. Nhánh đã hoàn tất được dùng lại.
3. Trong Output, tải B_submission.zip sau khi ô cuối thành công. Để chuyển phiên, lưu thư mục runs khi còn thời gian bằng ô sao lưu và tải B_resume.zip. Có thể lưu output của phiên rồi thêm output đó vào phiên mới qua Add Input. Đặt RESTORE trỏ tới ZIP hoặc thư mục runs đã lưu trước khi chạy lại. Kaggle có thể giải nén ZIP thành thư mục. Kiểm tra đường dẫn trong Input. Phiên bị ngắt trước khi lưu output có thể mất dữ liệu.
4. Để tiếp tục một lượt train dở, giữ nguyên cấu hình GPU, batch và mã nguồn. Khi chạy lại lệnh train, chương trình tự tìm checkpoint hoàn chỉnh có READY gần nhất. Sau mỗi 200 optimizer steps có một checkpoint, giữ hai bản gần nhất. Nếu ngắt trước checkpoint đầu tiên, chạy lại từ đầu. File .partial giúp tiếp tục sinh dự đoán. Bản sao lưu cần chứa cả runs, gồm best-*, spec và checkpoint. Không ghi đè runs hiện có khi khôi phục.
5. Chỉ dùng bộ nhớ lưu trữ riêng cho checkpoint. Khi chia sẻ mã trên GitHub, tải mã nguồn và hướng dẫn, đặt adapter dung lượng lớn ở nơi nhóm truy cập được và ghi đường dẫn trong README.

## Máy Windows của bạn · RTX 3060 Laptop 6 GB

Dùng Python 3.11 hoặc 3.12 64-bit. Mở PowerShell tại thư mục đã giải nén. Nếu py -0p chỉ có Python 3.14, cài thêm 3.12 song song để dùng các phiên bản PyTorch này. Không cần kích hoạt venv.

    py -3.12 -m venv .venv
    .\.venv\Scripts\python.exe -m pip install torch==2.7.1 --index-url https://download.pytorch.org/whl/cu126
    .\.venv\Scripts\python.exe -m pip install -r requirements.txt
    .\.venv\Scripts\python.exe -c "import torch; print(torch.cuda.is_available(), torch.cuda.get_device_name(0))"

Sau khi giải nén B_submission.zip, mở PowerShell trong thư mục chứa demo.py. Dùng lại đường dẫn python.exe của venv vừa tạo. Ví dụ nếu thư mục B_submission nằm dưới thư mục dự án, chạy từ dự án:

    .\.venv\Scripts\python.exe .\B_submission\demo.py "The leader of Aarhus is Jacob Bundsgaard." --adapter .\B_submission\adapter

Demo tự chọn constrained nếu selection.json nằm cạnh adapter đã chọn và winner là B3. Lần đầu cần mạng để tải Qwen (~3,09 GB). Có thể đặt B_MODEL_DIR trỏ tới bản sao Qwen đầy đủ trên máy. Thử adapter CPU đính kèm trong gói nguồn bằng GPU local:

    .\.venv\Scripts\python.exe demo.py "The leader of Aarhus is Jacob Bundsgaard." --adapter pilot_cpu\adapter

Thêm --cpu nếu máy có CPU hỗ trợ BF16 và đủ RAM, --constrained để thử ép cấu trúc. Để tái lập thử nghiệm CPU 96 mẫu, chạy pilot.py. Dữ liệu pilot chỉ gồm mẫu một bộ ba. Không dùng điểm pilot thay cho validation/test chính thức.

## Lệnh CLI

Chạy tại thư mục nguồn bằng Python trong môi trường đã cài đặt. Với PowerShell thay python bằng .\.venv\Scripts\python.exe nếu chưa kích hoạt môi trường.

    python webnlg.py
    python check.py
    python audit.py
    python run.py train smoke
    python run.py train B1
    python run.py train B2
    python run.py validate B0
    python run.py validate B1
    python run.py validate B2
    python run.py validate B3
    python run.py final
    python report.py
    python run.py demo --text "The leader of Aarhus is Jacob Bundsgaard."

Dưới 12 GiB, mặc định microbatch 1, tích lũy 16 bước, sinh từng mẫu. Từ 12 GiB, mặc định 2 × 8, sinh theo nhóm 8. Cấu hình 6 GB cần kiểm tra VRAM bằng smoke. Đóng ứng dụng chiếm VRAM nếu thiếu, hoặc dùng Kaggle. Ghi đè microbatch bằng --batch 1 trước khi bắt đầu lượt mới. Giữ nguyên batch khi resume.

## Thiết kế thí nghiệm

- B0 dùng Qwen 4-bit nguyên bản. B1 học theo thứ tự nguồn. B2 học nhãn sắp xếp theo ba chuỗi. B3 áp dụng JSON schema khi giải mã B2. Tất cả dùng greedy, tối đa 384 token mới. Kết quả chạm giới hạn vẫn có thể thiếu dấu đóng và bị tính lỗi.
- Trainer của Hugging Face thực hiện supervised fine-tuning. Mask -100 cho prompt và padding. Nhãn gồm JSON và EOS. NF4, double quantization, BF16 khi hỗ trợ, FP16 trên T4. LoRA r=16, alpha=32, dropout=0,05 trên q/k/v/o và gate/up/down. Gradient checkpointing, paged AdamW 8-bit, LR 2e-4, cosine, warmup 5%, seed 42, ba epoch. Không cần TRL.
- Đo Micro F1 toàn bộ validation cuối mỗi epoch, giữ epoch tốt nhất. Khi hòa chọn epoch sớm hơn. Tái dùng dự đoán của epoch tốt nhất cho B1/B2. Chọn biến thể đã fine-tune có Micro F1 cao nhất trong B1, B2, B3 (ưu tiên theo thứ tự này nếu hòa). B0 là mốc so sánh. Chỉ cấu hình đã chốt được chạy test.
- Mỗi ID chấm theo tập bộ ba, phân biệt hoa thường, giữ dấu gạch dưới, dấu ngoặc kép và dấu câu. Bỏ trùng, bỏ qua thứ tự. JSON lỗi tính dự đoán rỗng và tăng parse_error. Micro F1 = 2TP / (2TP + FP + FN). Macro F1 lấy trung bình theo văn bản. Exact-set là tỷ lệ văn bản có tập dự đoán bằng tập chuẩn.
- Nguồn dữ liệu GEM WebNLG+ English (Gardent et al., Castro Ferreira et al., GEM Consortium), CC BY-NC 4.0. https://huggingface.co/datasets/GEM/web_nlg và https://creativecommons.org/licenses/by-nc/4.0/ . Gói nguồn giữ JSON gốc, chương trình đổi chiều thành Text-to-Triples, giữ từng câu train và câu đầu mỗi validation/test theo script GEM. Tám văn bản chung train–validation sau chuẩn hóa khoảng trắng và hoa thường, giữ nguyên split chính thức. Chương trình kiểm tra SHA-256 dữ liệu gốc, số token được kiểm tra trên train/validation.
- Qwen Team, https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct . Revision và prompt trong model_b.py. Phương pháp QLoRA: https://arxiv.org/abs/2305.14314 .

## Bàn giao

B_submission.zip chứa adapter đã chọn, demo, mã nguồn, metrics.csv, comparison.png, log, loss.png, ví dụ và bản thảo tiếng Anh part_B.md. sessions.jsonl ghi thời lượng từng tiến trình kết thúc bình thường hoặc qua finally. Nếu phiên bị tắt đột ngột, bổ sung thời gian thực tế từ Kaggle khi viết báo cáo. Sao lưu runs riêng để giữ checkpoint tối ưu hóa.

Gửi C file B_for_C.jsonl (1.779 dòng) cùng stats.json và quy ước này. ID web_nlg_en-test-0 đến web_nlg_en-test-1778, theo thứ tự GEM, lấy target đầu tiên. Mỗi dòng có id, raw_output, predictions và parse_ok. Với parse_ok=false cần giữ nguyên đầu ra gốc để C kiểm tra. C có thể tái tạo cùng dữ liệu bằng webnlg.py rồi đối chiếu SHA-256. Điểm của B là nội bộ.
