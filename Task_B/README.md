# Task B · WebNLG+ 2020

Dùng [B_Kaggle_v5.ipynb](B_Kaggle_v5.ipynb) để tái lập toàn bộ thí nghiệm trên Kaggle. Notebook chứa mã nguồn Python của lần chạy V5. Các script rời dùng để đọc và kiểm tra cách thực hiện. Notebook tạo settings.json và các biến môi trường khi chạy.

## Kết quả

B2 đạt Micro F1 92,52% trên validation và 46,69% trên test. Xem [bảng điểm](results/metrics.csv), [phân tích theo nhóm](results/breakdown.csv) và [bản thảo báo cáo](results/part_B.md). Dự đoán gửi C nằm trong [B_for_C.jsonl](results/B_for_C.jsonl), gồm 1.779 ID test theo thứ tự GEM. Dùng kết quả đã chọn trên validation khi đối chiếu với A.

## Demo

Bản local đã có sẵn adapter B2 cạnh demo.py. Lần đầu chạy cần Internet để tải Qwen gốc nếu chưa có trong cache. Trọng số được lưu ngoài Git. Dùng hướng dẫn Windows bên dưới. B2 dùng greedy. Các file kết quả trong repo là bản sao lưu của lần chạy trên Kaggle.


## Chạy lại
Nhập notebook v5 vào Kaggle, chọn GPU khả dụng, bật Internet và chạy Run All trong Edit. Cấu hình ở ô đầu. Notebook tự tạo môi trường Python, cài PyTorch 2.7.1 CUDA 12.6 cùng requirements.txt, kiểm tra dữ liệu, chọn microbatch, train, đánh giá rồi xuất kết quả. Một GPU vẫn dùng được. Trong Output, STATUS.json ghi trạng thái thực tế.

## Tiếp tục phiên
Dùng Add Input để gắn Output trước. Đặt RESTORE trỏ đến B_resume.zip hoặc thư mục runs từ đúng v5. Dùng nguồn do bạn tạo và giữ nguyên cấu hình train. Mỗi nhánh giữ hai checkpoint gần nhất, gồm LoRA, AdamW, lịch learning rate, scaler, trạng thái ngẫu nhiên Torch và lịch sử. Tên tệp READY đánh dấu checkpoint đã ghi xong. Không nạp checkpoint v3 bằng v5. Nếu đổi epoch hoặc mã huấn luyện, dùng phiên sạch. Đóng phiên đột ngột có thể mất Output chưa công bố. Khi chạy nền, chọn ngân sách giờ ngắn hơn thời gian còn lại.

## Demo sau khi giải nén B_submission.zip trên Windows
Dùng Python 3.12, PowerShell trong thư mục có demo.py và adapter. Nếu đã có venv tương thích, dùng lại python.exe của venv đó. Mô hình gốc tải ở lần đầu và có thể lưu trong cache.

    py -3.12 -m venv .venv
    .\.venv\Scripts\python.exe -m pip install torch==2.7.1 --index-url https://download.pytorch.org/whl/cu126
    .\.venv\Scripts\python.exe -m pip install -r requirements.txt
    .\.venv\Scripts\python.exe demo.py "The leader of Aarhus is Jacob Bundsgaard." --adapter adapter

B3 tự bật ràng buộc JSON khi selection.json nằm cạnh thư mục adapter và winner là B3.

## Thực nghiệm
B0 là mốc Qwen gốc. B1 học thứ tự gốc, B2 học thứ tự từ điển. B3 dùng adapter B2 với ràng buộc JSON. Số epoch, batch và phiên bản thực tế có trong plan.json và từng config.json. AdamW fused, cosine, warmup 5%, LR 2e-4, seed 42, nhóm 16 mẫu, LoRA rank 16 alpha 32 dropout 0,05. Tính cross-entropy trên token câu trả lời và EOS. Nhóm theo độ dài trong cửa sổ 2.048 mẫu, giới hạn 1.536 token mỗi microbatch, padding bên phải. Lưu checkpoint mỗi 50 bước. Dự đoán greedy tối đa 384 token mới. Chọn epoch tốt nhất theo Micro F1 validation cho B1 và B2, ưu tiên epoch sớm nếu hòa. Trong B1–B3 chọn điểm cao nhất và ưu tiên theo thứ tự B1, B2, B3 nếu hòa. Chỉ chạy test cho cấu hình đã chọn. Tính điểm theo tập bộ ba khớp đủ ba trường, không phân biệt thứ tự và bỏ trùng. JSON sai tính là tập rỗng.

Gửi C tệp B_for_C.jsonl, stats.json và selection.json. Mỗi dòng có id, raw_output, predictions, parse_ok. Giữ nguyên đầu ra thô. Thứ tự ID theo GEM. Các tệp metrics.csv, breakdown.csv, part_B.md, B1/loss.png, B2/loss.png và comparison.png dành cho báo cáo. Thời gian tiến trình có thể chồng lấn, không dùng thay số giờ Kaggle tính quota.
- Nguồn dữ liệu GEM WebNLG+ English (Gardent et al., Castro Ferreira et al., GEM Consortium), CC BY-NC 4.0. https://huggingface.co/datasets/GEM/web_nlg và https://creativecommons.org/licenses/by-nc/4.0/ . Gói nguồn giữ JSON gốc, chương trình đổi chiều thành Text-to-Triples, giữ từng câu train và câu đầu mỗi validation/test theo script GEM. Tám văn bản chung train–validation sau chuẩn hóa khoảng trắng và hoa thường, giữ nguyên split chính thức. Chương trình kiểm tra SHA-256 dữ liệu gốc, số token được kiểm tra trên train/validation.
- Qwen Team, https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct . Revision và prompt trong model_b.py. Phương pháp QLoRA: https://arxiv.org/abs/2305.14314 .
