# NLP-WebNLG

Nhóm trích xuất các bộ ba `[subject, predicate, object]` từ văn bản tiếng Anh trên WebNLG.

| Thư mục | Công việc |
|---|---|
| [Task_A](Task_A/) | Huấn luyện và dự đoán bằng mô hình A |
| [Task_B](Task_B/) | Tinh chỉnh Qwen2.5-1.5B-Instruct và xuất dự đoán |
| [Task_C](Task_C/) | Đánh giá và so sánh hai mô hình |

## Làm việc nhóm

Mỗi người clone repo chung, tạo nhánh riêng từ main bằng lệnh như `git switch -c feature/task-a`, rồi thêm mã vào thư mục của mình. Chạy lệnh và tạo môi trường Python từ bên trong từng thư mục. Các tệp như run.py, requirements.txt và README.md có thể trùng tên giữa các thư mục.

Từ thư mục gốc, dùng `git add Task_A/`, kiểm tra `git diff --cached --stat`, commit rồi chạy `git push -u origin feature/task-a`. Mở pull request vào main. Thay tên thư mục và nhánh tương ứng cho B hoặc C.

Trước khi đánh giá, A và B thống nhất với C về tập test, thứ tự hoặc ID mẫu và định dạng dự đoán. Chia sẻ checkpoint và dữ liệu lớn riêng.
