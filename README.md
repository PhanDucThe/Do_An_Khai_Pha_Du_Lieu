# Đồ án Khai phá dữ liệu

## 1. Tên đề tài

**Ứng dụng kỹ thuật gom nhóm trong phát hiện hành vi bất thường của người dùng mạng xã hội**

- Môn học: Khai phá dữ liệu
- Nhóm: Nhóm 04
- Thành viên:
  - Phan Đức Thể - 2001230915
  - Huỳnh Quang Sang - 2001230757
  - Võ Gia Ninh - 2001230547

## 2. Mô tả ngắn gọn

Đồ án xây dựng quy trình phân tích hành vi người dùng mạng xã hội dựa trên dữ liệu định lượng như số bài đăng, lượt thích, bình luận, chia sẻ, thời gian hoạt động, tỷ lệ hoạt động ban đêm và tỷ lệ bị báo cáo.

Sau khi làm sạch và tăng cường dữ liệu, mỗi người dùng được biểu diễn bằng vector đặc trưng hành vi. Thuật toán K-Means được sử dụng để gom nhóm người dùng và hỗ trợ nhận diện các cụm có dấu hiệu bất thường như spam, bot/tài khoản ảo hoặc tài khoản bị báo cáo nhiều.

## 3. Mục tiêu đồ án

- Xây dựng bộ dữ liệu hành vi người dùng mạng xã hội.
- Làm sạch, kiểm tra và tăng cường dữ liệu.
- Chuẩn hóa dữ liệu và huấn luyện mô hình K-Means.
- Đánh giá số cụm bằng Elbow Method và Silhouette Score.
- Phân tích, diễn giải các cụm hành vi bất thường.
- Xây dựng ứng dụng demo bằng Streamlit.
- Hoàn thiện báo cáo Word và slide thuyết trình.

## 4. Công nghệ sử dụng

- Python: ngôn ngữ lập trình chính.
- Pandas, NumPy: xử lý và phân tích dữ liệu.
- Scikit-learn: chuẩn hóa dữ liệu, K-Means, Silhouette Score, PCA.
- Matplotlib, Seaborn: trực quan hóa dữ liệu và kết quả.
- Streamlit: xây dựng ứng dụng demo.
- VS Code: quản lý project và phát triển mã nguồn.

## 5. Cấu trúc thư mục project

```text
Nhom04_DoAn/
|-- app/
|   `-- streamlit_app.py
|-- data/
|   |-- raw/
|   |   `-- social_user_behavior.csv
|   `-- processed/
|       |-- social_user_behavior_cleaned.csv
|       |-- social_user_behavior_scaled.csv
|       |-- clustered_users.csv
|       |-- cluster_summary.csv
|       |-- silhouette_scores.csv
|       `-- descriptive_statistics.csv
|-- docs/
|   |-- project_scope.md
|   |-- team_plan.md
|   |-- dataset_description.md
|   |-- data_preprocessing.md
|   |-- modeling_kmeans.md
|   `-- streamlit_app_description.md
|-- images/
|-- notebooks/
|-- reports/
|   |-- word/
|   |   `-- BaoCao_Nhom04_DoAn.docx
|   `-- slides/
|       `-- Slide_Nhom04_DoAn.pptx
|-- src/
|   |-- generate_dataset.py
|   |-- preprocess_data.py
|   |-- train_kmeans.py
|   |-- check_dataset.py
|   |-- check_processed_data.py
|   `-- check_clusters.py
|-- HuongDanChay.txt
|-- README.md
`-- requirements.txt
```

## 6. Mô tả thư mục và file chính

- `src/generate_dataset.py`: sinh dữ liệu mô phỏng ban đầu.
- `src/preprocess_data.py`: làm sạch, tăng cường dữ liệu và tạo biểu đồ phân tích.
- `src/train_kmeans.py`: huấn luyện K-Means, đánh giá K và lưu kết quả phân cụm.
- `app/streamlit_app.py`: ứng dụng demo cho phép chạy mô hình và xem kết quả.
- `data/raw/`: chứa dữ liệu gốc.
- `data/processed/`: chứa dữ liệu đã xử lý, kết quả phân cụm và thống kê cụm.
- `docs/`: tài liệu mô tả phạm vi, dữ liệu, tiền xử lý, mô hình và ứng dụng.
- `images/`: biểu đồ EDA, Elbow, Silhouette và kết quả phân cụm.
- `reports/word/`: báo cáo Word.
- `reports/slides/`: slide thuyết trình PowerPoint.

## 7. Quy trình xử lý

1. Sinh dữ liệu:

```bash
python src/generate_dataset.py
```

2. Làm sạch và tăng cường dữ liệu:

```bash
python src/preprocess_data.py
```

3. Huấn luyện K-Means:

```bash
python src/train_kmeans.py
```

4. Chạy ứng dụng Streamlit:

```bash
streamlit run app/streamlit_app.py
```

## 8. Hướng dẫn cài đặt thư viện

Cài đặt các thư viện cần thiết từ file `requirements.txt`:

```bash
pip install -r requirements.txt
```

Nếu lệnh trên không chạy được, có thể dùng:

```bash
python -m pip install -r requirements.txt
```

## 9. Hướng dẫn chạy chương trình

Chạy lần lượt các bước sau tại thư mục gốc của project:

```bash
python src/generate_dataset.py
python src/preprocess_data.py
python src/train_kmeans.py
streamlit run app/streamlit_app.py
```

Khi ứng dụng Streamlit mở trên trình duyệt, có thể dùng dữ liệu mặc định hoặc upload file CSV, chọn số cụm K, chạy K-Means, xem bảng kết quả, biểu đồ và tải file kết quả.

## 10. Dữ liệu đầu vào và đầu ra

Đầu vào chính:

- `data/raw/social_user_behavior.csv`: dữ liệu hành vi người dùng mạng xã hội.

Đầu ra sau xử lý:

- `data/processed/social_user_behavior_cleaned.csv`: dữ liệu đã làm sạch và tăng cường đặc trưng.
- `data/processed/social_user_behavior_scaled.csv`: dữ liệu đã chuẩn hóa.
- `data/processed/clustered_users.csv`: kết quả phân cụm từng người dùng.
- `data/processed/cluster_summary.csv`: thống kê đặc trưng theo từng cụm.
- `data/processed/silhouette_scores.csv`: điểm Silhouette theo từng giá trị K.
- `images/`: các biểu đồ phân tích và kết quả mô hình.

## 11. Trạng thái hoàn thành

- Đã xây dựng dữ liệu mô phỏng.
- Đã làm sạch, tăng cường và phân tích dữ liệu.
- Đã huấn luyện mô hình K-Means và đánh giá bằng Elbow Method, Silhouette Score.
- Đã tạo kết quả phân cụm và bảng thống kê cụm.
- Đã xây dựng ứng dụng demo bằng Streamlit.
- Đã hoàn thiện báo cáo Word và slide PowerPoint.

## 12. Ghi chú về dữ liệu mô phỏng

Dữ liệu trong project là dữ liệu mô phỏng, được xây dựng để phục vụ mục tiêu học tập và trình bày quy trình khai phá dữ liệu. Dữ liệu chưa phải dữ liệu thật từ một nền tảng mạng xã hội cụ thể, do các giới hạn về quyền truy cập và bảo mật thông tin cá nhân.

## 13. Ghi chú về `behavior_type`

Cột `behavior_type` được dùng để mô tả nhóm hành vi mô phỏng và hỗ trợ đối chiếu kết quả sau phân cụm. Cột này không được sử dụng làm đầu vào huấn luyện K-Means, vì bài toán trong đồ án là bài toán học không giám sát.
