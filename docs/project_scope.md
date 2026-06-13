# Phạm vi đồ án

## 1. Tên đề tài

Ứng dụng kỹ thuật gom nhóm trong phát hiện hành vi bất thường của người dùng mạng xã hội.

## 2. Bối cảnh và lý do chọn đề tài

Mạng xã hội có nhiều kiểu người dùng khác nhau, từ người dùng thật với hành vi tự nhiên đến tài khoản spam, bot, tài khoản ảo hoặc tài khoản thường xuyên bị báo cáo. Các nhóm tài khoản bất thường có thể làm sai lệch dữ liệu tương tác, ảnh hưởng đến chất lượng nền tảng và gây lãng phí trong phân tích người dùng hoặc quảng cáo.

Kỹ thuật gom nhóm trong khai phá dữ liệu phù hợp với bài toán này vì không yêu cầu nhãn có sẵn cho từng người dùng. Bằng cách biểu diễn mỗi người dùng bằng vector đặc trưng hành vi, mô hình có thể gom các người dùng có hành vi tương đồng và hỗ trợ phát hiện các cụm có dấu hiệu khác biệt.

## 3. Phạm vi thực hiện

Đồ án tập trung vào dữ liệu hành vi định lượng của người dùng mạng xã hội. Các đặc trưng chính gồm số bài đăng, lượt thích, bình luận, chia sẻ, thời gian hoạt động, tỷ lệ hoạt động ban đêm, số bạn bè/người theo dõi, tuổi tài khoản và tỷ lệ bị báo cáo.

Đồ án không phân tích nội dung văn bản, hình ảnh, video hoặc mạng quan hệ giữa người dùng. Kết quả phát hiện bất thường mang tính hỗ trợ phân tích, không thay thế hoàn toàn quyết định kiểm duyệt của con người.

## 4. Mục tiêu đồ án

- Xây dựng bộ dữ liệu mô phỏng hành vi người dùng mạng xã hội.
- Làm sạch, tăng cường và phân tích dữ liệu ban đầu.
- Biểu diễn mỗi người dùng bằng vector đặc trưng hành vi.
- Sử dụng K-Means để gom nhóm người dùng.
- Sử dụng Elbow Method và Silhouette Score để hỗ trợ lựa chọn, đánh giá số cụm.
- Phân tích các cụm bất thường như spam, bot/tài khoản ảo và tài khoản bị report nhiều.
- Xây dựng ứng dụng demo bằng Streamlit.

## 5. Dữ liệu sử dụng

- Dữ liệu gốc: `data/raw/social_user_behavior.csv`
- Dữ liệu sạch: `data/processed/social_user_behavior_cleaned.csv`
- Kết quả phân cụm: `data/processed/clustered_users.csv`
- Thống kê cụm: `data/processed/cluster_summary.csv`
- Điểm Silhouette: `data/processed/silhouette_scores.csv`

Dữ liệu gốc hiện có 1000 dòng và 12 cột. Dữ liệu sạch sau tiền xử lý có 1000 dòng và 15 cột.

## 6. Phương pháp và công nghệ

Thuật toán chính của đồ án là K-Means. Dữ liệu được chuẩn hóa bằng `StandardScaler` trước khi huấn luyện vì các đặc trưng có thang đo khác nhau. Cột `user_id` và `behavior_type` không được dùng làm đầu vào mô hình; `behavior_type` chỉ dùng để mô tả nhóm mô phỏng và đối chiếu kết quả.

Các công nghệ sử dụng gồm Python, Pandas, NumPy, Scikit-learn, Matplotlib, Seaborn và Streamlit.

## 7. Đầu ra của đồ án

- Bộ dữ liệu đã làm sạch và tăng cường đặc trưng.
- Dữ liệu đã chuẩn hóa phục vụ mô hình.
- Kết quả phân cụm gồm `cluster` và `cluster_label`.
- Bảng thống kê đặc trưng trung bình theo cụm.
- Biểu đồ Elbow Method, Silhouette Score và các biểu đồ trực quan hóa cụm.
- Ứng dụng Streamlit demo quy trình gom nhóm.
- Báo cáo Word và slide PowerPoint.
