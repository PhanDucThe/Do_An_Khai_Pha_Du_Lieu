# Mô tả ứng dụng demo Streamlit

## 1. Mục đích

Ứng dụng demo Streamlit minh họa quá trình sử dụng K-Means để gom nhóm hành vi người dùng mạng xã hội và hỗ trợ phát hiện các nhóm có dấu hiệu bất thường.

Ứng dụng giúp người dùng tải dữ liệu, chọn số cụm K, chạy mô hình, xem kết quả phân cụm, xem biểu đồ và tải file kết quả mà không cần thao tác trực tiếp với code.

File ứng dụng:

```text
app/streamlit_app.py
```

## 2. Công nghệ sử dụng

| Công nghệ | Vai trò |
|---|---|
| Python | Ngôn ngữ lập trình chính |
| Streamlit | Xây dựng giao diện demo |
| Pandas, NumPy | Đọc, kiểm tra và xử lý dữ liệu |
| Scikit-learn | `StandardScaler`, K-Means, Silhouette Score, PCA |
| Matplotlib | Trực quan hóa kết quả |

## 3. Dữ liệu đầu vào

Ứng dụng hỗ trợ hai cách nạp dữ liệu:

- Upload file CSV từ máy người dùng.
- Dùng dữ liệu mặc định trong project.

Dữ liệu mặc định:

```text
data/processed/social_user_behavior_cleaned.csv
```

Nếu cần đối chiếu dữ liệu gốc, project có file:

```text
data/raw/social_user_behavior.csv
```

## 4. Cột bắt buộc

Các cột bắt buộc để chạy mô hình:

```text
posts_per_day
likes_per_day
comments_per_day
shares_per_day
active_hours_per_day
night_activity_rate
friend_count
account_age_days
report_rate
interaction_rate
```

Nếu có `user_id` và `behavior_type`, ứng dụng vẫn hiển thị để đối chiếu. Tuy nhiên, hai cột này không được dùng làm đầu vào huấn luyện K-Means.

## 5. Chức năng chính

| Chức năng | Mô tả |
|---|---|
| Upload file CSV | Tải dữ liệu hành vi người dùng từ máy |
| Dùng dữ liệu mặc định | Sử dụng file dữ liệu đã có trong project |
| Kiểm tra dữ liệu | Kiểm tra cột bắt buộc, missing value và duplicate |
| Tăng cường đặc trưng | Tạo `total_engagement_per_day`, `post_engagement_ratio`, `risk_score` |
| Chọn số cụm K | Cho phép chọn K từ 2 đến 10 |
| Chạy K-Means | Gom nhóm người dùng dựa trên đặc trưng số |
| Gán `cluster_label` | Diễn giải ý nghĩa của từng cụm |
| Hiển thị kết quả | Bảng phân cụm, thống kê cụm, biểu đồ và danh sách bất thường |
| Tải kết quả | Tải file `clustered_users.csv` |

## 6. Công thức đặc trưng trong ứng dụng

```text
total_engagement_per_day = likes_per_day + comments_per_day + shares_per_day
```

```text
post_engagement_ratio = total_engagement_per_day / posts_per_day
```

Nếu `posts_per_day` bằng 0, ứng dụng thay mẫu số bằng 1.

```text
risk_score = 0.4 * report_rate
           + 0.3 * night_activity_rate
           + 0.2 * normalized_posts_per_day
           + 0.1 * normalized_active_hours
```

Trong đó `normalized_posts_per_day = posts_per_day / max(posts_per_day)` và `normalized_active_hours = active_hours_per_day / 24`.

## 7. Mô hình K-Means trong ứng dụng

Trước khi chạy K-Means, ứng dụng chuẩn hóa các đặc trưng số bằng `StandardScaler`. Người dùng có thể chọn số cụm K từ 2 đến 10.

Ứng dụng cũng tính Silhouette Score theo nhiều giá trị K để hỗ trợ tham khảo chất lượng phân cụm. Sau khi chạy mô hình, dữ liệu được bổ sung hai cột:

- `cluster`: mã cụm do K-Means gán.
- `cluster_label`: nhãn diễn giải dựa trên thống kê cụm.

## 8. Biểu đồ và kết quả hiển thị

Ứng dụng hiển thị:

- Bảng dữ liệu sau phân cụm.
- Bảng thống kê trung bình theo cụm.
- Biểu đồ số lượng người dùng theo cụm.
- Scatter plot theo số bài đăng và tỷ lệ tương tác.
- Scatter plot theo thời gian hoạt động và tỷ lệ hoạt động ban đêm.
- Biểu đồ PCA 2 chiều.
- Danh sách người dùng thuộc các cụm nghi ngờ bất thường.

## 9. Vai trò của ứng dụng trong đồ án

Ứng dụng Streamlit là phần demo trực quan cho toàn bộ quy trình khai phá dữ liệu: nạp dữ liệu, tiền xử lý, chuẩn hóa, gom nhóm, diễn giải cụm và hiển thị kết quả. Đây là minh chứng rằng đồ án không chỉ dừng ở xử lý dữ liệu bằng script mà còn có giao diện để trình bày và thao tác với mô hình.

## 10. Cách chạy ứng dụng

Chạy lệnh sau tại thư mục gốc của project:

```text
streamlit run app/streamlit_app.py
```

Hoặc:

```text
python -m streamlit run app/streamlit_app.py
```
