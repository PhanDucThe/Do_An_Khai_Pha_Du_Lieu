# Làm sạch, tăng cường và phân tích dữ liệu ban đầu

## 1. Mục đích

Giai đoạn tiền xử lý nhằm kiểm tra chất lượng dữ liệu, xử lý lỗi cơ bản, tạo thêm đặc trưng hành vi và chuẩn hóa dữ liệu trước khi huấn luyện K-Means.

File thực hiện chính:

```text
src/preprocess_data.py
```

## 2. Dữ liệu đầu vào

```text
data/raw/social_user_behavior.csv
```

Dữ liệu gốc có 1000 dòng và 12 cột. Mỗi dòng tương ứng với một người dùng mạng xã hội.

## 3. Làm sạch dữ liệu

Các bước kiểm tra và xử lý gồm:

- Kiểm tra missing value bằng `isnull().sum()`.
- Xử lý missing value: cột số thay bằng trung vị, cột phân loại thay bằng giá trị xuất hiện nhiều nhất.
- Loại bỏ dữ liệu trùng lặp bằng `drop_duplicates()`.
- Kiểm tra miền giá trị hợp lệ.

Điều kiện hợp lệ:

| Thuộc tính | Điều kiện |
|---|---|
| `posts_per_day`, `likes_per_day`, `comments_per_day`, `shares_per_day` | Lớn hơn hoặc bằng 0 |
| `active_hours_per_day` | Từ 0 đến 24 |
| `night_activity_rate` | Từ 0 đến 1 |
| `friend_count`, `account_age_days` | Lớn hơn hoặc bằng 0 |
| `report_rate` | Từ 0 đến 1 |
| `interaction_rate` | Lớn hơn hoặc bằng 0 |

Với dữ liệu hiện tại, không phát sinh missing value hoặc dòng trùng lặp sau kiểm tra.

## 4. Tăng cường dữ liệu

Ba đặc trưng mới được tạo để hỗ trợ phân tích hành vi bất thường:

### 4.1. `total_engagement_per_day`

```text
total_engagement_per_day = likes_per_day + comments_per_day + shares_per_day
```

Đặc trưng này thể hiện tổng tương tác trung bình mỗi ngày.

### 4.2. `post_engagement_ratio`

```text
post_engagement_ratio = total_engagement_per_day / posts_per_day
```

Nếu `posts_per_day` bằng 0, chương trình thay mẫu số bằng 1 để tránh lỗi chia cho 0. Đặc trưng này giúp nhận diện trường hợp đăng nhiều nhưng tương tác trên mỗi bài thấp.

### 4.3. `risk_score`

```text
risk_score = 0.4 * report_rate
           + 0.3 * night_activity_rate
           + 0.2 * normalized_posts_per_day
           + 0.1 * normalized_active_hours
```

Trong đó:

- `normalized_posts_per_day = posts_per_day / max(posts_per_day)`
- `normalized_active_hours = active_hours_per_day / 24`

`risk_score` là điểm rủi ro tham khảo, không phải nhãn phân loại.

## 5. Chuẩn hóa dữ liệu

Dữ liệu được chuẩn hóa bằng `StandardScaler` vì các đặc trưng có thang đo khác nhau. Ví dụ, `friend_count` có thể rất lớn, trong khi `report_rate` và `night_activity_rate` chỉ nằm trong khoảng 0 đến 1.

Các cột định danh hoặc mô tả như `user_id` và `behavior_type` không được chuẩn hóa và không dùng làm đầu vào cho K-Means.

## 6. Dữ liệu đầu ra

Sau tiền xử lý, chương trình tạo các file:

```text
data/processed/social_user_behavior_cleaned.csv
data/processed/social_user_behavior_scaled.csv
data/processed/descriptive_statistics.csv
```

Ý nghĩa:

| File | Ý nghĩa |
|---|---|
| `social_user_behavior_cleaned.csv` | Dữ liệu đã làm sạch và có thêm đặc trưng mới |
| `social_user_behavior_scaled.csv` | Dữ liệu số đã chuẩn hóa bằng `StandardScaler` |
| `descriptive_statistics.csv` | Thống kê mô tả các thuộc tính số |

Dữ liệu sạch có 1000 dòng và 15 cột. Dữ liệu chuẩn hóa cũng có 1000 dòng và 15 cột.

## 7. Biểu đồ phân tích ban đầu

Các biểu đồ được lưu trong thư mục `images`:

| Biểu đồ | Ý nghĩa |
|---|---|
| `behavior_type_count.png` | Số lượng người dùng theo `behavior_type` |
| `posts_per_day_distribution.png` | Phân bố số bài đăng trung bình mỗi ngày |
| `active_hours_distribution.png` | Phân bố số giờ hoạt động trung bình mỗi ngày |
| `posts_vs_engagement.png` | Quan hệ giữa số bài đăng và tương tác trên mỗi bài |
| `active_hours_vs_night_rate.png` | Quan hệ giữa thời gian hoạt động và tỷ lệ hoạt động ban đêm |
| `correlation_heatmap.png` | Tương quan giữa các đặc trưng số |

## 8. Kết luận

Sau bước tiền xử lý, dữ liệu đã được kiểm tra, làm sạch, tăng cường đặc trưng và chuẩn hóa. Bộ dữ liệu phù hợp để đưa vào bước huấn luyện mô hình K-Means và phân tích hành vi bất thường.
