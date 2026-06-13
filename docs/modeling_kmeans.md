# Xây dựng mô hình gom nhóm bằng K-Means

## 1. Mục đích

Giai đoạn này xây dựng mô hình gom nhóm hành vi người dùng mạng xã hội bằng thuật toán K-Means. Mục tiêu là chia người dùng thành các cụm hành vi tương đồng và hỗ trợ phát hiện các cụm có dấu hiệu bất thường.

File thực hiện chính:

```text
src/train_kmeans.py
```

## 2. Dữ liệu đầu vào

```text
data/processed/social_user_behavior_cleaned.csv
```

Dữ liệu đầu vào có 1000 dòng và 15 cột. Đây là dữ liệu đã làm sạch và tăng cường đặc trưng ở bước tiền xử lý.

## 3. Đặc trưng sử dụng cho mô hình

K-Means sử dụng 13 đặc trưng số:

| Nhóm | Đặc trưng |
|---|---|
| Tần suất hoạt động | `posts_per_day`, `active_hours_per_day`, `night_activity_rate` |
| Tương tác | `likes_per_day`, `comments_per_day`, `shares_per_day`, `interaction_rate`, `total_engagement_per_day`, `post_engagement_ratio` |
| Thông tin tài khoản | `friend_count`, `account_age_days` |
| Rủi ro | `report_rate`, `risk_score` |

Các cột không dùng làm đầu vào mô hình:

- `user_id`: chỉ là mã định danh người dùng.
- `behavior_type`: chỉ dùng để mô tả nhóm mô phỏng và đối chiếu sau phân cụm.

## 4. Chuẩn hóa dữ liệu

Dữ liệu được chuẩn hóa bằng `StandardScaler` trước khi đưa vào K-Means. Việc chuẩn hóa là cần thiết vì các đặc trưng có thang đo khác nhau, ví dụ `friend_count` có thể lớn hơn nhiều so với `report_rate`.

Sau chuẩn hóa, các đặc trưng có trung bình xấp xỉ 0 và độ lệch chuẩn xấp xỉ 1, giúp thuật toán tính khoảng cách công bằng hơn giữa các đặc trưng.

## 5. Xác định số cụm bằng Elbow Method

Elbow Method được chạy với K từ 2 đến 10. Với mỗi K, chương trình huấn luyện K-Means và tính `inertia`, tức tổng khoảng cách bình phương từ các điểm dữ liệu đến tâm cụm gần nhất.

Biểu đồ kết quả:

```text
images/elbow_method.png
```

## 6. Đánh giá bằng Silhouette Score

Silhouette Score được tính với K từ 2 đến 10. Điểm số nằm trong khoảng từ -1 đến 1; giá trị càng cao thể hiện cụm càng tách biệt và gắn kết tốt hơn.

Kết quả từ `data/processed/silhouette_scores.csv`:

| K | Silhouette Score |
|---:|---:|
| 2 | 0.3954 |
| 3 | 0.4829 |
| 4 | 0.5083 |
| 5 | 0.5081 |
| 6 | 0.4867 |
| 7 | 0.4799 |
| 8 | 0.3284 |
| 9 | 0.3101 |
| 10 | 0.3073 |

Biểu đồ kết quả:

```text
images/silhouette_scores.png
```

## 7. Lựa chọn số cụm

Nhóm chọn `K = 5`. Lý do là K = 4 và K = 5 có Silhouette Score gần tương đương, trong đó K = 5 phù hợp hơn với định hướng phân tích 5 nhóm hành vi chính: người dùng bình thường, người dùng tương tác cao, spam, bot/tài khoản ảo và tài khoản bị report nhiều.

## 8. Kết quả đầu ra

Sau khi huấn luyện, chương trình tạo các file:

```text
data/processed/clustered_users.csv
data/processed/cluster_summary.csv
data/processed/silhouette_scores.csv
```

Ý nghĩa:

| File | Ý nghĩa |
|---|---|
| `clustered_users.csv` | Dữ liệu người dùng kèm cột `cluster` và `cluster_label` |
| `cluster_summary.csv` | Trung bình các đặc trưng theo từng cụm |
| `silhouette_scores.csv` | Silhouette Score với K từ 2 đến 10 |

`clustered_users.csv` có 1000 dòng và 17 cột.

## 9. Kết quả phân cụm

Số lượng người dùng theo `cluster_label`:

| Nhãn cụm | Số lượng |
|---|---:|
| Người dùng bình thường | 416 |
| Người dùng tương tác cao | 186 |
| Nghi ngờ spam | 150 |
| Nghi ngờ bot/tài khoản ảo | 150 |
| Tài khoản bị report nhiều | 98 |

## 10. Thống kê đặc trưng từng cụm

| Cluster | posts/day | active hours | night rate | report rate | engagement/post | risk score | cluster_label |
|---:|---:|---:|---:|---:|---:|---:|---|
| 0 | 3.255 | 3.564 | 0.154 | 0.028 | 63.349 | 0.079 | Người dùng bình thường |
| 1 | 64.807 | 10.264 | 0.558 | 0.491 | 3.804 | 0.537 | Nghi ngờ spam |
| 2 | 6.161 | 6.938 | 0.241 | 0.015 | 280.328 | 0.120 | Người dùng tương tác cao |
| 3 | 8.031 | 8.395 | 0.458 | 0.708 | 92.987 | 0.472 | Tài khoản bị report nhiều |
| 4 | 30.447 | 20.832 | 0.806 | 0.286 | 22.740 | 0.505 | Nghi ngờ bot/tài khoản ảo |

Diễn giải:

- Cluster 1 có `posts_per_day` cao nhưng `post_engagement_ratio` thấp, phù hợp với nhóm nghi ngờ spam.
- Cluster 4 có `active_hours_per_day` và `night_activity_rate` cao, phù hợp với nhóm nghi ngờ bot/tài khoản ảo.
- Cluster 3 có `report_rate` cao nhất, phù hợp với nhóm tài khoản bị report nhiều.
- Cluster 2 có `post_engagement_ratio` cao và `report_rate` thấp, phù hợp với nhóm người dùng tương tác cao.
- Cluster 0 có các chỉ số ở mức ổn định, phù hợp với nhóm người dùng bình thường.

## 11. Biểu đồ kết quả

Các biểu đồ được lưu trong thư mục `images`:

| Biểu đồ | Ý nghĩa |
|---|---|
| `elbow_method.png` | Hỗ trợ xác định số cụm |
| `silhouette_scores.png` | So sánh chất lượng phân cụm theo K |
| `cluster_count.png` | Số lượng người dùng theo cụm |
| `cluster_posts_vs_engagement.png` | Quan hệ giữa số bài đăng và tương tác trên mỗi bài |
| `cluster_active_vs_night.png` | Quan hệ giữa thời gian hoạt động và tỷ lệ hoạt động ban đêm |
| `cluster_pca_2d.png` | Trực quan hóa cụm sau khi giảm chiều bằng PCA |

PCA chỉ dùng để trực quan hóa. K-Means vẫn được huấn luyện trên 13 đặc trưng đã chuẩn hóa.
