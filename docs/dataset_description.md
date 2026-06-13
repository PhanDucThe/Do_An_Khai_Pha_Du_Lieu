# Mô tả bộ dữ liệu

## 1. Tên và đường dẫn dữ liệu

Bộ dữ liệu sử dụng trong đồ án là dữ liệu hành vi người dùng mạng xã hội.

```text
data/raw/social_user_behavior.csv
```

Bộ dữ liệu được xây dựng để phục vụ đề tài "Ứng dụng kỹ thuật gom nhóm trong phát hiện hành vi bất thường của người dùng mạng xã hội".

## 2. Nguồn và mục đích xây dựng dữ liệu

Dữ liệu hiện tại là dữ liệu mô phỏng do hạn chế truy cập dữ liệu thật từ các nền tảng mạng xã hội và yêu cầu bảo vệ thông tin cá nhân. Mỗi dòng dữ liệu tương ứng với một người dùng mạng xã hội.

Mục đích của bộ dữ liệu là mô phỏng các nhóm hành vi khác nhau để phục vụ quá trình tiền xử lý, trực quan hóa, huấn luyện K-Means và phân tích các cụm có dấu hiệu bất thường.

## 3. Quy mô dữ liệu

Dữ liệu gốc có 1000 dòng và 12 cột.

Phân bố theo `behavior_type`:

| Nhóm hành vi | Số lượng |
|---|---:|
| normal_user | 400 |
| high_engagement_user | 200 |
| spam_account | 150 |
| bot_account | 150 |
| high_report_account | 100 |
| Tổng cộng | 1000 |

## 4. Danh sách thuộc tính

| Thuộc tính | Ý nghĩa |
|---|---|
| `user_id` | Mã định danh người dùng |
| `posts_per_day` | Số bài đăng trung bình mỗi ngày |
| `likes_per_day` | Số lượt thích trung bình mỗi ngày |
| `comments_per_day` | Số bình luận trung bình mỗi ngày |
| `shares_per_day` | Số lượt chia sẻ trung bình mỗi ngày |
| `active_hours_per_day` | Số giờ hoạt động trung bình mỗi ngày, trong khoảng 0 đến 24 |
| `night_activity_rate` | Tỷ lệ hoạt động ban đêm, trong khoảng 0 đến 1 |
| `friend_count` | Số bạn bè hoặc người theo dõi |
| `account_age_days` | Tuổi tài khoản tính theo ngày |
| `report_rate` | Tỷ lệ bị báo cáo, trong khoảng 0 đến 1 |
| `behavior_type` | Nhóm hành vi mô phỏng ban đầu |
| `interaction_rate` | Số lượt tương tác trung bình trên mỗi bài đăng |

## 5. Các nhóm hành vi mô phỏng

| Nhóm hành vi | Đặc điểm mô phỏng |
|---|---|
| `normal_user` | Hoạt động ở mức vừa phải, tương tác ổn định, tỷ lệ bị báo cáo thấp |
| `high_engagement_user` | Tương tác cao, nhiều lượt thích, bình luận, chia sẻ |
| `spam_account` | Đăng nhiều bài, tương tác trên mỗi bài thấp hoặc có dấu hiệu gây nhiễu |
| `bot_account` | Hoạt động nhiều giờ, tỷ lệ hoạt động ban đêm cao, hành vi kém tự nhiên |
| `high_report_account` | Tỷ lệ bị báo cáo cao, có nguy cơ gây phản hồi tiêu cực |

`behavior_type` chỉ dùng để mô tả nhóm mô phỏng và đối chiếu sau phân cụm. Cột này không được đưa vào huấn luyện K-Means vì bài toán là học không giám sát.

## 6. Công thức `interaction_rate`

```text
interaction_rate = (likes_per_day + comments_per_day + shares_per_day) / posts_per_day
```

Nếu `posts_per_day` bằng 0, chương trình thay mẫu số bằng 1 để tránh lỗi chia cho 0.

## 7. Kiểm tra chất lượng dữ liệu

Bộ dữ liệu đã được kiểm tra theo các điều kiện cơ bản:

- Có đủ 1000 dòng dữ liệu.
- Có đủ 5 nhóm hành vi mô phỏng.
- `active_hours_per_day` nằm trong khoảng 0 đến 24.
- `night_activity_rate` và `report_rate` nằm trong khoảng 0 đến 1.
- Các cột số lượng không âm.
- `interaction_rate` được tính từ lượt thích, bình luận, chia sẻ và số bài đăng.

## 8. Giới hạn của bộ dữ liệu

Dữ liệu chỉ mô phỏng hành vi dạng số và chưa phản ánh đầy đủ sự phức tạp của dữ liệu mạng xã hội thật. Bộ dữ liệu không bao gồm nội dung bài đăng, bình luận, hình ảnh, video hoặc quan hệ giữa người dùng.
