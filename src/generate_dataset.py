import os
import sys
import numpy as np
import pandas as pd


RANDOM_SEED = 42
OUTPUT_PATH = "data/raw/social_user_behavior.csv"


def create_user_record(
    user_id,
    behavior_type,
    posts_per_day,
    likes_per_day,
    comments_per_day,
    shares_per_day,
    active_hours_per_day,
    night_activity_rate,
    friend_count,
    account_age_days,
    report_rate
):
    """
    Tạo một dòng dữ liệu đại diện cho một người dùng mạng xã hội.
    """
    return {
        "user_id": user_id,
        "posts_per_day": posts_per_day,
        "likes_per_day": likes_per_day,
        "comments_per_day": comments_per_day,
        "shares_per_day": shares_per_day,
        "active_hours_per_day": round(active_hours_per_day, 2),
        "night_activity_rate": round(night_activity_rate, 3),
        "friend_count": friend_count,
        "account_age_days": account_age_days,
        "report_rate": round(report_rate, 3),
        "behavior_type": behavior_type
    }


def generate_normal_users(start_id, n_users):
    """
    Nhóm người dùng bình thường:
    - Đăng ít hoặc vừa phải
    - Tương tác ở mức trung bình
    - Thời gian hoạt động hợp lý
    - Tỷ lệ bị báo cáo thấp
    """
    records = []

    for i in range(n_users):
        user_id = f"U{start_id + i:04d}"

        posts_per_day = np.random.randint(1, 6)
        likes_per_day = np.random.randint(20, 200)
        comments_per_day = np.random.randint(5, 40)
        shares_per_day = np.random.randint(0, 20)
        active_hours_per_day = np.random.uniform(1, 6)
        night_activity_rate = np.random.uniform(0.0, 0.3)
        friend_count = np.random.randint(100, 1000)
        account_age_days = np.random.randint(300, 3000)
        report_rate = np.random.uniform(0.0, 0.05)

        records.append(create_user_record(
            user_id,
            "normal_user",
            posts_per_day,
            likes_per_day,
            comments_per_day,
            shares_per_day,
            active_hours_per_day,
            night_activity_rate,
            friend_count,
            account_age_days,
            report_rate
        ))

    return records


def generate_high_engagement_users(start_id, n_users):
    """
    Nhóm người dùng tương tác cao:
    - Đăng bài không quá bất thường
    - Lượt thích, bình luận, chia sẻ cao
    - Nhiều bạn bè/người theo dõi
    - Tỷ lệ bị báo cáo thấp
    """
    records = []

    for i in range(n_users):
        user_id = f"U{start_id + i:04d}"

        posts_per_day = np.random.randint(3, 11)
        likes_per_day = np.random.randint(300, 2000)
        comments_per_day = np.random.randint(50, 300)
        shares_per_day = np.random.randint(20, 200)
        active_hours_per_day = np.random.uniform(4, 10)
        night_activity_rate = np.random.uniform(0.1, 0.4)
        friend_count = np.random.randint(1000, 10000)
        account_age_days = np.random.randint(500, 4000)
        report_rate = np.random.uniform(0.0, 0.03)

        records.append(create_user_record(
            user_id,
            "high_engagement_user",
            posts_per_day,
            likes_per_day,
            comments_per_day,
            shares_per_day,
            active_hours_per_day,
            night_activity_rate,
            friend_count,
            account_age_days,
            report_rate
        ))

    return records


def generate_spam_accounts(start_id, n_users):
    """
    Nhóm tài khoản spam:
    - Đăng rất nhiều bài mỗi ngày
    - Tương tác thấp so với số bài đăng
    - Tỷ lệ bị báo cáo cao
    - Tuổi tài khoản thường không quá lâu
    """
    records = []

    for i in range(n_users):
        user_id = f"U{start_id + i:04d}"

        posts_per_day = np.random.randint(30, 100)
        likes_per_day = np.random.randint(5, 100)
        comments_per_day = np.random.randint(0, 20)
        shares_per_day = np.random.randint(20, 300)
        active_hours_per_day = np.random.uniform(6, 15)
        night_activity_rate = np.random.uniform(0.3, 0.8)
        friend_count = np.random.randint(10, 500)
        account_age_days = np.random.randint(10, 500)
        report_rate = np.random.uniform(0.2, 0.8)

        records.append(create_user_record(
            user_id,
            "spam_account",
            posts_per_day,
            likes_per_day,
            comments_per_day,
            shares_per_day,
            active_hours_per_day,
            night_activity_rate,
            friend_count,
            account_age_days,
            report_rate
        ))

    return records


def generate_bot_accounts(start_id, n_users):
    """
    Nhóm bot hoặc tài khoản ảo:
    - Hoạt động gần như liên tục
    - Tỷ lệ hoạt động ban đêm cao
    - Tuổi tài khoản thấp
    - Hành vi có dấu hiệu không tự nhiên
    """
    records = []

    for i in range(n_users):
        user_id = f"U{start_id + i:04d}"

        posts_per_day = np.random.randint(10, 50)
        likes_per_day = np.random.randint(50, 500)
        comments_per_day = np.random.randint(30, 200)
        shares_per_day = np.random.randint(30, 300)
        active_hours_per_day = np.random.uniform(18, 24)
        night_activity_rate = np.random.uniform(0.6, 1.0)
        friend_count = np.random.randint(0, 300)
        account_age_days = np.random.randint(1, 90)
        report_rate = np.random.uniform(0.1, 0.5)

        records.append(create_user_record(
            user_id,
            "bot_account",
            posts_per_day,
            likes_per_day,
            comments_per_day,
            shares_per_day,
            active_hours_per_day,
            night_activity_rate,
            friend_count,
            account_age_days,
            report_rate
        ))

    return records


def generate_high_report_accounts(start_id, n_users):
    """
    Nhóm tài khoản có tỷ lệ bị báo cáo cao:
    - Không nhất thiết đăng quá nhiều
    - Bình luận nhiều
    - Tỷ lệ bị báo cáo cao
    """
    records = []

    for i in range(n_users):
        user_id = f"U{start_id + i:04d}"

        posts_per_day = np.random.randint(2, 15)
        likes_per_day = np.random.randint(20, 300)
        comments_per_day = np.random.randint(100, 500)
        shares_per_day = np.random.randint(0, 100)
        active_hours_per_day = np.random.uniform(5, 12)
        night_activity_rate = np.random.uniform(0.2, 0.7)
        friend_count = np.random.randint(50, 2000)
        account_age_days = np.random.randint(100, 2000)
        report_rate = np.random.uniform(0.4, 1.0)

        records.append(create_user_record(
            user_id,
            "high_report_account",
            posts_per_day,
            likes_per_day,
            comments_per_day,
            shares_per_day,
            active_hours_per_day,
            night_activity_rate,
            friend_count,
            account_age_days,
            report_rate
        ))

    return records


def add_interaction_rate(df):
    """
    Tạo thêm đặc trưng interaction_rate.

    Ý nghĩa:
    Trung bình mỗi bài đăng nhận được bao nhiêu tương tác.
    """
    df["interaction_rate"] = (
        df["likes_per_day"] +
        df["comments_per_day"] +
        df["shares_per_day"]
    ) / df["posts_per_day"]

    df["interaction_rate"] = df["interaction_rate"].round(2)

    return df


def generate_dataset():
    """
    Sinh toàn bộ dữ liệu mô phỏng.
    """
    np.random.seed(RANDOM_SEED)

    all_records = []

    all_records.extend(generate_normal_users(start_id=1, n_users=400))
    all_records.extend(generate_high_engagement_users(start_id=401, n_users=200))
    all_records.extend(generate_spam_accounts(start_id=601, n_users=150))
    all_records.extend(generate_bot_accounts(start_id=751, n_users=150))
    all_records.extend(generate_high_report_accounts(start_id=901, n_users=100))

    df = pd.DataFrame(all_records)

    df = add_interaction_rate(df)

    # Xáo trộn dữ liệu để các nhóm không nằm liền nhau trong file CSV
    df = df.sample(frac=1, random_state=RANDOM_SEED).reset_index(drop=True)

    return df


def save_dataset(df, output_path):
    """
    Lưu dữ liệu ra file CSV.
    """
    output_dir = os.path.dirname(output_path)

    if output_dir:
        os.makedirs(output_dir, exist_ok=True)

    df.to_csv(output_path, index=False, encoding="utf-8-sig")


def main():
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")

    df = generate_dataset()
    save_dataset(df, OUTPUT_PATH)

    print("Đã tạo dữ liệu thành công!")
    print(f"Đường dẫn file: {OUTPUT_PATH}")
    print(f"Số dòng: {df.shape[0]}")
    print(f"Số cột: {df.shape[1]}")
    print("\n5 dòng đầu tiên:")
    print(df.head())


if __name__ == "__main__":
    main()
