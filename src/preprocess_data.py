import os
import sys
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.preprocessing import StandardScaler


RAW_DATA_PATH = "data/raw/social_user_behavior.csv"
PROCESSED_DATA_PATH = "data/processed/social_user_behavior_cleaned.csv"
SCALED_DATA_PATH = "data/processed/social_user_behavior_scaled.csv"
IMAGE_DIR = "images"


NUMERIC_COLUMNS = [
    "posts_per_day",
    "likes_per_day",
    "comments_per_day",
    "shares_per_day",
    "active_hours_per_day",
    "night_activity_rate",
    "friend_count",
    "account_age_days",
    "report_rate",
    "interaction_rate"
]


def load_data(file_path):
    """
    Đọc dữ liệu từ file CSV.
    """
    df = pd.read_csv(file_path)
    return df


def check_missing_values(df):
    """
    Kiểm tra số lượng giá trị thiếu trên từng cột.
    """
    return df.isnull().sum()


def handle_missing_values(df):
    """
    Xử lý dữ liệu thiếu.
    - Cột số: thay bằng median.
    - Cột phân loại: thay bằng mode.
    """
    df = df.copy()

    for col in df.columns:
        if df[col].isnull().sum() > 0:
            if pd.api.types.is_numeric_dtype(df[col]):
                df[col] = df[col].fillna(df[col].median())
            else:
                df[col] = df[col].fillna(df[col].mode()[0])

    return df


def remove_duplicates(df):
    """
    Loại bỏ các dòng bị trùng lặp.
    """
    df = df.copy()
    before = df.shape[0]
    df = df.drop_duplicates()
    after = df.shape[0]

    removed = before - after
    return df, removed


def validate_and_fix_values(df):
    """
    Kiểm tra và đưa các giá trị về khoảng hợp lệ.
    """
    df = df.copy()

    # Các cột dạng số đếm không được âm
    count_columns = [
        "posts_per_day",
        "likes_per_day",
        "comments_per_day",
        "shares_per_day",
        "friend_count",
        "account_age_days",
        "interaction_rate"
    ]

    for col in count_columns:
        if col in df.columns:
            df[col] = df[col].clip(lower=0)

    # Số giờ hoạt động phải nằm trong khoảng 0 đến 24
    if "active_hours_per_day" in df.columns:
        df["active_hours_per_day"] = df["active_hours_per_day"].clip(0, 24)

    # Tỷ lệ phải nằm trong khoảng 0 đến 1
    rate_columns = ["night_activity_rate", "report_rate"]

    for col in rate_columns:
        if col in df.columns:
            df[col] = df[col].clip(0, 1)

    return df


def add_new_features(df):
    """
    Tăng cường dữ liệu bằng cách tạo thêm các đặc trưng mới.
    """
    df = df.copy()

    df["total_engagement_per_day"] = (
        df["likes_per_day"] +
        df["comments_per_day"] +
        df["shares_per_day"]
    )

    # Tránh chia cho 0
    df["post_engagement_ratio"] = (
        df["total_engagement_per_day"] / df["posts_per_day"].replace(0, 1)
    ).round(2)

    max_posts = df["posts_per_day"].max()
    normalized_posts = df["posts_per_day"] / max_posts if max_posts > 0 else 0
    normalized_active_hours = df["active_hours_per_day"] / 24

    df["risk_score"] = (
        0.4 * df["report_rate"] +
        0.3 * df["night_activity_rate"] +
        0.2 * normalized_posts +
        0.1 * normalized_active_hours
    ).round(3)

    return df


def save_dataframe(df, file_path):
    """
    Lưu DataFrame ra file CSV.
    """
    output_dir = os.path.dirname(file_path)

    if output_dir:
        os.makedirs(output_dir, exist_ok=True)

    df.to_csv(file_path, index=False, encoding="utf-8-sig")


def save_descriptive_statistics(df):
    """
    Lưu thống kê mô tả vào file CSV để dùng trong báo cáo.
    """
    stats_path = "data/processed/descriptive_statistics.csv"
    os.makedirs(os.path.dirname(stats_path), exist_ok=True)
    stats = df.describe()
    stats.to_csv(stats_path, encoding="utf-8-sig")
    return stats_path


def create_behavior_type_count_chart(df):
    """
    Vẽ biểu đồ số lượng người dùng theo nhóm hành vi mô phỏng.
    """
    os.makedirs(IMAGE_DIR, exist_ok=True)

    plt.figure(figsize=(10, 6))
    sns.countplot(data=df, x="behavior_type", order=df["behavior_type"].value_counts().index)
    plt.title("Số lượng người dùng theo nhóm hành vi mô phỏng")
    plt.xlabel("Nhóm hành vi")
    plt.ylabel("Số lượng người dùng")
    plt.xticks(rotation=30, ha="right")
    plt.tight_layout()

    output_path = os.path.join(IMAGE_DIR, "behavior_type_count.png")
    plt.savefig(output_path, dpi=300)
    plt.close()

    return output_path


def create_posts_distribution_chart(df):
    """
    Vẽ biểu đồ phân bố số bài đăng mỗi ngày.
    """
    os.makedirs(IMAGE_DIR, exist_ok=True)

    plt.figure(figsize=(10, 6))
    sns.histplot(df["posts_per_day"], bins=30, kde=True)
    plt.title("Phân bố số bài đăng trung bình mỗi ngày")
    plt.xlabel("Số bài đăng mỗi ngày")
    plt.ylabel("Số lượng người dùng")
    plt.tight_layout()

    output_path = os.path.join(IMAGE_DIR, "posts_per_day_distribution.png")
    plt.savefig(output_path, dpi=300)
    plt.close()

    return output_path


def create_active_hours_distribution_chart(df):
    """
    Vẽ biểu đồ phân bố số giờ hoạt động mỗi ngày.
    """
    os.makedirs(IMAGE_DIR, exist_ok=True)

    plt.figure(figsize=(10, 6))
    sns.histplot(df["active_hours_per_day"], bins=30, kde=True)
    plt.title("Phân bố số giờ hoạt động trung bình mỗi ngày")
    plt.xlabel("Số giờ hoạt động mỗi ngày")
    plt.ylabel("Số lượng người dùng")
    plt.tight_layout()

    output_path = os.path.join(IMAGE_DIR, "active_hours_distribution.png")
    plt.savefig(output_path, dpi=300)
    plt.close()

    return output_path


def create_posts_vs_engagement_chart(df):
    """
    Vẽ biểu đồ quan hệ giữa số bài đăng và tỷ lệ tương tác.
    """
    os.makedirs(IMAGE_DIR, exist_ok=True)

    plt.figure(figsize=(10, 6))
    sns.scatterplot(
        data=df,
        x="posts_per_day",
        y="post_engagement_ratio",
        hue="behavior_type",
        alpha=0.7
    )
    plt.title("Quan hệ giữa số bài đăng và tỷ lệ tương tác")
    plt.xlabel("Số bài đăng mỗi ngày")
    plt.ylabel("Tỷ lệ tương tác trên mỗi bài")
    plt.tight_layout()

    output_path = os.path.join(IMAGE_DIR, "posts_vs_engagement.png")
    plt.savefig(output_path, dpi=300)
    plt.close()

    return output_path


def create_active_vs_night_chart(df):
    """
    Vẽ biểu đồ quan hệ giữa thời gian hoạt động và tỷ lệ hoạt động ban đêm.
    """
    os.makedirs(IMAGE_DIR, exist_ok=True)

    plt.figure(figsize=(10, 6))
    sns.scatterplot(
        data=df,
        x="active_hours_per_day",
        y="night_activity_rate",
        hue="behavior_type",
        alpha=0.7
    )
    plt.title("Quan hệ giữa thời gian hoạt động và tỷ lệ hoạt động ban đêm")
    plt.xlabel("Số giờ hoạt động mỗi ngày")
    plt.ylabel("Tỷ lệ hoạt động ban đêm")
    plt.tight_layout()

    output_path = os.path.join(IMAGE_DIR, "active_hours_vs_night_rate.png")
    plt.savefig(output_path, dpi=300)
    plt.close()

    return output_path


def create_correlation_heatmap(df):
    """
    Vẽ heatmap tương quan giữa các đặc trưng số.
    """
    os.makedirs(IMAGE_DIR, exist_ok=True)

    numeric_df = df.select_dtypes(include=["number"])

    plt.figure(figsize=(12, 8))
    sns.heatmap(numeric_df.corr(), annot=False, cmap="coolwarm")
    plt.title("Ma trận tương quan giữa các đặc trưng số")
    plt.tight_layout()

    output_path = os.path.join(IMAGE_DIR, "correlation_heatmap.png")
    plt.savefig(output_path, dpi=300)
    plt.close()

    return output_path


def create_scaled_dataset(df):
    """
    Chuẩn hóa dữ liệu số bằng StandardScaler.
    File chuẩn hóa sẽ dùng cho bước xây dựng mô hình.
    """
    df_scaled = df.copy()

    feature_columns = [
        "posts_per_day",
        "likes_per_day",
        "comments_per_day",
        "shares_per_day",
        "active_hours_per_day",
        "night_activity_rate",
        "friend_count",
        "account_age_days",
        "report_rate",
        "interaction_rate",
        "total_engagement_per_day",
        "post_engagement_ratio",
        "risk_score"
    ]

    scaler = StandardScaler()
    scaled_values = scaler.fit_transform(df_scaled[feature_columns])

    scaled_columns = [f"{col}_scaled" for col in feature_columns]
    scaled_df = pd.DataFrame(scaled_values, columns=scaled_columns)

    result_df = pd.concat(
        [
            df_scaled[["user_id", "behavior_type"]],
            scaled_df
        ],
        axis=1
    )

    return result_df


def main():
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")

    print("Bắt đầu xử lý dữ liệu...")

    df = load_data(RAW_DATA_PATH)

    print("\n1. Kích thước dữ liệu ban đầu:")
    print(df.shape)

    print("\n2. Kiểm tra dữ liệu thiếu trước xử lý:")
    print(check_missing_values(df))

    df = handle_missing_values(df)

    print("\n3. Kiểm tra dữ liệu thiếu sau xử lý:")
    print(check_missing_values(df))

    df, removed_duplicates = remove_duplicates(df)

    print(f"\n4. Số dòng trùng lặp đã loại bỏ: {removed_duplicates}")

    df = validate_and_fix_values(df)

    print("\n5. Đã kiểm tra và xử lý giá trị không hợp lệ.")

    df = add_new_features(df)

    print("\n6. Đã tạo thêm các đặc trưng mới:")
    print("- total_engagement_per_day")
    print("- post_engagement_ratio")
    print("- risk_score")

    save_dataframe(df, PROCESSED_DATA_PATH)
    print(f"\n7. Đã lưu dữ liệu sạch tại: {PROCESSED_DATA_PATH}")

    scaled_df = create_scaled_dataset(df)
    save_dataframe(scaled_df, SCALED_DATA_PATH)
    print(f"\n8. Đã lưu dữ liệu chuẩn hóa tại: {SCALED_DATA_PATH}")

    stats_path = save_descriptive_statistics(df)
    print(f"\n9. Đã lưu thống kê mô tả tại: {stats_path}")

    print("\n10. Đang tạo biểu đồ...")

    chart_paths = [
        create_behavior_type_count_chart(df),
        create_posts_distribution_chart(df),
        create_active_hours_distribution_chart(df),
        create_posts_vs_engagement_chart(df),
        create_active_vs_night_chart(df),
        create_correlation_heatmap(df)
    ]

    print("\nCác biểu đồ đã tạo:")
    for path in chart_paths:
        print("-", path)

    print("\nHoàn thành bước làm sạch, tăng cường và phân tích dữ liệu ban đầu!")


if __name__ == "__main__":
    main()
