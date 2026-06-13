import os
import sys

os.environ.setdefault("OMP_NUM_THREADS", "4")
os.environ.setdefault("LOKY_MAX_CPU_COUNT", "4")

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.decomposition import PCA


INPUT_DATA_PATH = "data/processed/social_user_behavior_cleaned.csv"

CLUSTERED_USERS_PATH = "data/processed/clustered_users.csv"
CLUSTER_SUMMARY_PATH = "data/processed/cluster_summary.csv"
SILHOUETTE_SCORES_PATH = "data/processed/silhouette_scores.csv"

IMAGE_DIR = "images"

FEATURE_COLUMNS = [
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


def load_data(file_path):
    """
    Đọc dữ liệu đã làm sạch.
    """
    return pd.read_csv(file_path)


def prepare_features(df):
    """
    Chọn các đặc trưng số và chuẩn hóa bằng StandardScaler.
    """
    X = df[FEATURE_COLUMNS]

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    return X, X_scaled, scaler


def run_elbow_method(X_scaled, k_min=2, k_max=10):
    """
    Chạy Elbow Method để tính inertia với nhiều giá trị K.
    """
    k_values = list(range(k_min, k_max + 1))
    inertias = []

    for k in k_values:
        kmeans = KMeans(
            n_clusters=k,
            random_state=42,
            n_init=10
        )
        kmeans.fit(X_scaled)
        inertias.append(kmeans.inertia_)

    elbow_df = pd.DataFrame({
        "k": k_values,
        "inertia": inertias
    })

    return elbow_df


def run_silhouette_analysis(X_scaled, k_min=2, k_max=10):
    """
    Tính Silhouette Score với nhiều giá trị K.
    """
    k_values = list(range(k_min, k_max + 1))
    scores = []

    for k in k_values:
        kmeans = KMeans(
            n_clusters=k,
            random_state=42,
            n_init=10
        )
        labels = kmeans.fit_predict(X_scaled)
        score = silhouette_score(X_scaled, labels)

        scores.append(score)

    silhouette_df = pd.DataFrame({
        "k": k_values,
        "silhouette_score": scores
    })

    return silhouette_df


def train_final_kmeans(X_scaled, n_clusters=5):
    """
    Huấn luyện mô hình K-Means chính thức.
    """
    kmeans = KMeans(
        n_clusters=n_clusters,
        random_state=42,
        n_init=10
    )

    labels = kmeans.fit_predict(X_scaled)

    return kmeans, labels


def assign_cluster_meaning(cluster_summary):
    """
    Gán ý nghĩa cụm dựa trên đặc trưng trung bình của từng cụm.

    Lưu ý:
    Đây là phần diễn giải sau khi mô hình đã gom nhóm.
    K-Means không tự đặt tên cụm.
    """
    cluster_labels = {}

    for cluster_id, row in cluster_summary.iterrows():
        posts = row["posts_per_day"]
        likes = row["likes_per_day"]
        comments = row["comments_per_day"]
        active_hours = row["active_hours_per_day"]
        night_rate = row["night_activity_rate"]
        report_rate = row["report_rate"]
        interaction = row["post_engagement_ratio"]
        risk_score = row["risk_score"]

        if posts >= 30 and interaction < 20:
            label = "Nghi ngờ spam"
        elif active_hours >= 18 and night_rate >= 0.6:
            label = "Nghi ngờ bot/tài khoản ảo"
        elif report_rate >= 0.4:
            label = "Tài khoản bị report nhiều"
        elif likes >= 300 and comments >= 50 and report_rate < 0.1:
            label = "Người dùng tương tác cao"
        elif risk_score >= 0.4:
            label = "Nhóm có rủi ro cao"
        else:
            label = "Người dùng bình thường"

        cluster_labels[cluster_id] = label

    return cluster_labels


def create_cluster_summary(df):
    """
    Tạo bảng thống kê trung bình từng cụm.
    """
    summary = df.groupby("cluster")[FEATURE_COLUMNS].mean().round(3)

    cluster_labels = assign_cluster_meaning(summary)

    summary["cluster_label"] = summary.index.map(cluster_labels)

    return summary


def save_dataframe(df, file_path):
    """
    Lưu DataFrame ra file CSV.
    """
    output_dir = os.path.dirname(file_path)

    if output_dir:
        os.makedirs(output_dir, exist_ok=True)

    df.to_csv(file_path, index=False, encoding="utf-8-sig")


def save_cluster_summary(summary, file_path):
    """
    Lưu bảng thống kê cụm.
    """
    output_dir = os.path.dirname(file_path)

    if output_dir:
        os.makedirs(output_dir, exist_ok=True)

    summary.to_csv(file_path, encoding="utf-8-sig")


def create_elbow_chart(elbow_df):
    """
    Vẽ biểu đồ Elbow Method.
    """
    os.makedirs(IMAGE_DIR, exist_ok=True)

    plt.figure(figsize=(8, 5))
    plt.plot(elbow_df["k"], elbow_df["inertia"], marker="o")
    plt.title("Elbow Method để xác định số cụm phù hợp")
    plt.xlabel("Số cụm K")
    plt.ylabel("Inertia")
    plt.xticks(elbow_df["k"])
    plt.tight_layout()

    output_path = os.path.join(IMAGE_DIR, "elbow_method.png")
    plt.savefig(output_path, dpi=300)
    plt.close()

    return output_path


def create_silhouette_chart(silhouette_df):
    """
    Vẽ biểu đồ Silhouette Score.
    """
    os.makedirs(IMAGE_DIR, exist_ok=True)

    plt.figure(figsize=(8, 5))
    plt.plot(
        silhouette_df["k"],
        silhouette_df["silhouette_score"],
        marker="o"
    )
    plt.title("Silhouette Score theo số cụm K")
    plt.xlabel("Số cụm K")
    plt.ylabel("Silhouette Score")
    plt.xticks(silhouette_df["k"])
    plt.tight_layout()

    output_path = os.path.join(IMAGE_DIR, "silhouette_scores.png")
    plt.savefig(output_path, dpi=300)
    plt.close()

    return output_path


def create_cluster_count_chart(df):
    """
    Vẽ biểu đồ số lượng người dùng trong từng cụm.
    """
    os.makedirs(IMAGE_DIR, exist_ok=True)

    plt.figure(figsize=(8, 5))
    sns.countplot(data=df, x="cluster", order=sorted(df["cluster"].unique()))
    plt.title("Số lượng người dùng trong từng cụm")
    plt.xlabel("Cụm")
    plt.ylabel("Số lượng người dùng")
    plt.tight_layout()

    output_path = os.path.join(IMAGE_DIR, "cluster_count.png")
    plt.savefig(output_path, dpi=300)
    plt.close()

    return output_path


def create_posts_vs_engagement_cluster_chart(df):
    """
    Vẽ biểu đồ phân cụm theo số bài đăng và tỷ lệ tương tác.
    """
    os.makedirs(IMAGE_DIR, exist_ok=True)

    plt.figure(figsize=(10, 6))
    sns.scatterplot(
        data=df,
        x="posts_per_day",
        y="post_engagement_ratio",
        hue="cluster",
        palette="tab10",
        alpha=0.75
    )
    plt.title("Phân cụm theo số bài đăng và tỷ lệ tương tác")
    plt.xlabel("Số bài đăng mỗi ngày")
    plt.ylabel("Tỷ lệ tương tác trên mỗi bài")
    plt.tight_layout()

    output_path = os.path.join(IMAGE_DIR, "cluster_posts_vs_engagement.png")
    plt.savefig(output_path, dpi=300)
    plt.close()

    return output_path


def create_active_vs_night_cluster_chart(df):
    """
    Vẽ biểu đồ phân cụm theo thời gian hoạt động và tỷ lệ hoạt động ban đêm.
    """
    os.makedirs(IMAGE_DIR, exist_ok=True)

    plt.figure(figsize=(10, 6))
    sns.scatterplot(
        data=df,
        x="active_hours_per_day",
        y="night_activity_rate",
        hue="cluster",
        palette="tab10",
        alpha=0.75
    )
    plt.title("Phân cụm theo thời gian hoạt động và tỷ lệ hoạt động ban đêm")
    plt.xlabel("Số giờ hoạt động mỗi ngày")
    plt.ylabel("Tỷ lệ hoạt động ban đêm")
    plt.tight_layout()

    output_path = os.path.join(IMAGE_DIR, "cluster_active_vs_night.png")
    plt.savefig(output_path, dpi=300)
    plt.close()

    return output_path


def create_pca_cluster_chart(X_scaled, labels):
    """
    Giảm chiều dữ liệu bằng PCA về 2 chiều để trực quan hóa cụm.
    """
    os.makedirs(IMAGE_DIR, exist_ok=True)

    pca = PCA(n_components=2, random_state=42)
    X_pca = pca.fit_transform(X_scaled)

    pca_df = pd.DataFrame({
        "PC1": X_pca[:, 0],
        "PC2": X_pca[:, 1],
        "cluster": labels
    })

    plt.figure(figsize=(10, 6))
    sns.scatterplot(
        data=pca_df,
        x="PC1",
        y="PC2",
        hue="cluster",
        palette="tab10",
        alpha=0.75
    )
    plt.title("Trực quan hóa cụm bằng PCA 2 chiều")
    plt.xlabel("Thành phần chính 1")
    plt.ylabel("Thành phần chính 2")
    plt.tight_layout()

    output_path = os.path.join(IMAGE_DIR, "cluster_pca_2d.png")
    plt.savefig(output_path, dpi=300)
    plt.close()

    return output_path


def main():
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")

    print("Bắt đầu xây dựng mô hình K-Means...")

    df = load_data(INPUT_DATA_PATH)

    print("\n1. Kích thước dữ liệu:")
    print(df.shape)

    print("\n2. Các đặc trưng được đưa vào mô hình:")
    for col in FEATURE_COLUMNS:
        print("-", col)

    X, X_scaled, scaler = prepare_features(df)

    print("\n3. Đã chuẩn hóa dữ liệu bằng StandardScaler.")

    elbow_df = run_elbow_method(X_scaled, k_min=2, k_max=10)
    silhouette_df = run_silhouette_analysis(X_scaled, k_min=2, k_max=10)

    save_dataframe(silhouette_df, SILHOUETTE_SCORES_PATH)

    print("\n4. Kết quả Elbow Method:")
    print(elbow_df)

    print("\n5. Kết quả Silhouette Score:")
    print(silhouette_df)

    selected_k = 5
    print(f"\n6. Số cụm được chọn: K = {selected_k}")

    kmeans, labels = train_final_kmeans(X_scaled, n_clusters=selected_k)

    df["cluster"] = labels

    cluster_summary = create_cluster_summary(df)

    cluster_label_map = cluster_summary["cluster_label"].to_dict()
    df["cluster_label"] = df["cluster"].map(cluster_label_map)

    save_dataframe(df, CLUSTERED_USERS_PATH)
    save_cluster_summary(cluster_summary, CLUSTER_SUMMARY_PATH)

    print(f"\n7. Đã lưu kết quả phân cụm tại: {CLUSTERED_USERS_PATH}")
    print(f"8. Đã lưu thống kê cụm tại: {CLUSTER_SUMMARY_PATH}")
    print(f"9. Đã lưu Silhouette Score tại: {SILHOUETTE_SCORES_PATH}")

    print("\n10. Bảng thống kê trung bình từng cụm:")
    print(cluster_summary)

    print("\n11. Đang tạo biểu đồ...")

    chart_paths = [
        create_elbow_chart(elbow_df),
        create_silhouette_chart(silhouette_df),
        create_cluster_count_chart(df),
        create_posts_vs_engagement_cluster_chart(df),
        create_active_vs_night_cluster_chart(df),
        create_pca_cluster_chart(X_scaled, labels)
    ]

    print("\nCác biểu đồ đã tạo:")
    for path in chart_paths:
        print("-", path)

    print("\nHoàn thành bước xây dựng mô hình K-Means!")


if __name__ == "__main__":
    main()
