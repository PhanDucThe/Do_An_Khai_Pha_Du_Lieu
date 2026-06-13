import io
import os

os.environ.setdefault("OMP_NUM_THREADS", "4")
os.environ.setdefault("LOKY_MAX_CPU_COUNT", "4")

import numpy as np
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt

from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.decomposition import PCA


# =========================
# CẤU HÌNH TRANG
# =========================

st.set_page_config(
    page_title="Phát hiện hành vi bất thường",
    page_icon="📊",
    layout="wide"
)


# =========================
# DANH SÁCH ĐẶC TRƯNG
# =========================

BASE_FEATURE_COLUMNS = [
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

MODEL_FEATURE_COLUMNS = [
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


# =========================
# HÀM XỬ LÝ DỮ LIỆU
# =========================

def load_default_data():
    """
    Đọc dữ liệu mặc định trong project nếu người dùng chưa upload file.
    """
    default_path = "data/processed/social_user_behavior_cleaned.csv"

    if os.path.exists(default_path):
        return pd.read_csv(default_path)

    raw_path = "data/raw/social_user_behavior.csv"
    if os.path.exists(raw_path):
        return pd.read_csv(raw_path)

    return None


def validate_required_columns(df):
    """
    Kiểm tra dữ liệu có đủ các cột cần thiết hay không.
    """
    missing_columns = [col for col in BASE_FEATURE_COLUMNS if col not in df.columns]

    if missing_columns:
        return False, missing_columns

    return True, []


def handle_missing_values(df):
    """
    Xử lý dữ liệu thiếu.
    """
    df = df.copy()

    for col in df.columns:
        if df[col].isnull().sum() > 0:
            if pd.api.types.is_numeric_dtype(df[col]):
                df[col] = df[col].fillna(df[col].median())
            else:
                mode_values = df[col].mode()
                fill_value = mode_values.iloc[0] if not mode_values.empty else "unknown"
                df[col] = df[col].fillna(fill_value)

    return df


def remove_duplicates(df):
    """
    Loại bỏ dòng trùng lặp.
    """
    before = df.shape[0]
    df = df.drop_duplicates()
    after = df.shape[0]

    return df, before - after


def fix_invalid_values(df):
    """
    Đưa các giá trị không hợp lệ về khoảng hợp lệ.
    """
    df = df.copy()

    non_negative_columns = [
        "posts_per_day",
        "likes_per_day",
        "comments_per_day",
        "shares_per_day",
        "friend_count",
        "account_age_days",
        "interaction_rate"
    ]

    for col in non_negative_columns:
        if col in df.columns:
            df[col] = df[col].clip(lower=0)

    if "active_hours_per_day" in df.columns:
        df["active_hours_per_day"] = df["active_hours_per_day"].clip(0, 24)

    for col in ["night_activity_rate", "report_rate"]:
        if col in df.columns:
            df[col] = df[col].clip(0, 1)

    return df


def add_new_features(df):
    """
    Tạo thêm đặc trưng phục vụ phân tích và gom nhóm.
    """
    df = df.copy()

    df["total_engagement_per_day"] = (
        df["likes_per_day"] +
        df["comments_per_day"] +
        df["shares_per_day"]
    )

    df["post_engagement_ratio"] = (
        df["total_engagement_per_day"] / df["posts_per_day"].replace(0, 1)
    ).round(2)

    max_posts = df["posts_per_day"].max()

    if max_posts == 0:
        normalized_posts = 0
    else:
        normalized_posts = df["posts_per_day"] / max_posts

    normalized_active_hours = df["active_hours_per_day"] / 24

    df["risk_score"] = (
        0.4 * df["report_rate"] +
        0.3 * df["night_activity_rate"] +
        0.2 * normalized_posts +
        0.1 * normalized_active_hours
    ).round(3)

    return df


def preprocess_data(df):
    """
    Tiền xử lý dữ liệu hoàn chỉnh trong app.
    """
    df = df.copy()

    df = handle_missing_values(df)
    df, removed_duplicates = remove_duplicates(df)
    df = fix_invalid_values(df)

    df = add_new_features(df)

    return df, removed_duplicates


def run_kmeans(df, n_clusters):
    """
    Chạy K-Means và trả về dữ liệu đã gán cụm.
    """
    X = df[MODEL_FEATURE_COLUMNS]

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    kmeans = KMeans(
        n_clusters=n_clusters,
        random_state=42,
        n_init=10
    )

    labels = kmeans.fit_predict(X_scaled)

    result_df = df.copy()
    result_df["cluster"] = labels

    return result_df, X_scaled, kmeans


def calculate_silhouette_scores(df, k_min=2, k_max=10):
    """
    Tính Silhouette Score cho nhiều giá trị K.
    """
    X = df[MODEL_FEATURE_COLUMNS]

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    scores = []

    max_valid_k = min(k_max, len(df) - 1)

    if max_valid_k < k_min:
        return pd.DataFrame(columns=["k", "silhouette_score"])

    for k in range(k_min, max_valid_k + 1):
        kmeans = KMeans(
            n_clusters=k,
            random_state=42,
            n_init=10
        )

        labels = kmeans.fit_predict(X_scaled)
        score = silhouette_score(X_scaled, labels)

        scores.append({
            "k": k,
            "silhouette_score": round(score, 4)
        })

    return pd.DataFrame(scores)


def assign_cluster_meaning(cluster_summary):
    """
    Gán ý nghĩa cụm dựa trên giá trị trung bình của từng cụm.
    """
    cluster_labels = {}

    for cluster_id, row in cluster_summary.iterrows():
        posts = row["posts_per_day"]
        likes = row["likes_per_day"]
        comments = row["comments_per_day"]
        active_hours = row["active_hours_per_day"]
        night_rate = row["night_activity_rate"]
        report_rate = row["report_rate"]
        engagement_ratio = row["post_engagement_ratio"]
        risk_score = row["risk_score"]

        if posts >= 30 and engagement_ratio < 20:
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


def create_cluster_summary(result_df):
    """
    Tạo bảng thống kê cụm.
    """
    cluster_summary = result_df.groupby("cluster")[MODEL_FEATURE_COLUMNS].mean().round(3)

    cluster_labels = assign_cluster_meaning(cluster_summary)

    cluster_summary["cluster_label"] = cluster_summary.index.map(cluster_labels)

    return cluster_summary


def add_cluster_labels(result_df, cluster_summary):
    """
    Thêm nhãn ý nghĩa cụm vào từng user.
    """
    label_map = cluster_summary["cluster_label"].to_dict()

    result_df = result_df.copy()
    result_df["cluster_label"] = result_df["cluster"].map(label_map)

    return result_df


def convert_df_to_csv(df):
    """
    Chuyển DataFrame thành CSV để tải xuống.
    """
    return df.to_csv(index=False, encoding="utf-8-sig").encode("utf-8-sig")


def display_dataframe(dataframe, rows_to_show):
    """
    Hiển thị DataFrame theo số dòng người dùng chọn ở sidebar.
    """
    total_rows = dataframe.shape[0]

    if rows_to_show == "Tất cả":
        display_df = dataframe
    else:
        display_df = dataframe.head(rows_to_show)

    shown_rows = display_df.shape[0]
    st.caption(f"Đang hiển thị {shown_rows} / {total_rows} dòng.")
    st.dataframe(display_df, use_container_width=True)


# =========================
# HÀM VẼ BIỂU ĐỒ
# =========================

def plot_cluster_count(result_df):
    """
    Biểu đồ số lượng người dùng trong từng cụm.
    """
    cluster_counts = result_df["cluster"].value_counts().sort_index()

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.bar(cluster_counts.index.astype(str), cluster_counts.values)
    ax.set_title("Số lượng người dùng trong từng cụm")
    ax.set_xlabel("Cụm")
    ax.set_ylabel("Số lượng người dùng")

    return fig


def plot_posts_vs_engagement(result_df):
    """
    Biểu đồ số bài đăng và tỷ lệ tương tác.
    """
    fig, ax = plt.subplots(figsize=(8, 5))

    scatter = ax.scatter(
        result_df["posts_per_day"],
        result_df["post_engagement_ratio"],
        c=result_df["cluster"],
        alpha=0.7
    )

    ax.set_title("Phân cụm theo số bài đăng và tỷ lệ tương tác")
    ax.set_xlabel("Số bài đăng mỗi ngày")
    ax.set_ylabel("Tỷ lệ tương tác trên mỗi bài")

    fig.colorbar(scatter, ax=ax, label="Cluster")

    return fig


def plot_active_vs_night(result_df):
    """
    Biểu đồ thời gian hoạt động và tỷ lệ hoạt động ban đêm.
    """
    fig, ax = plt.subplots(figsize=(8, 5))

    scatter = ax.scatter(
        result_df["active_hours_per_day"],
        result_df["night_activity_rate"],
        c=result_df["cluster"],
        alpha=0.7
    )

    ax.set_title("Phân cụm theo thời gian hoạt động và tỷ lệ hoạt động ban đêm")
    ax.set_xlabel("Số giờ hoạt động mỗi ngày")
    ax.set_ylabel("Tỷ lệ hoạt động ban đêm")

    fig.colorbar(scatter, ax=ax, label="Cluster")

    return fig


def plot_pca_clusters(X_scaled, result_df):
    """
    Biểu đồ PCA 2 chiều.
    """
    pca = PCA(n_components=2, random_state=42)
    X_pca = pca.fit_transform(X_scaled)

    fig, ax = plt.subplots(figsize=(8, 5))

    scatter = ax.scatter(
        X_pca[:, 0],
        X_pca[:, 1],
        c=result_df["cluster"],
        alpha=0.7
    )

    ax.set_title("Trực quan hóa cụm bằng PCA 2 chiều")
    ax.set_xlabel("Thành phần chính 1")
    ax.set_ylabel("Thành phần chính 2")

    fig.colorbar(scatter, ax=ax, label="Cluster")

    return fig


def plot_silhouette_scores(silhouette_df):
    """
    Biểu đồ Silhouette Score.
    """
    fig, ax = plt.subplots(figsize=(8, 5))

    ax.plot(
        silhouette_df["k"],
        silhouette_df["silhouette_score"],
        marker="o"
    )

    ax.set_title("Silhouette Score theo số cụm K")
    ax.set_xlabel("Số cụm K")
    ax.set_ylabel("Silhouette Score")
    ax.set_xticks(silhouette_df["k"])

    return fig


# =========================
# GIAO DIỆN STREAMLIT
# =========================

st.title("📊 Phát hiện hành vi bất thường của người dùng mạng xã hội")
st.write(
    """
    Ứng dụng sử dụng kỹ thuật gom nhóm K-Means để phân tích hành vi người dùng mạng xã hội 
    dựa trên các đặc trưng như số bài đăng, lượt thích, bình luận, thời gian hoạt động, 
    tỷ lệ hoạt động ban đêm và tỷ lệ bị báo cáo.
    """
)

st.sidebar.header("⚙️ Cấu hình")

uploaded_file = st.sidebar.file_uploader(
    "Tải lên file CSV dữ liệu người dùng",
    type=["csv"]
)

use_default_data = st.sidebar.checkbox(
    "Dùng dữ liệu mặc định trong project",
    value=True
)

n_clusters = st.sidebar.slider(
    "Chọn số cụm K",
    min_value=2,
    max_value=10,
    value=5,
    step=1
)

rows_to_show = st.sidebar.selectbox(
    "Số dòng muốn hiển thị",
    options=[10, 20, 50, 100, 200, "Tất cả"],
    index=1
)

run_model_button = st.sidebar.button("🚀 Chạy mô hình K-Means")


# =========================
# ĐỌC DỮ LIỆU
# =========================

df = None

if uploaded_file is not None:
    try:
        df = pd.read_csv(uploaded_file)
        st.success("Đã tải file CSV thành công.")
    except Exception as exc:
        st.error(f"Không đọc được file CSV: {exc}")
        st.stop()
elif use_default_data:
    df = load_default_data()
    if df is not None:
        st.info("Đang sử dụng dữ liệu mặc định trong project.")
    else:
        st.warning("Không tìm thấy dữ liệu mặc định. Vui lòng upload file CSV.")
else:
    st.warning("Vui lòng upload file CSV hoặc bật tùy chọn dùng dữ liệu mặc định.")


# =========================
# HIỂN THỊ VÀ XỬ LÝ DỮ LIỆU
# =========================

if df is not None:
    st.subheader("1. Xem dữ liệu ban đầu")

    col1, col2, col3 = st.columns(3)

    with col1:
        st.metric("Số dòng", df.shape[0])

    with col2:
        st.metric("Số cột", df.shape[1])

    with col3:
        duplicate_count = df.duplicated().sum()
        st.metric("Dòng trùng lặp", duplicate_count)

    display_dataframe(df, rows_to_show)

    st.subheader("2. Kiểm tra dữ liệu")

    is_valid, missing_columns = validate_required_columns(df)

    if not is_valid:
        st.error("File dữ liệu thiếu các cột bắt buộc sau:")
        st.write(missing_columns)
        st.stop()

    missing_df = df.isnull().sum().reset_index()
    missing_df.columns = ["column", "missing_count"]

    st.write("Số lượng giá trị thiếu theo từng cột:")
    display_dataframe(missing_df, "Tất cả")

    cleaned_df, removed_duplicates = preprocess_data(df)

    st.success("Đã tiền xử lý dữ liệu thành công.")

    col4, col5, col6 = st.columns(3)

    with col4:
        st.metric("Số dòng sau xử lý", cleaned_df.shape[0])

    with col5:
        st.metric("Số dòng trùng đã xóa", removed_duplicates)

    with col6:
        st.metric("Số đặc trưng mô hình", len(MODEL_FEATURE_COLUMNS))

    st.subheader("3. Dữ liệu sau khi tăng cường đặc trưng")

    st.write(
        """
        Ứng dụng đã tạo thêm các đặc trưng:
        - `total_engagement_per_day`
        - `post_engagement_ratio`
        - `risk_score`
        """
    )

    display_dataframe(cleaned_df, rows_to_show)

    st.subheader("4. Thống kê mô tả")

    display_dataframe(cleaned_df.describe(), "Tất cả")

    st.subheader("5. Đánh giá số cụm bằng Silhouette Score")

    if cleaned_df.shape[0] >= 3:
        silhouette_df = calculate_silhouette_scores(cleaned_df, k_min=2, k_max=10)

        if silhouette_df.empty:
            st.warning("Dữ liệu quá ít để tính Silhouette Score.")
        else:
            display_dataframe(silhouette_df, "Tất cả")

            silhouette_fig = plot_silhouette_scores(silhouette_df)
            st.pyplot(silhouette_fig)

            best_row = silhouette_df.loc[silhouette_df["silhouette_score"].idxmax()]
            st.info(
                f"Silhouette Score cao nhất trong khoảng khảo sát là K = {int(best_row['k'])}, "
                f"score = {best_row['silhouette_score']}."
            )
    else:
        st.warning("Dữ liệu quá ít để tính Silhouette Score từ K = 2 đến 10.")

    st.subheader("6. Chạy mô hình gom nhóm K-Means")

    if run_model_button:
        if cleaned_df.shape[0] < n_clusters:
            st.error(
                f"Số dòng dữ liệu sau xử lý là {cleaned_df.shape[0]}, "
                f"không đủ để chạy K-Means với K = {n_clusters}."
            )
            st.stop()

        result_df, X_scaled, kmeans = run_kmeans(cleaned_df, n_clusters)

        cluster_summary = create_cluster_summary(result_df)
        result_df = add_cluster_labels(result_df, cluster_summary)

        st.success(f"Đã chạy K-Means thành công với K = {n_clusters}.")

        st.subheader("7. Kết quả gom nhóm người dùng")

        display_dataframe(result_df, rows_to_show)

        st.subheader("8. Bảng thống kê và phân tích từng cụm")

        display_dataframe(cluster_summary, "Tất cả")

        st.write("Diễn giải nhanh:")

        for cluster_id, row in cluster_summary.iterrows():
            st.markdown(
                f"""
                **Cụm {cluster_id}: {row['cluster_label']}**

                - Số bài đăng trung bình/ngày: `{row['posts_per_day']}`
                - Số giờ hoạt động/ngày: `{row['active_hours_per_day']}`
                - Tỷ lệ hoạt động ban đêm: `{row['night_activity_rate']}`
                - Tỷ lệ bị báo cáo: `{row['report_rate']}`
                - Tỷ lệ tương tác/bài: `{row['post_engagement_ratio']}`
                - Risk score: `{row['risk_score']}`
                """
            )

        st.subheader("9. Trực quan hóa kết quả gom nhóm")

        chart_col1, chart_col2 = st.columns(2)

        with chart_col1:
            st.pyplot(plot_cluster_count(result_df))

        with chart_col2:
            st.pyplot(plot_posts_vs_engagement(result_df))

        chart_col3, chart_col4 = st.columns(2)

        with chart_col3:
            st.pyplot(plot_active_vs_night(result_df))

        with chart_col4:
            st.pyplot(plot_pca_clusters(X_scaled, result_df))

        st.subheader("10. Phân tích nhóm hành vi bất thường")

        abnormal_labels = [
            "Nghi ngờ spam",
            "Nghi ngờ bot/tài khoản ảo",
            "Tài khoản bị report nhiều",
            "Nhóm có rủi ro cao"
        ]

        abnormal_df = result_df[result_df["cluster_label"].isin(abnormal_labels)]

        col7, col8 = st.columns(2)

        with col7:
            st.metric("Số người dùng bất thường", abnormal_df.shape[0])

        with col8:
            abnormal_rate = abnormal_df.shape[0] / result_df.shape[0] * 100
            st.metric("Tỷ lệ bất thường", f"{abnormal_rate:.2f}%")

        display_dataframe(abnormal_df, rows_to_show)

        st.subheader("11. Tải kết quả")

        csv_data = convert_df_to_csv(result_df)

        st.download_button(
            label="⬇️ Tải file kết quả clustered_users.csv",
            data=csv_data,
            file_name="clustered_users.csv",
            mime="text/csv"
        )

        abnormal_csv_data = convert_df_to_csv(abnormal_df)

        st.download_button(
            label="⬇️ Tải file người dùng bất thường abnormal_users.csv",
            data=abnormal_csv_data,
            file_name="abnormal_users.csv",
            mime="text/csv"
        )

    else:
        st.info("Hãy nhấn nút 'Chạy mô hình K-Means' ở thanh bên trái để xem kết quả phân cụm.")
