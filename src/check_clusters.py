import pandas as pd

CLUSTERED_USERS_PATH = "data/processed/clustered_users.csv"
CLUSTER_SUMMARY_PATH = "data/processed/cluster_summary.csv"
SILHOUETTE_SCORES_PATH = "data/processed/silhouette_scores.csv"

clustered_df = pd.read_csv(CLUSTERED_USERS_PATH)
summary_df = pd.read_csv(CLUSTER_SUMMARY_PATH)
silhouette_df = pd.read_csv(SILHOUETTE_SCORES_PATH)

print("Kích thước dữ liệu đã phân cụm:")
print(clustered_df.shape)

print("\nSố lượng người dùng từng cụm:")
print(clustered_df["cluster"].value_counts().sort_index())

print("\nSố lượng theo nhãn cụm:")
print(clustered_df["cluster_label"].value_counts())

print("\nBảng thống kê cụm:")
print(summary_df)

print("\nSilhouette Score:")
print(silhouette_df)