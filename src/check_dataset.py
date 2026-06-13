import pandas as pd

DATA_PATH = "data/raw/social_user_behavior.csv"

df = pd.read_csv(DATA_PATH)

print("Kích thước dữ liệu:", df.shape)
print("\nDanh sách cột:")
print(df.columns.tolist())

print("\nSố lượng từng nhóm hành vi:")
print(df["behavior_type"].value_counts())

print("\nKiểm tra dữ liệu thiếu:")
print(df.isnull().sum())

print("\nThống kê mô tả:")
print(df.describe())