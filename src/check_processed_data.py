import pandas as pd

CLEANED_DATA_PATH = "data/processed/social_user_behavior_cleaned.csv"
SCALED_DATA_PATH = "data/processed/social_user_behavior_scaled.csv"

cleaned_df = pd.read_csv(CLEANED_DATA_PATH)
scaled_df = pd.read_csv(SCALED_DATA_PATH)

print("Kích thước dữ liệu sạch:")
print(cleaned_df.shape)

print("\nDanh sách cột dữ liệu sạch:")
print(cleaned_df.columns.tolist())

print("\nKiểm tra missing value dữ liệu sạch:")
print(cleaned_df.isnull().sum())

print("\nSố lượng từng nhóm behavior_type:")
print(cleaned_df["behavior_type"].value_counts())

print("\n5 dòng đầu dữ liệu sạch:")
print(cleaned_df.head())

print("\nKích thước dữ liệu chuẩn hóa:")
print(scaled_df.shape)

print("\nDanh sách cột dữ liệu chuẩn hóa:")
print(scaled_df.columns.tolist())

print("\n5 dòng đầu dữ liệu chuẩn hóa:")
print(scaled_df.head())