import pandas as pd

# Load the training dataset CSV file
df = pd.read_csv('test_features_enriched.csv')
df = pd.read_csv('train_features_enriched.csv')  # adjust if your file name is different

# 1️⃣ Show basic info about the dataset
print("Dataset Information:")
print(df.info())

# 2️⃣ Show statistical summary
print("\nStatistical Summary:")
print(df.describe())

# 3️⃣ Show count of missing values
print("\nMissing Values:")
print(df.isnull().sum())

# 4️⃣ Show distribution of target classes
print("\nTarget Class Distribution:")
print(df['face_shape'].value_counts())


print(df.head())
print(df.info())
print(df.describe())

