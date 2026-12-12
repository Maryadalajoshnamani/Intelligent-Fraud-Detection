
import pandas as pd
import numpy as np

# Step 1: Load the dataset
data = pd.read_csv("data/creditcard.csv")

# Step 2: Display the first five records
print("\nFIRST FIVE TRANSACTIONS")
print(data.head())

# Step 3: Display dataset dimensions
print("\nDATASET SHAPE")
print(data.shape)

# Step 4: Display column names
print("\nCOLUMN NAMES")
print(data.columns.tolist())

# Step 5: Check missing values
print("\nMISSING VALUES")
print(data.isnull().sum())

# Step 6: Check data types
print("\nDATA TYPES")
print(data.dtypes)

# Step 7: Check fraud and legitimate transactions
print("\nTRANSACTION DISTRIBUTION")
print(data["Class"].value_counts())

# Step 8: Calculate percentages
print("\nTRANSACTION PERCENTAGES")
print(data["Class"].value_counts(normalize=True) * 100)

# Step 9: Statistical summary
print("\nSTATISTICAL SUMMARY")
print(data.describe())

# Step 10: Check duplicate records
print("\nDUPLICATE RECORDS")
print(data.duplicated().sum())
