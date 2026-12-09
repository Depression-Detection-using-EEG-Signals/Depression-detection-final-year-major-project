import pandas as pd

df = pd.read_csv(r"D:\dataset\participants.tsv", sep="\t")

print("Subjects:", len(df))
print("\nBDI missing:", df["BDI"].isna().sum())
print("\nBDI summary:")
print(df["BDI"].describe())

print("\nSCID values:")
print(df["SCID"].value_counts(dropna=False))

print("\nBDI >= 14:", (df["BDI"] >= 14).sum())
print("BDI >= 20:", (df["BDI"] >= 20).sum())
print("BDI < 7 :", (df["BDI"] < 7).sum())