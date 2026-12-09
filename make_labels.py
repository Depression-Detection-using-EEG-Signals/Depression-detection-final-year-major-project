import pandas as pd

df = pd.read_csv(r"D:\dataset\participants.tsv", sep="\t")
df = df.dropna(subset=["BDI"]).copy()
df["label"] = (df["BDI"] >= 14).astype(int)
df[["participant_id", "BDI", "label"]].to_csv("labels.csv", index=False)

print(df["label"].value_counts())
print("Saved labels.csv with", len(df), "subjects")