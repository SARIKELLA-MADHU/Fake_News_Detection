import pandas as pd

df = pd.read_csv("data/all_train.tsv", sep='\t')
df = df[['clean_title', '2_way_label', 'image_url']]
df.columns = ['text', 'label', 'image']

df = df.dropna().sample(1000)

# save cleaned dataset
df.to_csv("data/dataset.csv", index=False)

print("Dataset saved.")