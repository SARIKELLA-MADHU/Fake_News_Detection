import pandas as pd
import requests
import os
from tqdm import tqdm

df = pd.read_csv("data/dataset.csv")

os.makedirs("data/images", exist_ok=True)

image_paths = []

for i, row in tqdm(df.iterrows(), total=len(df)):
    try:
        url = row['image']
        img_data = requests.get(url, timeout=5).content
        path = f"data/images/{i}.jpg"

        with open(path, 'wb') as f:
            f.write(img_data)

        image_paths.append(path)

    except:
        image_paths.append(None)

df['image_path'] = image_paths

# remove failed downloads
df = df.dropna()

df.to_csv("data/final_dataset.csv", index=False)

print("Images downloaded:", len(df))