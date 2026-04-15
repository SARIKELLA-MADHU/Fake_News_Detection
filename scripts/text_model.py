from transformers import BertTokenizer, BertModel
import torch
import pandas as pd

# load dataset
df = pd.read_csv("data/final_dataset.csv")

# load BERT
tokenizer = BertTokenizer.from_pretrained('bert-base-uncased')
model = BertModel.from_pretrained('bert-base-uncased')

# take 5 samples (test first)
texts = df['text'].tolist()[:5]

# tokenize
inputs = tokenizer(texts, padding=True, truncation=True, return_tensors="pt")

# get embeddings
with torch.no_grad():
    outputs = model(**inputs)

# CLS token (important)
text_features = outputs.last_hidden_state[:, 0, :]

print("Feature shape:", text_features.shape)