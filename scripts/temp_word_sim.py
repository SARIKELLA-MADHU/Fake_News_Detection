import numpy as np
import torch
from transformers import BertTokenizer, BertModel

tokenizer = BertTokenizer.from_pretrained('bert-base-uncased')
bert = BertModel.from_pretrained('bert-base-uncased')

def get_word_embed(word):
    inputs = tokenizer(word, return_tensors='pt')
    with torch.no_grad():
        out = bert(**inputs)
    return out.last_hidden_state[:, 0, :].numpy().flatten()
    
v1 = get_word_embed("protected")
v2 = get_word_embed("eliminated")
v3 = get_word_embed("saved")
v4 = get_word_embed("assures")
v5 = get_word_embed("warns")

def cos(a,b):
    return np.dot(a, b) / (np.linalg.norm(a)*np.linalg.norm(b))

print("protected vs eliminated:", cos(v1, v2))
print("protected vs saved:", cos(v1, v3))
print("assures vs warns:", cos(v4, v5))
