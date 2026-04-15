import difflib
from transformers import BertTokenizer, BertModel
import torch
import numpy as np

text1 = "Donald Trump assures Iran boats breaching U.S. blockade will be 'protected'"
text2 = "Israel-Iran war LIVE updates: Donald Trump warns Iran boats breaching U.S. blockade will be 'eliminated'"

sim1 = difflib.SequenceMatcher(None, text1.lower(), text2.lower()).ratio()
print("Difflib:", sim1)

tokenizer = BertTokenizer.from_pretrained('bert-base-uncased')
bert = BertModel.from_pretrained('bert-base-uncased')

def get_vec(t):
    inputs = tokenizer(t, return_tensors="pt")
    with torch.no_grad():
        out = bert(**inputs)
    return out.last_hidden_state[:, 0, :].numpy().flatten()

v1 = get_vec(text1)
v2 = get_vec(text2)

norm = np.linalg.norm(v1) * np.linalg.norm(v2)
print("BERT Cosine:", float(np.dot(v1, v2) / norm))
