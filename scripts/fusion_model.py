import torch
import tensorflow as tf
import pandas as pd
import numpy as np

from transformers import BertTokenizer, BertModel
from tensorflow.keras.applications import EfficientNetB0
from tensorflow.keras.preprocessing import image
from tensorflow.keras.layers import Dense, Input, Concatenate
from tensorflow.keras.models import Model

from sklearn.model_selection import train_test_split

# ---------------- LOAD DATA ----------------
df = pd.read_csv("../data/final_dataset.csv").head(900)

# ---------------- TEXT FEATURES ----------------
tokenizer = BertTokenizer.from_pretrained('bert-base-uncased')
bert = BertModel.from_pretrained('bert-base-uncased')

texts = df['text'].fillna("").tolist()

inputs = tokenizer(texts, padding=True, truncation=True, return_tensors="pt")

with torch.no_grad():
    outputs = bert(**inputs)

text_features = outputs.last_hidden_state[:, 0, :].numpy()

# ---------------- IMAGE FEATURES ----------------
cnn = EfficientNetB0(weights='imagenet', include_top=False, pooling='avg')

image_features = []

for path in df['image_path']:
    try:
        img = image.load_img(path, target_size=(224, 224))
        img_array = image.img_to_array(img)
        img_array = np.expand_dims(img_array, axis=0)
        img_array = tf.keras.applications.efficientnet.preprocess_input(img_array)

        feat = cnn.predict(img_array, verbose=0)
        image_features.append(feat[0])

    except:
        # fallback if image fails
        image_features.append(np.zeros(1280))

image_features = np.array(image_features)

# ---------------- LABELS ----------------
labels = df['label'].values

# ---------------- TRAIN / TEST SPLIT ----------------
X_text_train, X_text_test, X_img_train, X_img_test, y_train, y_test = train_test_split(
    text_features,
    image_features,
    labels,
    test_size=0.2,
    random_state=42
)

# ---------------- MODEL ----------------
text_input = Input(shape=(768,))
image_input = Input(shape=(1280,))

combined = Concatenate()([text_input, image_input])

from tensorflow.keras.layers import Dropout

x = Dense(256, activation='relu')(combined)
x = Dropout(0.5)(x)

x = Dense(64, activation='relu')(x)
x = Dropout(0.3)(x)
output = Dense(1, activation='sigmoid')(x)

model = Model(inputs=[text_input, image_input], outputs=output)

model.compile(
    optimizer='adam',
    loss='binary_crossentropy',
    metrics=['accuracy']
)

# ---------------- TRAIN ----------------
model.fit(
    [X_text_train, X_img_train],
    y_train,
    epochs=5,          # slightly increased
    batch_size=8
)

# ---------------- EVALUATE ----------------
loss, accuracy = model.evaluate([X_text_test, X_img_test], y_test)

print("Test Accuracy:", accuracy)

# ---------------- SAVE ----------------
model.save("models/fake_news_model.h5")

print("Model trained and saved.")