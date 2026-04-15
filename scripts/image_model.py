import tensorflow as tf
import pandas as pd
import numpy as np
from tensorflow.keras.applications import EfficientNetB0
from tensorflow.keras.preprocessing import image

# load dataset
df = pd.read_csv("data/final_dataset.csv")

# load model
model = EfficientNetB0(weights='imagenet', include_top=False, pooling='avg')

# take 5 images (test)
paths = df['image_path'].tolist()[:5]

features = []

for path in paths:
    try:
        img = image.load_img(path, target_size=(224, 224))
        img_array = image.img_to_array(img)
        img_array = np.expand_dims(img_array, axis=0)
        img_array = tf.keras.applications.efficientnet.preprocess_input(img_array)

        feature = model.predict(img_array)
        features.append(feature[0])

    except:
        continue

features = np.array(features)

print("Image feature shape:", features.shape)