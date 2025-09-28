import os, tensorflow as tf
from tensorflow.keras.preprocessing import image_dataset_from_directory

def get_dataset(path, img_size=(224,224), batch_size=16):
    if os.path.exists(path):
        return tf.keras.utils.image_dataset_from_directory(path, labels='inferred', label_mode='categorical', image_size=img_size, batch_size=batch_size)
    else:
        raise FileNotFoundError(f"Dataset path not found: {path}")
