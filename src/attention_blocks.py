import tensorflow as tf
from tensorflow.keras import layers

def simple_channel_attention(x, reduction=8):
    ch = x.shape[-1]
    avg_pool = layers.GlobalAveragePooling2D()(x)
    dense1 = layers.Dense(ch // reduction, activation='relu')(avg_pool)
    dense2 = layers.Dense(ch, activation='sigmoid')(dense1)
    scale = layers.Reshape((1,1,ch))(dense2)
    return x * scale
