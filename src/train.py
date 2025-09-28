import os, tensorflow as tf
from src.model_builder import build_effnet
from src.data_utils import get_dataset

def train_demo(data_dir='data/dental_dataset/train', epochs=3):
    train_ds = get_dataset(data_dir)
    val_ds = None
    try:
        val_ds = get_dataset(data_dir.replace('train','val'))
    except Exception:
        val_ds = None
    n_classes = train_ds.element_spec[1].shape[-1]
    model = build_effnet(n_classes=n_classes)
    model.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])
    model.fit(train_ds, validation_data=val_ds, epochs=epochs)
    model.save('models/dental_effnet')
if __name__=='__main__':
    train_demo()
