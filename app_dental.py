import gradio as gr
import tensorflow as tf
import numpy as np
from src.gradcam_utils import make_gradcam_heatmap
from PIL import Image
MODEL_PATH = 'models/dental_effnet'

def load_model():
    return tf.keras.models.load_model(MODEL_PATH)

model = None
def predict_and_heatmap(img):
    global model
    if model is None:
        model = load_model()
    img = img.convert('RGB').resize((224,224))
    x = np.array(img)[None,...]
    x = tf.keras.applications.efficientnet.preprocess_input(x.astype('float32'))
    preds = model.predict(x)[0]
    label_idx = int(preds.argmax())
    heatmap = make_gradcam_heatmap(x, model, last_conv_layer_name='top_conv', pred_index=label_idx)
    # overlay
    import matplotlib.pyplot as plt
    plt.imshow(img); plt.imshow(heatmap, cmap='jet', alpha=0.4); plt.axis('off')
    plt.savefig('tmp_overlay.png', bbox_inches='tight', pad_inches=0)
    return { "label": str(label_idx), "heatmap": 'tmp_overlay.png' }

demo = gr.Interface(fn=predict_and_heatmap, inputs=gr.Image(type='pil'), outputs=[gr.Label(), gr.Image(type='filepath')], title='Dental X-ray Classifier + Grad-CAM')
if __name__=='__main__':
    demo.launch()
