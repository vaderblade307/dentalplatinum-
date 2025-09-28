# Project 4 — Dental Radiography AI (Platinum)

**Overview**
This is a production-ready, advanced project for dental radiography analysis using modern CNN architectures, attention modules, GAN-based augmentation, interpretability (Grad-CAM), and deployment via Gradio / Hugging Face Spaces. The repo is designed to be GitHub & Kaggle friendly.

**Contents**
- `notebooks/` — 5 guided Jupyter notebooks: exploration, baseline transfer learning, attention hybrid, GAN augmentation, interpretability.
- `src/` — modular Python code (data loaders, model builders, attention blocks, GAN trainer, Grad-CAM utilities, training helpers).
- `app_dental.py` — Gradio app for prediction + Grad-CAM overlay.
- `requirements.txt`, `environment.yml` — environment setup.
- `Gemfile` — for GitHub Pages (Jekyll) if you want a docs site.
- `.github/workflows/ci.yml` — basic CI to run smoke tests.
- `data/sample/` — small placeholder X-ray to run quick demos locally.

**Usage (local)**
1. Unzip and enter folder:
   ```bash
   unzip project-4-dental-platinum-full.zip
   cd project-4-dental-platinum-full
   ```
2. Create venv and install:
   ```bash
   python -m venv venv
   source venv/bin/activate   # mac/linux
   pip install -r requirements.txt
   ```
3. Place your dataset at `data/dental_dataset/` with `train/`, `val/`, `test/` subfolders.
4. Open the notebooks: `jupyter notebook notebooks/01_explore_data.ipynb`
5. Train models via notebooks or `python src/train.py`

**Notes**
- The repo intentionally does not include the full dataset to keep it lightweight.
- Notebooks include detailed markdown guiding experiments and extensions (transfer learning, attention, GAN).
