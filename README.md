# Comparison of deep learning and human readers for ICDAS 0-6 classification of AI-generated tooth images: a proof-of-concept study

Code for the article (submitted to *Clinical Oral Investigations*). Data and model weights: Zenodo, https://doi.org/10.5281/zenodo.24646179

## Study in brief
162 ChatGPT-generated tooth images (ICDAS 0-6) were classified by a DenseNet121 classifier with channel attention and by 15 dental readers (5 specialists, 5 general dentists, 5 final-year students) on 127 evaluation images. The model was evaluated with stratified 5-fold cross-validation (out-of-fold predictions) and on a 50/15/35 hold-out split.

## Repository
| Path | Content |
|---|---|
| `model/01_cross_validation.ipynb` | Stratified 5-fold CV (seed 42), out-of-fold predictions |
| `model/02_holdout_split_gradcam.ipynb` | Hold-out split (50/15/35), Grad-CAM |
| `analysis/02_analysis.py` | Metrics, bootstrap CIs, McNemar/Holm, GEE, GLMM, Fleiss kappa, sensitivity analyses |
| `analysis/03_figures.py` | Figures 1-5 |
| `results/` | Tables and figures as reported in the article |

## Reproducing the statistics
```bash
pip install -r requirements.txt          # Python 3.10
# download the Zenodo dataset and extract into data/
bash run_all.sh
```
## Model training
The notebooks were run on Google Colab (NVIDIA L4 GPU) with Python 3.13, PyTorch 2.14.1, torchvision 0.29.1, OpenCV 4.14.0, NumPy 2.4.6, scikit-learn 1.6.1 and `grad-cam` (pytorch-grad-cam) 1.5.7. Set the variable `adres` to the folder containing `icdas0` ... `icdas6`.
Settings: 224x224 input, ImageNet normalization, offline augmentation of training images only (horizontal flip, 15 degree rotation, contrast/brightness, Gaussian blur), Adam (lr 1e-4, weight decay 1e-4), batch size 8, 20 epochs, selection by minimum validation loss, seed 42, deterministic cuDNN.

## License
Code: MIT. Data: CC BY 4.0 (Zenodo).
