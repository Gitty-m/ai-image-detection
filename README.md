# AI-Generated Image Detection

Can a model tell a real photograph from an AI-generated image using only what is in the picture, and does it still work on a generator it has never seen?

This project compares classic machine-learning and deep-learning models on 8,000 images, then stress-tests them. It was a two-person final project for the Data Science Workshop at the Open University of Israel (grade: 100).

**Python · PyTorch · scikit-learn · XGBoost · SHAP**

## Key findings

- **A fine-tuned MobileNetV3 performed best**, with a test ROC-AUC of 0.954.
- **Generalization is uneven.** When a generator was left out of training, XGBoost's ROC-AUC ranged from 0.841 (SDXL) down to 0.593 (Stable Diffusion 3), which is close to chance.
- **The dataset contains a shortcut.** Whether an image is exactly square predicts its label with a ROC-AUC of 0.986. The models never receive the original size, aspect ratio or file size.
- **Compression and blur had little effect** on XGBoost: 0.839 on clean images, 0.837 after JPEG compression and 0.820 after blur.

## Results

Test set: 1,200 images, not used for training or model selection.

| Model | Input | ROC-AUC | Accuracy |
|---|---|---|---|
| **MobileNetV3 (transfer learning)** | Image pixels | **0.954** | **0.873** |
| XGBoost | HOG + color + frequency | 0.839 | 0.758 |
| Random Forest | HOG + color + frequency | 0.795 | 0.727 |
| MLP | HOG + color + frequency | 0.732 | 0.667 |
| Logistic regression | HOG | 0.678 | 0.632 |
| Majority-class baseline | - | 0.500 | 0.500 |

The 95% confidence interval for XGBoost's ROC-AUC is 0.817-0.859, from a bootstrap over image pairs.

### Performance on an unseen generator

![XGBoost ROC-AUC on each generator left out of training](figures/held_out_generators.png)

### What XGBoost relies on

![Feature importance and SHAP results for XGBoost](figures/feature_importance.png)

## Method

1. **Data:** 4,000 pairs, each with a real photo and an AI image that share a caption. This limits how much a model can learn from the topic alone.
2. **Splits:** 5,600 training, 1,200 validation and 1,200 test images. A pair is never divided between splits.
3. **Features:** HOG for edges and texture, color histograms, and frequency-spectrum profiles.
4. **Exploration:** PCA, t-SNE and K-Means, none of which separated the two classes clearly.
5. **Models:** a baseline, four feature-based models, and a MobileNetV3 pretrained on ImageNet.
6. **Explainability:** SHAP, permutation importance and Grad-CAM.
7. **Stress tests:** JPEG compression, blur, alternative preprocessing, and leaving out one generator at a time.

## Run it

The full analysis is in [`ai_image_detection.ipynb`](ai_image_detection.ipynb), with its saved results. To run it yourself (the original run used Python 3.14):

```bash
pip install -r requirements.txt
jupyter lab ai_image_detection.ipynb
```

The first run downloads about 2.3 GB of data and trains every model, so it takes a while. A GPU is optional; the saved results were produced on a CPU.

## Data

The images come from the [Defactify Image Dataset](https://huggingface.co/datasets/Rajarshi-Roy-research/Defactify_Image_Dataset) and cover Stable Diffusion 2.1, SDXL, Stable Diffusion 3, DALL-E 3 and Midjourney 6. The notebook pins the exact dataset revision.

The dataset card did not state a reuse license at the time of the project, so this repository contains no dataset images, and the notebook's photo grids and interactive charts were removed. Running the notebook recreates them.

## Limitations

The results describe one controlled dataset with five generators. This is not a general-purpose AI-image detector, and its output should not be used as proof that an image is real or fake.

## Authors

Chavi Katzburg-Halberstam and Giti Mendelson
