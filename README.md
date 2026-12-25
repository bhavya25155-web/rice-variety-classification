# Rice Variety Classification

A machine learning and deep learning project for classifying five varieties of rice grains from images: Arborio, Basmati, Ipsala, Jasmine and Karacadag.

The project explores two approaches:
- **Constrained:** Classical machine learning with image segmentation, handcrafted features and ensemble models.
- **Unconstrained:** Fine-tuned convolutional neural networks combined with the constrained pipeline.

## Dataset

- 25,000 training images (5,000 per class).
- 15,000 test images.
- Image resolution: 250 × 250 RGB.

## 1. Constrained Approach

Classical ML pipeline using:
- Image segmentation and grain alignment.
- 479 handcrafted shape, colour and texture features.
- PCA-based image representations.
- SVM, MLP, LightGBM, Histogram Gradient Boosting, Random Forest and Extra Trees.
- Probability-based ensemble learning.

**Results:**
- Out-of-fold validation accuracy: 98.71%.
- Public leaderboard accuracy: 98.92%.
- Private test accuracy: 98.61%.

Notebooks:
- [Training and validation](Image_constrained/rice-pipeline-v4.ipynb)
- [Inference](Image_constrained/rice-final-predict.ipynb)

## 2. Unconstrained Approach

Deep learning pipeline using:
- Fine-tuned ResNet-50.
- Fine-tuned ConvNeXt-Tiny.
- Five-fold training.
- Image augmentation and test-time augmentation.
- Ensemble of classical ML and fine-tuned CNN predictions.

**Result:**
- Public leaderboard accuracy: 99.32%.

Notebooks:
- [Training](Image_unconstrained/rice-unc-train.ipynb)
- [Inference](Image_unconstrained/rice-unc-predict.ipynb)

## Repository Structure

```
rice-variety-classification/
├── Image_constrained/
│   ├── README.md
│   ├── rice-pipeline-v4.ipynb
│   └── rice-final-predict.ipynb
├── Image_unconstrained/
│   ├── README.md
│   ├── rice-unc-train.ipynb
│   └── rice-unc-predict.ipynb
└── README.md
```

## Validation and Reproducibility

- Stratified five-fold cross-validation.
- Fixed random seeds for reproducibility.
- Validation-based model selection.
- Test data was not used for training.

## Technologies

Python, NumPy, Pandas, Scikit-learn, LightGBM, PyTorch, ResNet-50 and ConvNeXt.

---

**Course:** Introduction to Machine Learning (IML)  
**Institution:** IIIT Delhi  
**Author:** Bhavya Jain
