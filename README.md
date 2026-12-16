# PlantVillage - Plant Disease Classification

CECS 456 Machine Learning Project

**Team Members:** Zyanya Gomez Garcia and Citlaly Manjarrez

## Project Overview

This project uses Convolutional Neural Networks (CNNs) to classify
tomato leaf images into five categories:

- Bacterial Spot
- Early Blight
- Healthy
- Late Blight
- Leaf Mold

We developed and trained two different CNN architectures using
the PlantVillage dataset and compared their classification results.

## Dataset

Dataset: [PlantVillage on Kaggle](https://www.kaggle.com/datasets/abdallahalidev/plantvillage-dataset)

We selected 7,579 tomato leaf images and removed 14 exact duplicates,
leaving 7,565 images.

The dataset was divided into:

| Split | Images |
|---|---:|
| Training | 5,296 |
| Validation | 1,133 |
| Testing | 1,136 |

Both models use the same dataset splits stored in the `splits/` folder.

## Models

### Zyanya's CNN

- Three convolutional blocks with 32, 64, and 128 filters
- Batch normalization and max pooling
- Global average pooling and dropout
- Adam optimizer with learning rate 0.0003
- 111,301 total parameters

Three training experiments were conducted to compare learning rates
and class weights. Experiment 3 was selected as the final model.

### Citlaly's CNN

- Two convolutional blocks with 32 and 64 filters
- Batch normalization and max pooling
- Global average pooling and dropout
- Adam optimizer with learning rate 0.001
- 24,261 total parameters

Citlaly compared two CNN architectures and selected Model 2
for the final comparison.

## Running the Project

The project was developed using Python, TensorFlow/Keras,
and Google Colab.

### 1. Open the notebooks

Open either notebook in Google Colab:

- `Zyanya_CNN.ipynb`
- `Citlaly_CNN.ipynb`

### 2. Set up the runtime

In Google Colab, select:

`Runtime > Change runtime type > T4 GPU`

A GPU is recommended for training.

### 3. Install dependencies

The notebooks use the following Python libraries:

- TensorFlow
- NumPy
- Pandas
- Matplotlib
- Scikit-learn
- KaggleHub
- Pillow
- ImageHash

Install any missing dependencies in Colab:

```python
!pip install tensorflow numpy pandas matplotlib scikit-learn kagglehub pillow ImageHash
```

### 4. Download the dataset

The notebooks use KaggleHub to download PlantVillage.

```python
import kagglehub

dataset_path = kagglehub.dataset_download(
    "abdallahalidev/plantvillage-dataset"
)
```

Run the notebook's data preparation cells to locate the selected
tomato images and create the training, validation, and test datasets.

### 5. Train the models

Run the cells in each notebook in order.

The notebooks contain the CNN architectures, training settings,
and evaluation code.

Training uses early stopping to select the best model weights.

### 6. Evaluate the models

Run the evaluation cells after training.

The notebooks calculate test accuracy and macro-F1 and generate
confusion matrices.

Saved model checkpoints are stored in the `models/` folder,
and evaluation metrics are stored in `results/`.

## Final Results

| Metric | Zyanya's CNN | Citlaly's CNN |
|---|---:|---:|
| Test accuracy | 91.11% | 63.29% |
| Test macro-F1 | 0.8995 | 0.6420 |
| Parameters | 111,301 | 24,261 |

Both models were evaluated using the same held-out test set
containing 1,136 images.

## Individual Contributions

**Zyanya Gomez Garcia:** Dataset exploration, duplicate detection,
perceptual hashing, dataset splitting, CNN development,
training experiments, and final evaluation.

**Citlaly Manjarrez:** CNN architecture development, model training,
evaluation, and comparison of two architectures.

## References

PlantVillage Dataset:
https://www.kaggle.com/datasets/abdallahalidev/plantvillage-dataset

TensorFlow:
https://www.tensorflow.org/

Scikit-learn:
https://scikit-learn.org/
