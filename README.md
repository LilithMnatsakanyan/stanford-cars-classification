# Stanford Cars classification with transfer learning

Course project for the Convolutional Neural Networks course at the National Polytechnic University of Armenia (2025): fine-grained classification of 196 car models (make, model and year) on the Stanford Cars dataset. It compares two ImageNet-pretrained networks, EfficientNet-B3 and ResNet-50, fine-tuned the same way.

Supervised by Tigran Khachatryan.

## Data

Stanford Cars, 196 classes:

| Split | Images |
|---|---|
| Train | 6,515 |
| Validation | 1,629 |
| Test | 8,041 |

Train and validation are a random 80/20 split of the 8,144 labelled training images. The class balance is mild (max/min ratio 2.62), and the loss uses class weights to account for it.

Augmentation is kept light for transfer learning: resize to 256, random crop to 224, horizontal flip and a gentle colour jitter.

## Approach

Both models are trained in two phases, with early stopping (patience 7) and mixed precision:

1. **Frozen backbone:** only the new classification head is trained, 15 epochs at learning rate 1e-3.
2. **Fine-tuning:** the whole network is trained, 20 epochs at learning rate 1e-5.

Evaluation on the test set covers top-1 and top-5 accuracy, weighted F1, confusion matrices, and calibration (expected calibration error and reliability diagrams). A final section fits temperature scaling to each model.

## Results

On the 8,041 test images:

| Model | Top-1 accuracy | Top-5 accuracy | Weighted F1 | ECE |
|---|---|---|---|---|
| EfficientNet-B3 | 45.85% | 77.12% | 0.4365 | 0.2987 |
| ResNet-50 | **79.09%** | **95.63%** | **0.7888** | **0.2386** |

ResNet-50 is clearly better here on every metric. The learned temperatures were 0.919 for EfficientNet-B3 and 0.670 for ResNet-50.

### Training curves

The jump after epoch 15 is the start of phase 2, when the backbone is unfrozen.

![ResNet-50 loss and accuracy over both phases](assets/resnet50_training_curves.png)

![EfficientNet-B3 loss and accuracy over both phases](assets/efficientnet_b3_training_curves.png)

### Calibration

In the reliability diagram ResNet-50's accuracy sits above its confidence in every bin: the model is underconfident. That matches the learned temperature below 1, which sharpens its probabilities.

![ResNet-50 reliability diagram, ECE 0.2386](assets/resnet50_reliability_diagram.png)

## Run it

```bash
pip install torch torchvision scipy scikit-learn matplotlib seaborn tqdm pillow
```

Download Stanford Cars yourself and arrange it like this before running the notebook:

```
data/stanford_cars/
├── cars_train/
├── cars_test/
└── devkit/
    ├── cars_meta.mat
    ├── cars_train_annos.mat
    └── cars_test_annos_withlabels.mat
```

The notebook saves the best checkpoints to `saved_models/` (not included).

## Files

| Path | What it is |
|---|---|
| `stanford_cars_transfer_learning.ipynb` | Data loading, training both models, evaluation and calibration, with outputs |
| `assets/` | Figures exported from the notebook's saved outputs |
