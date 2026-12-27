# Estimating lettuce biomass from images

I designed a neural network to estimate lettuce shoot dry weight without harvesting the plant. Predictions were off by 0.55 grams on average.

I combined colour photos with depth images to capture both leaf area and plant height. I measured the average absolute error across five validation folds.

[Part one](part1.py) separates the plant from the background. [Part two](part2.py) combines measurements from the segmented plant with features that LettuceNet learns from the whole plant and close-up crops.

## Project objective

Plant biomass is a three-dimensional biological property, but an RGB image alone only captures surface appearance. This project combines several complementary signals:

- RGB appearance, color, and texture;
- depth information describing plant structure;
- segmentation masks isolating the lettuce from the background;
- geometric and morphological measurements;
- vegetation and chlorophyll proxy indices;
- a depth-derived volume proxy.

The prediction target is the plant's shoot dry weight.

## Solution overview

The pipeline has three main phases:

```text
Manual COCO annotations
        |
        v
U-Net++ plant segmentation
        |
        v
Train/Test/Final binary masks
        |
        +-----------------------------+
        |                             |
        v                             v
Handcrafted RGB/depth features   Global and local RGB-D views
        |                             |
        +--------------+--------------+
                       v
              LettuceNet late fusion
                       |
                       v
             DryWeightShoot prediction
```

## Phase 1: plant segmentation

Background pixels do not describe plant biomass and can introduce noise during regression training. The first stage therefore creates a binary plant mask for every image.

### Manual annotations

`Coco.zip` contains a Roboflow COCO-format segmentation dataset with:

- 230 annotated images;
- 230 lettuce polygon annotations;
- 1920 × 1080 image dimensions;
- one foreground class: `lettuce`.

`part1.py` converts the COCO polygons into binary PNG masks named `mask_<image_id>.png`.

### Segmentation model

The automated mask generator uses:

- U-Net++;
- an ImageNet-pretrained EfficientNet-B5 encoder;
- 768 × 768 training inputs;
- Binary Cross-Entropy and Dice loss with equal weighting;
- AdamW and cosine-annealing learning-rate scheduling;
- mixed-precision training;
- geometric and color augmentation;
- validation IoU for checkpoint selection;
- early stopping after 12 non-improving epochs.

The best model is saved as:

```text
seg_ckpt/best_unetpp.pth
```

After training, masks are generated for both unseen splits:

```text
Coco/test_pred_masks/
Coco/final_pred_masks/
```

Morphological opening and closing clean small artifacts from the predicted masks.

## Phase 2: deterministic feature engineering

The generated masks are used to calculate domain-informed features before neural-network training.

### Geometry and morphology

The feature extractor measures:

- foreground mask area;
- bounding-box width and height;
- bounding-box aspect ratio;
- fill ratio;
- contour perimeter;
- circularity;
- solidity;
- edge density.

These features represent plant size, spread, compactness, and structural complexity.

### Color and vegetation indices

Statistics are calculated from RGB and HSV pixels inside the plant mask. The pipeline also derives:

- red-to-green and green-to-blue ratios;
- Excess Green: `ExG = 2G - R - B`;
- Excess Red;
- Normalized Difference Index;
- channel means, standard deviations, medians, percentiles, minima, and maxima.

These measurements act as explicit proxies for plant color, health, and chlorophyll content.

### Depth and volume

Valid depth pixels inside the plant mask are summarized with descriptive statistics. A volume proxy is estimated by comparing each foreground depth value with a background-reference depth:

```text
volume proxy = sum(max(background reference - plant depth, 0))
```

This adds an approximate three-dimensional measure to the two-dimensional plant area.

The generated feature tables are:

```text
train_mask_image_features.csv
test_mask_image_features.csv
final_mask_image_features.csv
```

`part1.py` also includes a conventional baseline that blends a HistGradientBoosting regressor and Random Forest in a 60/40 ratio.

## Phase 3: LettuceNet

`part2.py` implements the final custom PyTorch regression architecture. It uses late fusion so each input modality can be processed with a suitable backbone and spatial resolution.

### Global context pathways

Two pretrained `convnext_small` encoders process:

- the full RGB image;
- the full normalized depth image.

The global inputs are resized to 384 × 384 while preserving aspect ratio through padding. These branches learn the overall plant architecture and broad imaging conditions.

### Local detail pathways

Two pretrained ResNet-18 encoders process masked local views:

- plant-only RGB;
- plant-only depth.

The local views use 512 × 512 inputs and focus on leaf texture, venation, dense plant regions, and other fine details without spending capacity on the background.

### Tabular pathway

A multi-layer perceptron processes the standardized handcrafted features from Phase 2.

### Learned gating and fusion

Each of the five feature streams passes through a learned channel-wise sigmoid gate. The gates allow the network to increase or reduce the contribution of a modality for each sample—for example, reducing the weight of a noisy depth representation.

The gated embeddings are concatenated and passed to:

- a regression head that predicts `DryWeightShoot`;
- an auxiliary classification head that predicts a quantile-based weight bin.

The auxiliary task regularizes the model and discourages regression predictions from collapsing toward the overall target mean.

## Training strategy

The final configuration uses:

- 5-fold stratified cross-validation;
- target quantile bins to preserve the dry-weight distribution across folds;
- seed 52;
- batch size 4;
- up to 100 epochs;
- AdamW with separate learning rates for pretrained backbones and newly added layers;
- cosine-annealing scheduling;
- mixed precision;
- gradient clipping;
- early stopping with patience 20;
- Mixup on images, depth, tabular features, and targets;
- horizontal and vertical flips, rotations, and brightness/contrast augmentation;
- horizontal-flip test-time augmentation.

The main regression objective is:

```text
0.8 × Smooth L1 + 0.2 × MAPE
```

An auxiliary cross-entropy loss is added during most of training. During the final eight epochs, Mixup and the auxiliary loss are disabled, and the regression objective switches to pure L1 loss to align optimization more closely with MAE.

## Validation result

The technical report gives the final result as:

| Metric | Result |
| --- | ---: |
| Validation strategy | 5-fold stratified cross-validation |
| Primary metric | Mean Absolute Error |
| Mean out-of-fold MAE | **0.5467** |
| Inference ensemble | Fold averaging and horizontal-flip TTA |

The result measures out-of-fold performance on the available training distribution. Predictions from the five fold models are averaged for the test and final datasets.

## Repository contents

| File | Purpose |
| --- | --- |
| `technical-report.pdf` | Final description of the segmentation, feature-engineering, fusion, and validation approach |
| `part1.py` | COCO conversion, mask visualization, U-Net++ training, mask inference, feature extraction, and tree-model baseline |
| `part2.py` | Final LettuceNet model, cross-validation, training, TTA, and CSV submission generation |
| `Coco.zip` | COCO-format manually annotated lettuce segmentation dataset |
| `submission.xlsx` | Submitted predictions containing 81 image IDs and dry-weight estimates |

The Python files were exported from an interactive, cell-based workflow and retain `# %%` cell markers. They can be run in an editor that supports Python cells or executed section by section.

## Expected data layout

The complete image dataset is not committed to this repository. The scripts expect:

```text
Biomass_prediction/
├── Training/
│   ├── Train.csv
│   ├── RGBImages/
│   │   └── RGB_<image_id>.png
│   └── DepthImages/
│       └── Depth_<image_id>.png
├── Test/
│   ├── Test.csv
│   ├── RGBImages/
│   └── DepthImages/
├── Final/
│   ├── final.csv
│   ├── RGBImages/
│   └── DepthImages/
└── Coco/
    └── train/
        └── _annotations.coco.json
```

The CSV files must contain `image_id`; `Training/Train.csv` must also contain `DryWeightShoot`.

Image ID 332 is explicitly excluded by both training scripts. The repository does not document the underlying reason, so this exclusion should be verified against the source dataset before changing it.

## Running the project

### Requirements

Use Python 3 with a CUDA-capable GPU and:

```text
numpy
pandas
opencv-python
matplotlib
tqdm
scikit-learn
joblib
torch
torchvision
albumentations
segmentation-models-pytorch
timm
```

The segmentation and regression models use pretrained weights, which must be downloaded or available in the local model cache.

### Recommended order

1. Extract `Coco.zip` into the repository root.
2. Add the Training, Test, and Final RGB/depth datasets in the expected structure.
3. Run the COCO mapping and polygon-to-mask sections of `part1.py`.
4. Train U-Net++ or provide `seg_ckpt/best_unetpp.pth`.
5. Generate Test and Final segmentation masks.
6. Run the final feature-extraction section of `part1.py`.
7. Confirm the three feature CSV files were created.
8. Run `part2.py` to train the five folds and generate final predictions.

`part2.py` writes:

```text
submission_test_full_v3.csv
submission_final_full_v3.csv
checkpoints_full_v3/seed_<seed>/fold_<fold>_best.pth
checkpoints_full_v3/seed_<seed>/fold_<fold>_scaler.pkl
```

## Design rationale

The project deliberately avoids asking one network to discover every useful relationship from a small image dataset:

- segmentation removes irrelevant visual noise;
- handcrafted features encode known relationships between plant size, color, depth, and biomass;
- global encoders capture overall plant structure;
- local encoders focus on plant detail;
- learned gates manage variable modality quality;
- cross-validation and TTA reduce prediction variance.

This combination of explicit domain knowledge and learned representations is the project's main contribution.

## Limitations

- The report provides the final MAE but does not include per-fold scores, uncertainty intervals, or comparison tables against simpler baselines.
- Validation uses the same overall acquisition setting as training; performance under different cameras, lighting, cultivars, or growth environments is unknown.
- Predicted biomass depends on segmentation quality, so mask errors propagate into both handcrafted features and local image branches.
- The volume measurement is a proxy derived from relative depth, not a calibrated physical volume.
- The project excludes image ID 332 without documenting why.
- The full Training, Test, and Final datasets and trained checkpoints are not included.
- Pretrained model downloads and five-fold multi-backbone training make reproduction computationally expensive.

## Potential future work

- compare against RGB-only, depth-only, tabular-only, and no-segmentation ablations;
- report fold-level MAE and error by biomass range;
- calibrate depth into physical volume units;
- test lighter backbones for faster deployment;
- use segmentation confidence as an additional feature;
- validate across new imaging systems, environments, and lettuce varieties.
