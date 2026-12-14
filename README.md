# CAI3103 — Comparative Study: End-to-End Deep Learning vs. DL-Based Feature Learning (Medical Imaging)

A complete, modular, GPU-accelerated PyTorch + scikit-learn implementation comparing **Approach-1 (Frozen Pre-Trained CNN Feature Extractor + Traditional ML Classifiers)** against **Approach-2 (End-to-End Deep Learning Fine-Tuning)** across two clinical medical imaging benchmarks, fulfilling all base requirements and both bonus requirements (+2 Marks) for **CAI3103: Deep Learning** (College of Computing and Information Technology, Smart Village Campus).

---

## Repository Structure

```text
.
├── main.py                     # CLI entry point (--dataset, --model, --epochs, --batch-size)
├── requirements.txt            # Python package dependencies
├── .gitignore                  # Excludes raw datasets, caches, and checkpoints
├── README.md                   # Complete documentation, metadata, results, and report insights
├── src/
│   ├── __init__.py
│   ├── utils.py                # CUDA device checks, seeding, backbone builders, OOM batch fallback
│   ├── data_loader.py          # KaggleHub loader/local fallback, RGB/224x224, medical-safe aug, splits
│   ├── feature_extractor.py    # Approach-1: GAP feature extraction + Linear SVM & Logistic Regression
│   ├── end_to_end.py           # Approach-2: End-to-End CNN + Dropout + Dense, class weights, callbacks
│   └── evaluate.py             # Metrics (CSV/JSON), 300 DPI confusion matrices, learning curves & charts
└── results/                    # Generated metadata, metrics tables, and 300 DPI report/poster figures
```

---

## Quickstart & CLI Usage

### 1. Install Dependencies
```bash
pip install -r requirements.txt
```
> **Note:** On NVIDIA Blackwell / RTX 50-series GPUs (`sm_120`), install a CUDA 13.0+ build of PyTorch (`pytorch` + `torchvision` with `cu130`).

### 2. Run the Full Experimental Suite (Base + Bonus CNN + Bonus Dataset)
```bash
python main.py --dataset all --model all --epochs 15 --batch-size 32
```

### 3. Run Individual Experiments
```bash
# Base Run only: ResNet50 on Chest X-Ray
python main.py --dataset chest_xray --model resnet50 --epochs 15 --batch-size 32

# Bonus CNN Run only: DenseNet121 on Chest X-Ray
python main.py --dataset chest_xray --model densenet121 --epochs 15 --batch-size 32

# Bonus Dataset Run only: ResNet50 on Brain MRI
python main.py --dataset brain_mri --model resnet50 --epochs 15 --batch-size 32
```

---

## Requirement 1: Datasets, Preprocessing, Augmentation & Splitting

### Dataset Metadata & Technical Specifications

| Attribute | Primary Dataset (Base) | Bonus Dataset (+1 Mark) |
| :--- | :--- | :--- |
| **Dataset Name** | Chest X-Ray Images (Pneumonia) | Brain MRI Images (Tumor Detection) |
| **Source** | Kaggle (`paultimothymooney/chest-xray-pneumonia`) / Mendeley Data (Kermany et al.) | Kaggle (`masoudnickparvar/brain-tumor-mri-dataset`) |
| **Problem Domain** | Medical Diagnosis | Medical Imaging |
| **Total Samples ($N$)** | **5,856** | **7,200** |
| **Number of Classes** | **2** (`NORMAL`: 1,583; `PNEUMONIA`: 4,273) | **4** (`Glioma`: 1,800; `Meningioma`: 1,800; `No Tumor`: 1,800; `Pituitary`: 1,800) |
| **Raw Image Resolution** | Variable: $W \in [400, 2566]$ (median 1301), $H \in [138, 2601]$ (median 894) | Variable: $W \in [150, 1338]$ (median 512), $H \in [168, 1304]$ (median 512) |
| **Raw Color Modes** | Predominantly Grayscale `L` (~94.3% sampled) + `RGB` (~5.7%) | Mixed `RGB` (~59.5% sampled) + Grayscale `L` (~40.5%) |
| **Target Input Shape** | **224 × 224 × 3 (RGB)** | **224 × 224 × 3 (RGB)** |
| **Pixel Normalization** | ImageNet Mean `(0.485, 0.456, 0.406)`, Std `(0.229, 0.224, 0.225)` | ImageNet Mean `(0.485, 0.456, 0.406)`, Std `(0.229, 0.224, 0.225)` |

### Stratified Train / Validation / Test Splits

Both datasets preserve the official held-out **Test** set completely untouched to prevent any data leakage. Because the Chest X-Ray dataset's original `val/` directory contains only 16 images (insufficient for reliable `EarlyStopping` and `ReduceLROnPlateau`), `train/` and `val/` were pooled and partitioned via **stratified 80/20 sampling** into Train and Validation sets (the same 80/20 stratified split was applied to Brain MRI's `Training/` folder).

| Dataset | Split | Class Breakdown | Split Total |
| :--- | :--- | :--- | ---: |
| **Chest X-Ray** | **Train** | `NORMAL`: 1,079 · `PNEUMONIA`: 3,106 | **4,185** |
| **Chest X-Ray** | **Validation** | `NORMAL`: 270 · `PNEUMONIA`: 777 | **1,047** |
| **Chest X-Ray** | **Test (Official)** | `NORMAL`: 234 · `PNEUMONIA`: 390 | **624** |
| **Brain MRI** | **Train** | `Glioma`: 1,120 · `Meningioma`: 1,120 · `No Tumor`: 1,120 · `Pituitary`: 1,120 | **4,480** |
| **Brain MRI** | **Validation** | `Glioma`: 280 · `Meningioma`: 280 · `No Tumor`: 280 · `Pituitary`: 280 | **1,120** |
| **Brain MRI** | **Test (Official)** | `Glioma`: 400 · `Meningioma`: 400 · `No Tumor`: 400 · `Pituitary`: 400 | **1,600** |

![Dataset Split Distributions](results/dataset_split.png)

### Medical-Safe Data Augmentation (Training Set Only)

- **Applied Transformations:**
  1. **Random Rotation ($\pm 12^\circ$):** Simulates minor patient tilt or radiographic/MRI gantry alignment differences during clinical acquisition.
  2. **Random Horizontal Flip ($p = 0.5$):** Models left-right anatomical symmetry across coronal/axial brain MRIs and bilateral thoracic lung fields while preserving pathology semantics.
  3. **Random Scale / Zoom ($\pm 10\%$):** Accounts for varying field-of-view distances and patient chest/cranial sizes.
  4. **Random Width & Height Shift ($\pm 8\%$):** Improves robustness to off-center organ framing.
- **Avoided Transformations (Clinical Justification):** Vertical flipping, $90^\circ/180^\circ$ rotations, and heavy perspective/shear warps are strictly excluded because inverting superior-inferior anatomical orientation (e.g., placing lung apices below the diaphragm or inverting brain lobes) produces clinically invalid scans that distort diagnostic spatial priors.

![Medical-Safe Augmentation Samples](results/augmentation_samples.png)

---

## Requirement 2: DL Model Selection & Hyperparameters

### Technical Justification & Literature References

1. **Primary Backbone — ResNet50 (He et al., 2016):**
   ResNet50 introduces 50 layers organized into bottleneck residual blocks with identity shortcut (skip) connections ($\mathbf{y} = \mathcal{F}(\mathbf{x}) + \mathbf{x}$). Residual learning resolves vanishing gradients and degradation in deep networks, enabling transfer of rich hierarchical filters (2,048-D Global Average Pooled embeddings) to medical X-ray and MRI diagnosis.
   *Reference:* He, K., Zhang, X., Ren, S., & Sun, J. (2016). *Deep Residual Learning for Image Recognition*. Proceedings of the IEEE Conference on Computer Vision and Pattern Recognition (CVPR), pp. 770–778.
2. **Bonus Backbone (+1 Mark) — DenseNet121 (Huang et al., 2017):**
   DenseNet121 connects every layer to all subsequent layers inside dense blocks via feature-map concatenation. This encourages multi-scale feature reuse, strengthens gradient propagation, and achieves high parameter efficiency (~8M parameters, 1,024-D GAP embedding)—making it the canonical medical imaging backbone popularized by **CheXNet** (Rajpurkar et al., 2017) for pneumonia detection on chest radiographs.
   *References:* Huang, G., Liu, Z., Van Der Maaten, L., & Weinberger, K. Q. (2017). *Densely Connected Convolutional Networks*. CVPR, pp. 4700–4708; Rajpurkar, P., et al. (2017). *CheXNet: Radiologist-Level Pneumonia Detection on Chest X-Rays with Deep Learning*. arXiv:1711.05225.

### Hyperparameters Summary

| Component | Parameter | Value / Configuration |
| :--- | :--- | :--- |
| **Shared Input** | Resolution & Channels | `224 × 224 × 3` (RGB, ImageNet mean/std normalized) |
| **Shared Backbone** | Pre-trained Weights | `ImageNet-1K` (`ResNet50_Weights.IMAGENET1K_V2`, `DenseNet121_Weights.IMAGENET1K_V1`) |
| **Approach-1 (Feature Ext.)** | Backbone State | Frozen (`requires_grad=False`, `eval()`), Global Average Pooling (`2048-D` / `1024-D`) |
| **Approach-1 (SVM)** | Classifier & Kernel | `StandardScaler` + `SVC(kernel='linear', class_weight='balanced', random_state=42)` |
| **Approach-1 (LR)** | Classifier | `StandardScaler` + `LogisticRegression(class_weight='balanced', max_iter=2000, random_state=42)` |
| **Approach-2 (End-to-End)** | Classification Head | `GlobalAveragePooling2D → Dropout(0.3) → Linear(feat_dim, num_classes)` |
| **Approach-2 (End-to-End)** | Optimizer & LR | `Adam(lr=1e-4, weight_decay=1e-4)` (all layers fine-tuned) |
| **Approach-2 (End-to-End)** | Loss Function | `CrossEntropyLoss` with inverse-frequency balanced `class_weight` |
| **Approach-2 (End-to-End)** | Batch Size & Epochs | `batch_size=32`, max `epochs=15`, AMP mixed precision on CUDA (`float32` validation) |
| **Approach-2 (End-to-End)** | Callbacks | `ReduceLROnPlateau(factor=0.5, patience=2, min_lr=1e-7)` + `EarlyStopping(patience=5, restore_best_weights=True)` |

---

## Requirements 3 & 4: Experimental Results & Comparative Analysis

All experiments were executed on an **NVIDIA GeForce RTX 5080 Laptop GPU** (CUDA 13.0, PyTorch 2.11.0).

### Complete Performance & Timing Summary (Base + Bonus Runs)

| Experiment Suite | Dataset | Backbone | Approach | Accuracy | Macro Prec. | Macro Recall | Macro F1 | Weighted F1 | Feat. Ext. Time (s) | ML Fit Time (s) | Total Train Time (s) | Epochs (Best) |
| :--- | :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| **Base** | Chest X-Ray | ResNet50 | Approach-1 (SVM) | 80.13% | 84.62% | 74.36% | 75.95% | 78.46% | 30.00 | 2.48 | **32.48** | — |
| **Base** | Chest X-Ray | ResNet50 | Approach-1 (LR) | 81.73% | 85.44% | 76.58% | 78.30% | 80.46% | 30.00 | 0.14 | **30.15** | — |
| **Base** | Chest X-Ray | ResNet50 | Approach-2 (End-to-End) | **88.46%** | **91.54%** | **84.87%** | **86.79%** | **87.96%** | 0.00 | 0.00 | 424.21 | 15 (13) |
| **Bonus CNN** | Chest X-Ray | DenseNet121 | Approach-1 (SVM) | 79.81% | 87.39% | 73.16% | 74.72% | 77.55% | 31.31 | 0.81 | **32.12** | — |
| **Bonus CNN** | Chest X-Ray | DenseNet121 | Approach-1 (LR) | 82.05% | 88.50% | 76.15% | 78.07% | 80.40% | 31.31 | 0.10 | **31.40** | — |
| **Bonus CNN** | Chest X-Ray | DenseNet121 | Approach-2 (End-to-End) | **87.34%** | **90.42%** | **83.55%** | **85.45%** | **86.76%** | 0.00 | 0.00 | 397.52 | 14 (9) |
| **Bonus Dataset** | Brain MRI | ResNet50 | Approach-1 (SVM) | 89.88% | 90.41% | 89.88% | 89.65% | 89.65% | 14.60 | 4.68 | **19.28** | — |
| **Bonus Dataset** | Brain MRI | ResNet50 | Approach-1 (LR) | 90.44% | 90.96% | 90.44% | 90.17% | 90.17% | 14.60 | 0.19 | **14.79** | — |
| **Bonus Dataset** | Brain MRI | ResNet50 | Approach-2 (End-to-End) | **95.25%** | **95.59%** | **95.25%** | **95.14%** | **95.14%** | 0.00 | 0.00 | 163.58 | 15 (13) |

### Visual Infographics (300 DPI)

- **Performance Comparison:** [comparison_all_experiments.png](results/comparison_all_experiments.png) (plus per-suite charts `comparison_chest_xray_resnet50.png`, `comparison_chest_xray_densenet121.png`, `comparison_brain_mri_resnet50.png`)
- **Learning Curves:** [learning_curves_all.png](results/learning_curves_all.png) (plus per-run curves `learning_curves_*.png`)
- **Training Time Comparison:** [training_time_comparison.png](results/training_time_comparison.png)
- **Confusion Matrices:** `results/cm_<dataset>_<model>_<approach>.png` for all 9 runs

![All Experiments Metric Comparison](results/comparison_all_experiments.png)
![Learning Curves](results/learning_curves_all.png)
![Training Time Comparison](results/training_time_comparison.png)

---

## Conclusion & Answers to the 4 Guidance Questions (Requirement 4.2)

1. **How did the performance of the traditional ML classifier (based on DL-based learned features) compare to the performance of the end-to-end deep learning model?**
   Across every dataset and backbone tested, **Approach-2 (End-to-End DL) consistently outperformed Approach-1 (SVM & Logistic Regression)** on all classification metrics:
   - **Chest X-Ray (ResNet50):** End-to-End achieved **88.46%** accuracy (`0.8679` Macro F1), outperforming Logistic Regression (**81.73%**, `0.7830` Macro F1) by **+6.73%** accuracy and SVM (**80.13%**, `0.7595` Macro F1) by **+8.33%**.
   - **Chest X-Ray (DenseNet121):** End-to-End reached **87.34%** accuracy (`0.8545` Macro F1), beating LR (**82.05%**) by **+5.29%** and SVM (**79.81%**) by **+7.53%**.
   - **Brain MRI (ResNet50):** End-to-End reached **95.25%** accuracy (`0.9514` Macro F1)—including 100% recall on *No Tumor* and *Pituitary*—surpassing LR (**90.44%**) by **+4.81%** and SVM (**89.88%**) by **+5.37%**.
   Among traditional ML baselines, **Logistic Regression consistently edged out Linear SVM** by +0.56% to +2.24% accuracy on standardized GAP features.

2. **What are the observed advantages or limitations of using pre-trained DL models as fixed feature extractors for traditional ML algorithms versus allowing the model to learn and classify in a single integrated pipeline?**
   - **Approach-1 (Fixed Feature Extractor + ML):**
     - *Advantages:* Ultra-fast training (single forward pass + sub-5s ML fit), low GPU memory footprint (no backpropagation or optimizer state graphs), zero risk of catastrophic forgetting, and deterministic convex optimization for SVM/LR.
     - *Limitations:* ImageNet weights encode natural-object textures rather than subtle radiographic opacities or MRI tumor boundaries; frozen features cannot adapt to domain shift or class imbalance nuances as effectively (especially visible in Chest X-Ray `NORMAL` vs. `PNEUMONIA` recall: Macro Recall `73.2%–76.6%` vs. `83.5%–84.9%` for End-to-End).
   - **Approach-2 (End-to-End DL):**
     - *Advantages:* Jointly adapts convolutional filters to domain-specific medical cues (pulmonary consolidation, glioma/meningioma margins) and benefits directly from medical-safe training augmentation and class-weighted loss, yielding substantially higher sensitivity and F1-scores.
     - *Limitations:* Requires 10–14× longer wall-clock training, higher VRAM for gradients/activations, and careful regularization (`Dropout`, `EarlyStopping`, `ReduceLROnPlateau`) to prevent overfitting on small validation sets.

3. **Which approach proved to be more efficient in terms of training time?**
   **Approach-1 was dramatically more time-efficient—roughly 10× to 14× faster** than Approach-2:
   - **Chest X-Ray (ResNet50):** Approach-1 took **30.15 s** (LR) and **32.48 s** (SVM) vs. **424.21 s** for End-to-End (**13.1×–14.1× faster**).
   - **Chest X-Ray (DenseNet121):** Approach-1 took **31.40 s** (LR) and **32.12 s** (SVM) vs. **397.52 s** for End-to-End (**12.4×–12.7× faster**).
   - **Brain MRI (ResNet50):** Approach-1 took **14.79 s** (LR) and **19.28 s** (SVM) vs. **163.58 s** for End-to-End (**8.5×–11.1× faster**).
   Notably, over 90% of Approach-1's wall-clock time was the one-time CNN forward pass; fitting Logistic Regression itself took only **0.10–0.19 s**.

4. **Based on your findings, which strategy would you recommend for a resource-constrained environment (e.g., mobile or edge computing) versus a high-performance environment?**
   - **Resource-Constrained / Edge / Rapid Prototyping Environment:** Recommend **Approach-1 (especially DenseNet121 or MobileNet/EfficientNet features + Logistic Regression)** when on-device retraining, CPU-only hardware, strict energy budgets, or rapid baseline iteration is required—training/updating the linear head takes `<0.2 s` once embeddings are extracted, with strong baseline accuracy (`90.44%` on Brain MRI).
   - **High-Performance Clinical / GPU Environment:** Recommend **Approach-2 (End-to-End Fine-Tuning)** whenever GPU compute is available and diagnostic accuracy/sensitivity is mission-critical (e.g., minimizing missed pneumonia or glioma cases). The `+4.8% to +8.3%` accuracy gain and `+6.8% to +10.8%` Macro F1 gain decisively justify the one-time offline GPU training cost (~2.7–7.1 minutes on an RTX 5080).
