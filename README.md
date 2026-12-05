# EdgeBlight-Net 
**Uncertainty-Gated Lightweight Hybrid CNN-Transformer for Multi-Label Potato Blight Detection & Severity Estimation**

EdgeBlight-Net is an edge-deployable deep learning framework designed to simultaneously detect **Early Blight** (*Alternaria solani*), **Late Blight** (*Phytophthora infestans*), and **co-occurring infections** $(y_{\text{EB}}=1, y_{\text{LB}}=1)$ on potato leaves while estimating continuous disease severity—running in real time on a single-thread CPU.

---

## Key Highlights
* **Ultra-Lightweight Backbone:** Built on **EdgeNeXt-XX-Small** (**1.28M parameters**, ~5 MB weight size, ~0.26 GFLOPs).
* **Adaptive Uncertainty Gate ($\tau = 0.298$):** Uses Normalized Shannon Entropy at Stage 3 to route **71.7%** of clear leaves through a fast early-exit path while reserving deep computation for ambiguous or co-infected leaves.
* **Annular Ring & Frequency Fusion:** Extracts active lesion boundaries ($M_{\text{ring}} = M_{\text{lesion}} \ominus M_{\text{core}}$) alongside Laplacian and Gaussian maps, refined via **Coordinate Attention**.
* **Dual-Head Multi-Label Output:** Predicts independent presence probabilities $(p_{\text{EB}}, p_{\text{LB}})$ via dual Sigmoid activations alongside a continuous severity ratio $s \in [0, 1]$.

---

## Benchmark Performance
| Metric | EdgeBlight-Net |
| :--- | :--- |
| **Mean Average Precision (mAP)** | **98.5%** |
| **Co-Infection Detection Accuracy** | **65.0%** *(vs. 0% in MobileViT-v2)* |
| **CPU Inference Speed (Single-Thread)** | **30.7 FPS** (~32.6 ms/image) |
| **Early-Exit Routing Rate** | **71.7%** |
| **Total Parameters** | **1.28 Million** |

*(Detailed run logs and evaluation metrics are saved in `results_table.md` and `runs/`.)*

---

## Dataset Setup
The curated multi-label potato leaf dataset (PlantVillage, PLD Pakistan, PlantDoc, PlantSeg, and Poisson-blended co-infection samples) is hosted on Kaggle:
* **Kaggle Dataset:** [Potato Early and Late Blight Co-Infection Dataset](https://www.kaggle.com/datasets/hiteshkumaripu/potato-early-and-late-blight-co-infection-dataset)

1. Download the dataset archive from Kaggle and extract it into `data/raw/` following the folder convention (`early`, `late`, `health`, `both`):
   ```text
   EdgeBlight-Net/
   └── data/
       ├── manifest.csv
       └── raw/
           └── <source>/
               └── <class_folder>/    # folder name must contain: early / late / health / both

               ```
   *(If using PlantSeg masks, place them under `data/raw/plantseg/masks/<stem>.png`.)*

---

## Step-by-Step Usage Guide

### 1. Environment Setup
```bash
git clone [https://github.com/HiteshKumar305/EdgeBlight-Net.git](https://github.com/HiteshKumar305/EdgeBlight-Net.git)
cd EdgeBlight-Net
pip install -r requirements.txt

# Optional: Run quick sanity/smoke test
bash scripts/smoke_test.sh
```

### 2. Dataset Preparation & Synthetic Co-Infection Augmentation
```bash
# Generate stratified 70/15/15 split manifest with perceptual hash deduplication
python tools/prepare_dataset.py

# Generate synthetic co-infection training samples via Poisson blending (TRAIN split only)
python tools/poisson_blend.py --n 410
```

### 3. Training & Ablation Studies
```bash
# Train EdgeBlight-Net
python train.py --kind edgeblight --out runs/edgeblight

# Train Baseline model
python train.py --kind baseline --out runs/baseline

# Ablation runs (without annular ring or coordinate attention)
python train.py --kind edgeblight --no-ring --out runs/edgeblight_noring
python train.py --kind edgeblight --no-ca --out runs/edgeblight_noca
```

### 4. Evaluation & Single-Thread CPU Benchmarking
```bash
# Evaluate trained runs
python evaluate.py --run runs/edgeblight
python evaluate.py --kind baseline --run runs/baseline

# Run single-thread CPU latency & FPS benchmark
python benchmark.py

# Compare all runs side-by-side
python compare.py runs
```

### 5. Annular Ring Visualization
```bash
python tools/visualize_ring.py --img leaf.jpg --out ring_figure.png
```

---

## Methodology Notes
- **Leak-Free Evaluation:** Synthetic Poisson-blended co-infection images are strictly restricted to the `train` split; validation and test sets contain 100% real leaf imagery.
- **Severity Ground Truth:** Continuous severity supervision is derived from synthetic compositing alpha masks and annotated leaf masks (`severity_mae_real` is evaluated separately from single-disease cases).
- **Lesion Mask Extraction:** Where pixel-level masks (e.g., PlantSeg) are unavailable, morphological color-threshold pseudo-masks are generated to extract the active annular lesion ring.
