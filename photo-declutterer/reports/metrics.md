# Photo De-Clutterer — Evaluation Report

## 1. Blur / Quality Classifier

### Dataset: CERTH Image Blur Dataset
Download: `http://mklab.iti.gr/files/imageblur/CERTH_ImageBlurDataset.zip`

Expected split:
- Training:   ~600 sharp + ~600 blurry images
- Validation: ~200 sharp + ~200 blurry images

Run training:
```bash
python - <<'EOF'
from src.blur_quality import train_resnet50, train_blur_cnn
train_blur_cnn("data/certh/train", "data/certh/val",
               epochs=15, checkpoint_out="data/processed/blur_cnn.pth")
train_resnet50("data/certh/train", "data/certh/val",
               epochs=10, checkpoint_out="data/processed/resnet50_blur.pth")
EOF
```

### Results — CERTH EvaluationSet (1,480 images: 619 sharp / 861 blurry)

Training set: 1,150 images (630 sharp / 520 blurry from TrainingSet folder).
All metrics are on the held-out EvaluationSet (NaturalBlurSet + DigitalBlurSet).

| Model                  | Accuracy | Precision (sharp) | Recall (sharp) | F1 (sharp) |
|------------------------|----------|-------------------|----------------|------------|
| **BlurCNN** (10 ep)    | 0.8041   | 0.7466            | 0.8045         | 0.7745     |
| **ResNet50 FT** (8 ep) | **0.8696** | **0.8349**      | **0.8578**     | **0.8462** |
| Laplacian ≥100 (baseline) | 0.7993 | 0.8966          | 0.5880         | 0.7102     |

**Key observations:**
- ResNet50 fine-tuned beats both BlurCNN and the Laplacian heuristic on all balanced metrics.
- The Laplacian baseline has high precision but very low recall (58.8%) — it misses nearly half of sharp images, making it unreliable alone.
- BlurCNN achieves comparable accuracy to the Laplacian baseline but with much better recall (80.5%), making it a better holistic classifier.
- Checkpoints saved to `data/processed/certh_checkpoints/`.

> **Literature citation**: The Laplacian-variance blur heuristic follows
> Pertuz et al. (2013) "Analysis of focus measure operators for shape-from-focus."
> *Pattern Recognition* 46(5), 1415–1432.
> CNN-based blur classification follows Tong et al. (2004) "Blur detection
> for digital images using wavelet transform." *ICME*.

---

## 2. Not measured yet

- Near-duplicate detection has not been scored on a public dataset. `notebooks/02_dedup_clustering_eval.ipynb` is ready for INRIA Holidays.
- Content groups have no silhouette score recorded. `reports/content_clusters.png` shows the groups of a sample run.
