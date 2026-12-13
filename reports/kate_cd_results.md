# Phase 10: Kahramanmaraş earthquake (KATE-CD)

**Question:** can the model trained on xBD find building damage in an earthquake it has never seen (Kahramanmaraş, Türkiye, 2023)? Does a small labelled set from the new region help?

- **Model:** Siamese TransUNet with class-weighted CE (Phase 9, run 2; xBD test xView2 score 0.742).
- **Experiments:** (1) zero-shot test, without any training on KATE-CD; (2) fine-tuning on the KATE-CD training images.
- **Code:** `src/data/kate_cd.py`, `src/metrics/binary.py`, `src/evaluate.py` (`evaluate_binary`), `src/finetune.py` · **Config:** `configs/kate_cd_finetune.yaml`
- **Notebooks (Kaggle):** `10a_kate_cd_download`, `10b_zero_shot_kate_cd`, `10c_finetune_kate_cd`, `10d_finetuned_test_kate_cd`
- **Raw results:** `reports/kate_cd_zero_shot.json`, `reports/kate_cd_finetuned.json` · **Log:** `reports/logs/kate_cd_finetune_log.csv`

![Overview](figures/kate_cd/00overview.png)

---

## 1. Data: KATE-CD

KATE-CD is a change detection dataset of the 2023 Kahramanmaraş earthquakes, published on Hugging Face (`CSCRS/kate-cd`).

| | |
|---|---|
| Cities | Adıyaman, Gaziantep, Hatay, Kahramanmaraş, Kilis, Osmaniye, Malatya |
| Imagery | Maxar Open Data and Airbus Pleiades, about 0.3–0.5 m per pixel |
| Pairs | 486 pre/post pairs, 512 × 512 pixels |
| Split (given with the dataset) | 404 train, 44 validation, 38 test |
| Labels | binary: 1 = damaged building (polygon), 0 = everything else |
| Damaged pixels | 3.67% (train), 3.20% (validation), 2.83% (test) |

Why this dataset: the model needs a pre and a post **RGB** image of the same area and pixel-level labels. Other candidates were not used: BRIGHT uses SAR (radar) post-event images; the Türkiye subset of EBD could not be verified as downloadable.

Differences from xBD:

- **Only damage is labelled.** Undamaged buildings are not marked; they belong to class 0 together with the background. KATE-CD therefore does not measure building localization.
- **Every image contains damage.** The tiles were selected around damaged buildings; they do not represent a whole city.
- **Pre and post images can look very different** (different satellites, viewing angles and light), more than in xBD.
- **Labels are coarse polygons** that do not follow the building outlines exactly.

![KATE-CD examples](figures/kate_cd/01kate_cd_examples.png)

---

## 2. Method

### 2.1 Class reduction (5 classes → 2 classes)

The xBD model predicts 5 classes (background, no damage, minor, major, destroyed); KATE-CD has 2. The probability that a pixel is damaged is the **sum of the probabilities of the damage classes**; the pixel is damaged if this sum is above 0.5. Summing keeps the "damaged" answer when the model is unsure about the damage level (the damage classes split the probability between them).

Minor damage is ambiguous, so two reports are given:

| Report | Damaged = |
|---|---|
| A (minor included) | minor + major + destroyed |
| B (minor excluded) | major + destroyed |

![Class reduction](figures/kate_cd/02class_reduction.png)

### 2.2 Metrics

Precision, recall, F1 and IoU of the **damaged class**, over all pixels of a set (TP, FP and FN summed over the images). Accuracy is not used: about 97% of the pixels are undamaged, so a model that predicts "undamaged" everywhere would reach about 97% accuracy.

![Metrics](figures/kate_cd/03metrics.png)

The new functions were first tested on small examples with known answers (e.g. the example pixel of the class reduction figure gives 0.55 for Report A and 0.35 for Report B).

### 2.3 Zero-shot test

The xBD checkpoint (run 2, `best.pt`, epoch 37) is used without any change. Main result: the 38 test images. Additional result: all 486 images (the zero-shot model has seen none of them).

### 2.4 Fine-tuning

- **Start:** the same xBD checkpoint. Encoder and decoder keep their xBD weights; the 5-class head is replaced by a new **2-class head** (0 = undamaged, 1 = damaged).
- **Data:** 404 training images with flips and 90° rotations (no crop, no patches); the 44 validation images select the best epoch.
- **Loss:** class-weighted cross-entropy; the weights are computed from the KATE-CD training masks with the same formula as for xBD (smoothed inverse frequency): 0.327 (undamaged) and 1.673 (damaged).
- **Optimizer:** AdamW, learning rate 1e-5 for the encoder and 1e-4 for the decoder and the new head (as in Phase 9).
- **Training:** batch size 4 on one GPU, mixed precision, up to 30 epochs, early stopping on the validation F1 with patience 6 (20% of the maximum).
- **Test:** the 38 test images, once, after checking that the checkpoint reproduces its validation F1.

All settings (threshold 0.5, reports A and B, epoch selection on validation) were fixed before the test images were evaluated.

---

## 3. Results

### 3.1 Zero-shot

| Report | Images | F1 | IoU | Precision | Recall |
|---|---|---|---|---|---|
| A (minor included) | 38 test | 0.150 | 0.081 | 0.087 | 0.541 |
| | 486 all | 0.147 | 0.079 | 0.083 | 0.625 |
| **B (minor excluded)** | 38 test | **0.211** | **0.118** | **0.134** | 0.498 |
| | 486 all | 0.182 | 0.100 | 0.109 | 0.568 |

![Zero-shot scores](figures/kate_cd/04zero_shot_scores.png)

- The model finds **about half of the damage** (recall 0.50–0.63) but gives **many false alarms** (precision 0.08–0.13). On the test images it calls 10.5% (Report B) and 17.6% (Report A) of the pixels damaged, while only 2.8% are damaged.
- Excluding minor (Report B) reduces the false alarms and gives the higher F1: the model often calls intact buildings "minor" (as on xBD, Phase 7 and 8).
- The scores on the 38 test images are close to those on all 486 images, so the test set is representative.

![Zero-shot examples](figures/kate_cd/05zero_shot_examples.png)

- **Test 12:** the two collapsed buildings are found exactly (F1 0.91).
- **Test 8:** the pre and post images look very different (red roofs vs. white roofs and long shadows); the model takes this change for damage (F1 0.07).
- **Test 25:** dense city; the model marks large areas while only two buildings are labelled. Some of these areas may be really damaged but not labelled.
- The false alarms are concentrated in a few difficult images.

![Zero-shot table](figures/kate_cd/06zero_shot_table.png)

### 3.2 Fine-tuning

- Best validation F1 **0.577 at epoch 15**; early stopping after epoch 21 (about 34 minutes).
- After epoch 15 the training loss kept decreasing (0.063 → 0.048) while the validation F1 did not improve: the model started to fit the 404 training images (overfitting); early stopping keeps the epoch-15 model.
- Checkpoint check before the test: validation F1 0.5769, as during training.

### 3.3 Zero-shot vs. fine-tuned (38 test images)

| | F1 | IoU | Precision | Recall |
|---|---|---|---|---|
| Zero-shot, Report A | 0.150 | 0.081 | 0.087 | 0.541 |
| Zero-shot, Report B | 0.211 | 0.118 | 0.134 | 0.498 |
| **Fine-tuned** | **0.659** | **0.492** | **0.635** | **0.686** |

![Comparison table](figures/kate_cd/07finetune_vs_zero_shot_table.png)

![Comparison scores](figures/kate_cd/08finetune_vs_zero_shot_scores.png)

- **F1 0.21 → 0.66** (about three times higher).
- The largest gain is in **precision (0.13 → 0.63)**: far fewer false alarms. Recall also increases (0.50 → 0.69).
- The fine-tuned model calls 3.1% of the test pixels damaged (true: 2.8%; zero-shot: 10.5%).
- The test F1 (0.659) is higher than the validation F1 (0.577); with 38 and 44 images, a difference of this size is within the variation between small sets.

![Comparison examples](figures/kate_cd/09finetune_vs_zero_shot_examples.png)

- **Test 12:** F1 0.91 → 0.91; fine-tuning did not damage what the model already did well.
- **Test 8:** F1 0.07 → 0.76; the fine-tuned model no longer takes the difference between the two satellite images for damage and marks only the collapsed buildings.
- **Test 26:** F1 0.06 → 0.70; in the dense city, only the two labelled buildings and one small extra area are marked.

---

## 4. Conclusions

1. **The xBD model does not transfer well to a new earthquake on its own** (F1 0.21): it finds about half of the damage but gives many false alarms, mainly where the pre and post images look very different.
2. **A small labelled set from the new region is enough to make it useful:** fine-tuning on 404 KATE-CD images (34 minutes) raises the F1 to 0.66, mainly by removing false alarms.
3. **Minor damage is the weak point of the class reduction:** counting minor as damaged lowers the zero-shot F1 (0.15 vs. 0.21), consistent with the "no damage → minor" errors seen on xBD.

## 5. Limitations

- Small test set (38 images) and one training run; differences of a few points are not interpreted.
- Binary, coarse labels: the model cannot be evaluated on the damage levels or on building localization; some predicted damage may be real but unlabelled.
- The tiles were selected around damaged buildings; scores on a whole city may be lower.
- The comparison changes two things at once: the zero-shot model uses the reduced 5-class head, the fine-tuned model a new 2-class head.
- The KATE-CD page does not state a license; the dataset is used for academic purposes only and cited.
