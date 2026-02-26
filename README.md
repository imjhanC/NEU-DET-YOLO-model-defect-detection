# NEU-DET Steel Surface Defect Detection with YOLOv8

This repository presents a systematic experimental study on steel surface defect detection using **YOLOv8** trained on the **NEU-DET dataset**. Multiple YOLOv8 model variants and training strategies were evaluated, with a particular focus on improving the detection performance of **crazing defects**, which are known to be thin, low-contrast, and difficult to localize.

---

## Dataset

The experiments are conducted on the **NEU Surface Defect Detection (NEU-DET)** dataset, which contains grayscale steel surface images annotated with bounding boxes for the following defect classes:

* patches
* crazing
* inclusion
* scratches

**Validation split statistics:**

* Images: 360
* Instances: 606

---

## Experimental Setup

* Framework: Ultralytics YOLOv8 (v8.4.14)
* Python: 3.10.0
* PyTorch: 2.7.1 + CUDA 11.8
* GPU: NVIDIA GeForce RTX 3070 Laptop GPU (8 GB VRAM)

All models were evaluated on the same validation set for fair comparison.

---

## Models Evaluated

Five models were trained and evaluated:

| Model    | Description                                  |
| -------- | -------------------------------------------- |
| Model #1 | YOLOv8s baseline                             |
| Model #2 | YOLOv8s retrained (different run)            |
| Model #3 | YOLOv8s (higher-capacity / accurate variant) |
| Model #4 | YOLOv8m (medium model)                       |
| Model #5 | YOLOv8s with targeted crazing optimization   |

---

## Quantitative Results

### Overall Performance

| Model    | Params | GFLOPs | Precision | Recall    | mAP50 | mAP50-95  |
| -------- | ------ | ------ | --------- | --------- | ----- | --------- |
| Model #1 | 3.0M   | 8.1    | 0.713     | 0.735     | 0.777 | 0.451     |
| Model #2 | 3.0M   | 8.1    | 0.712     | 0.734     | 0.790 | 0.460     |
| Model #3 | 11.1M  | 28.4   | 0.716     | 0.744     | 0.781 | **0.468** |
| Model #4 | 25.8M  | 78.7   | 0.648     | 0.729     | 0.740 | 0.415     |
| Model #5 | 11.1M  | 28.4   | **0.736** | **0.758** | 0.779 | 0.448     |

---

### Crazing Defect Performance

| Model    | Precision | Recall    | mAP50     | mAP50-95 |
| -------- | --------- | --------- | --------- | -------- |
| Model #1 | 0.613     | 0.265     | 0.413     | 0.147    |
| Model #2 | 0.574     | 0.269     | 0.422     | 0.155    |
| Model #3 | 0.507     | 0.387     | 0.413     | 0.156    |
| Model #4 | 0.483     | 0.277     | 0.350     | 0.143    |
| Model #5 | 0.486     | **0.452** | **0.436** | 0.153    |

**Key observation:** Model #5 achieves a substantial improvement in crazing recall compared to all baseline models, confirming the effectiveness of the proposed optimization strategy.

---

## Proposed Optimization Strategy (Model #5)

Model #5 incorporates the following techniques:

1. **Resolution Enhancement**

   * Training image size increased to 768×768 to preserve thin crack structures.

2. **Contrast-Aware and Structure-Preserving Data Augmentation**

   * Reduced mosaic augmentation
   * Disabled copy-paste and mixup
   * Increased brightness and saturation variation

3. **Loss Re-weighting**

   * Increased bounding box loss weight to improve localization of thin defects
   * Adjusted classification and distribution focal loss weights

4. **Recall-Prioritized Detector Optimization**

   * Optimization focused on reducing missed crazing defects, accepting a minor precision trade-off

This approach improves defect visibility and encourages the model to focus on hard, low-contrast samples without changing the network architecture.

---

## Training Configuration (Model #5)

```python
model.train(
    data="yolo_training.yaml",
    epochs=150,
    imgsz=768,
    batch=10,
    mosaic=0.4,
    copy_paste=0.0,
    mixup=0.0,
    hsv_v=0.4,
    hsv_s=0.3,
    box=8.0,
    cls=0.6,
    dfl=1.5,
    project="YOLO_MODELS",
    name="neu-det-crazing-tuned",
    exist_ok=True
)
```

---

## Conclusions

* Increasing model size alone does not guarantee improved performance on fine-grained defects such as crazing.
* Crazing detection is primarily limited by feature visibility and bounding box tightness rather than dataset imbalance or overfitting.
* Resolution enhancement and targeted optimization significantly improve recall for thin, low-contrast defects.
* The proposed method provides a practical and reproducible approach for industrial surface defect detection tasks.

---

## Future Work

* Bounding box refinement and relabeling for crazing defects
* Exploration of instance segmentation for crack-like defects
* Two-stage detection pipelines for further recall improvement

---

## Acknowledgements

* NEU Surface Defect Detection Dataset from https://www.kaggle.com/datasets/rdsunday/neu-urface-defect-database
* Ultralytics YOLOv8 framework

---

## License

This project is released for academic and research purposes. Please cite appropriately if used in publications.
