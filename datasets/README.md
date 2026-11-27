# Datasets Directory (`v2/datasets/`)

Place your downloaded training and evaluation datasets in the folders below.

## 1. `f1_sku110k/` — Dense Retail Shelf Goods (Only Dataset Needed for Function 1)
- **Source:** [Ultralytics SKU-110K Docs](https://docs.ultralytics.com/datasets/detect/sku-110k) | [GitHub CVPR19](https://github.com/eg4000/SKU110K_CVPR19) | [Hugging Face Mirror](https://huggingface.co/datasets/finedet/sku110k)
- **Expected YOLO Layout:**
  ```text
  datasets/f1_sku110k/
  ├── f1_sku110k.yaml
  ├── images/
  │   ├── train/   (*.jpg)
  │   └── val/     (*.jpg)
  └── labels/
      ├── train/   (*.txt, class 0 = merchandise_item)
      └── val/     (*.txt)
  ```
- **Train Command:**
  ```powershell
  ..\v1\.venv\Scripts\python.exe scripts\train_f1_models.py --epochs 50 --imgsz 960
  ```
- **Output Weight Target:** Automatically saves `best.pt` to `weights/f1_shelf_items.pt`.

## 2. `f1_local_eval/` — Optional Local Convenience-Store Test Photos
- Drop 50–100 local aisle test photos (e.g., 7-Eleven / 99 Speedmart / demo shelf) here for thesis generalization testing.

## 3. `f2_mot20_overhead/` — Reserved for Function 2 (Ceiling Heatmap)
- Reserved for Phase 2 overhead crowd dataset.
