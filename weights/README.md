# Model Weights Directory (`v2/weights/`)

| Weight File | Status | Used By | Purpose |
| :--- | :--- | :--- | :--- |
| `yolo11n-pose.pt` | Ready (Pretrained COCO-Pose) | Function 1 (30 FPS) | Shopper tracking, 17 keypoints, 3-Tier Gaze Cone/Spotlight, Virtual-Palm Pick-Up |
| `f1_shelf_items.pt` | Ready (Trained SKU-110K, `87.0% mAP@50`) | Function 1 (`Auto-Detect Dots`) | Auto-places White Dots on retail shelf products & assigns vertical shelf tiers |
| `yolo11n.pt` | Ready (Base Backbone) | `scripts/train_f1_models.py` | Base pretrained YOLO11n weight for custom fine-tuning |
| `f2_overhead_best.pt` | Reserved (Phase 2) | Function 2 | Overhead MOT20 spatial heatmap & shelving stay |
