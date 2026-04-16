# Single Tree Instance Segmentation

This setup targets your competition dataset at `E:\Desktop\比赛数据集` and uses MMDetection for one-class tree crown instance segmentation.

## Dataset Summary

- Task: COCO-format instance segmentation
- Class count: 1
- Class name: `crown`
- Image size: `1024 x 1024`
- Training images: `7267`
- Validation images: `816`
- Test images: `3000`

## Dataset Layout

- `Training_set/Dataset_1_train` to `Training_set/Dataset_9_train`
- `Validation_set/images`
- `Validation_set/annotation/validation_gt.json`
- `Testing_set/images`
- `Testing_set/images_id/testing_img_id.json`

## Config

- Config file: `configs/single_tree/mask-rcnn_r50_fpn_24e_single_tree.py`
- Model: `Mask R-CNN R50-FPN`
- Epochs: `24`
- Default batch size: `2`
- Default learning rate: `0.005`

## Train

```bash
python tools/train.py configs/single_tree/mask-rcnn_r50_fpn_24e_single_tree.py
```

Single GPU with an explicit work directory:

```bash
python tools/train.py configs/single_tree/mask-rcnn_r50_fpn_24e_single_tree.py --work-dir work_dirs/single_tree_mask_rcnn
```

## Validate

```bash
python tools/test.py configs/single_tree/mask-rcnn_r50_fpn_24e_single_tree.py work_dirs/single_tree_mask_rcnn/best_coco_segm_mAP_epoch_*.pth
```

## Test / Submission Export

```bash
python tools/test.py configs/single_tree/mask-rcnn_r50_fpn_24e_single_tree.py work_dirs/single_tree_mask_rcnn/best_coco_segm_mAP_epoch_*.pth
```

The formatted test results will be written under:

```text
work_dirs/single_tree_test/results.*
```

## Notes

- The config uses `ConcatDataset` to combine all 9 training subsets directly.
- Validation metrics use COCO `bbox` and `segm`, with `segm` as the saved best checkpoint target.
- If you increase total batch size, you should scale the learning rate accordingly.
