# 这份配置继承了两个 MMDetection 基础配置：
# 1. Mask R-CNN R50-FPN 的模型结构
# 2. 默认运行时配置（日志、hook、可视化等基础行为）
_base_ = [
    '../_base_/models/mask-rcnn_r50_fpn.py',
    '../_base_/default_runtime.py'
]

# 数据集类型使用 COCO 格式数据集。
# 你的训练集/验证集/测试集标注都是 COCO 风格 JSON，所以这里选 CocoDataset。
dataset_type = 'CocoDataset'

# 数据根目录。
# 这里的 Unicode 写法和 'E:/Desktop/比赛数据集/' 是等价的，
# 主要是为了尽量避免某些终端或日志里中文路径显示乱码。
data_root = 'E:/Desktop/\u6bd4\u8d5b\u6570\u636e\u96c6/'

# backend_args 用于指定更底层的文件读取后端。
# 本地磁盘数据一般不需要特殊设置，所以设为 None 即可。
backend_args = None

# 你的任务只有 1 个类别：树冠 crown。
# 注意这里必须是 tuple，单元素 tuple 末尾需要保留逗号。
classes = ('crown', )

# metainfo 会传给数据集和可视化器，告诉系统类别名是什么。
metainfo = dict(classes=classes)

# 输入图像统一缩放到 1024x1024。
# keep_ratio=False 表示直接拉伸到这个尺寸，而不是按比例缩放。
image_scale = (1024, 1024)

# 训练数据流水线：
# 1. 读取图像
# 2. 读取 bbox 和 mask 标注
# 3. 缩放到固定尺寸
# 4. 以 0.5 概率做随机翻转
# 5. 打包成模型输入格式
train_pipeline = [
    dict(type='LoadImageFromFile', backend_args=backend_args),
    dict(type='LoadAnnotations', with_bbox=True, with_mask=True),
    dict(type='Resize', scale=image_scale, keep_ratio=False),
    dict(type='RandomFlip', prob=0.5),
    dict(type='PackDetInputs')
]

# 验证数据流水线和训练不同：
# 1. 一般不做随机增强
# 2. 仍然需要读取标注，因为验证时要计算 mAP
# 3. meta_keys 指定哪些元信息要一起打包，供评估和可视化使用
val_pipeline = [
    dict(type='LoadImageFromFile', backend_args=backend_args),
    dict(type='Resize', scale=image_scale, keep_ratio=False),
    dict(type='LoadAnnotations', with_bbox=True, with_mask=True),
    dict(
        type='PackDetInputs',
        meta_keys=('img_id', 'img_path', 'ori_shape', 'img_shape',
                   'scale_factor'))
]

# 测试数据流水线：
# 与验证相比，不再读取 GT 标注，因为测试集没有真值，只需要做推理和导出结果。
test_pipeline = [
    dict(type='LoadImageFromFile', backend_args=backend_args),
    dict(type='Resize', scale=image_scale, keep_ratio=False),
    dict(
        type='PackDetInputs',
        meta_keys=('img_id', 'img_path', 'ori_shape', 'img_shape',
                   'scale_factor'))
]


# 你的训练集被拆成了 Dataset_1_train ~ Dataset_9_train 九个子集。
# 这个函数的作用是根据子集编号，生成一个对应的 CocoDataset 配置。
def build_train_subset(dataset_idx):
    # 例如 dataset_idx=1 时，subset_name = 'Dataset_1_train'
    subset_name = f'Dataset_{dataset_idx}_train'

    # 返回一个标准的 CocoDataset 配置字典。
    return dict(
        # 数据集类型：COCO
        type=dataset_type,
        # 根目录：E:/Desktop/比赛数据集/
        data_root=data_root,
        # 标注文件路径：某个子集下的 annotation/*.json
        ann_file=f'Training_set/{subset_name}/annotation/{subset_name}.json',
        # 图像目录路径：某个子集下的 images/
        data_prefix=dict(img=f'Training_set/{subset_name}/images/'),
        # 过滤没有标注的图像，同时过滤掉尺寸特别小的样本
        filter_cfg=dict(filter_empty_gt=True, min_size=32),
        # 类别信息
        metainfo=metainfo,
        # 使用训练流水线
        pipeline=train_pipeline,
        # 文件读取后端
        backend_args=backend_args)


# 训练 dataloader 配置。
# 这里的 batch_size 是“每张卡”的 batch size。
train_dataloader = dict(
    # 当前设置为每张卡一次送 2 张图。
    batch_size=2,
    # Windows 下多进程数据加载容易报 DataLoader worker exited unexpectedly，
    # 所以这里保守设为 0，表示由主进程自己读数据。
    num_workers=0,
    # persistent_workers 只有在 num_workers>0 时才更有意义。
    # 这里关闭它，避免 Windows 下 worker 常驻带来的不稳定问题。
    persistent_workers=False,
    # 训练时打乱样本顺序。
    sampler=dict(type='DefaultSampler', shuffle=True),
    # 按图像宽高比组 batch，减少 padding 浪费。
    batch_sampler=dict(type='AspectRatioBatchSampler'),
    # 训练集由 9 个子集拼接而成。
    dataset=dict(
        type='ConcatDataset',
        datasets=[build_train_subset(dataset_idx) for dataset_idx in range(1, 10)]))

# 验证 dataloader 配置。
val_dataloader = dict(
    # 验证时通常 1 张图一批，方便稳定评估。
    batch_size=1,
    # 仍然使用 0 worker，优先保证 Windows 下验证稳定。
    num_workers=0,
    # 不保留常驻 worker。
    persistent_workers=False,
    # 验证不丢弃最后一个 batch。
    drop_last=False,
    # 验证时不打乱顺序。
    sampler=dict(type='DefaultSampler', shuffle=False),
    dataset=dict(
        # 验证集仍然是标准 COCO 数据集。
        type=dataset_type,
        # 根目录
        data_root=data_root,
        # 验证标注 JSON
        ann_file='Validation_set/annotation/validation_gt.json',
        # 验证图像目录
        data_prefix=dict(img='Validation_set/images/'),
        # 类别信息
        metainfo=metainfo,
        # test_mode=True 表示以验证/测试模式构建数据集，不做训练用过滤和行为。
        test_mode=True,
        # 验证使用 val_pipeline
        pipeline=val_pipeline,
        # 文件读取后端
        backend_args=backend_args))

# 测试 dataloader 配置。
test_dataloader = dict(
    # 测试时也是 1 张图一批。
    batch_size=1,
    # 同样使用 0 worker，优先稳定。
    num_workers=0,
    # 不保留 worker。
    persistent_workers=False,
    # 不丢弃最后一个 batch。
    drop_last=False,
    # 测试不打乱顺序，这样输出顺序更可控。
    sampler=dict(type='DefaultSampler', shuffle=False),
    dataset=dict(
        # 测试集也按 COCO 数据集读取。
        type=dataset_type,
        # 根目录
        data_root=data_root,
        # 测试集提供的是 image_id JSON，不包含真值标注。
        ann_file='Testing_set/images_id/testing_img_id.json',
        # 测试图像目录
        data_prefix=dict(img='Testing_set/images/'),
        # 类别信息
        metainfo=metainfo,
        # 测试模式
        test_mode=True,
        # 测试流水线
        pipeline=test_pipeline,
        # 文件读取后端
        backend_args=backend_args))

# 验证评估器：
# 使用 COCO 指标同时评估 bbox 和 segm。
val_evaluator = dict(
    type='CocoMetric',
    # 评估器需要知道验证集真值标注在哪。
    ann_file=data_root + 'Validation_set/annotation/validation_gt.json',
    # 同时计算框 mAP 和 mask mAP。
    metric=['bbox', 'segm'],
    # format_only=False 表示不仅导出结果，还要真的计算指标。
    format_only=False,
    # 文件读取后端
    backend_args=backend_args)

# 测试评估器：
# 由于比赛测试集通常没有真值，这里只导出结果，不现场计算指标。
test_evaluator = dict(
    type='CocoMetric',
    # 测试 image_id 文件
    ann_file=data_root + 'Testing_set/images_id/testing_img_id.json',
    # 导出 bbox 和 segm 结果
    metric=['bbox', 'segm'],
    # format_only=True 表示只生成提交/保存用结果文件，不计算 mAP。
    format_only=True,
    # 最终会得到 results.bbox.json / results.segm.json 这类文件。
    outfile_prefix='./work_dirs/single_tree_test/results',
    # 文件读取后端
    backend_args=backend_args)

# 模型配置只覆写分类头的类别数。
# 基础模型来自 _base_，原始 COCO 是 80 类，这里要改成 1 类。
model = dict(
    roi_head=dict(
        # bbox 分类头类别数改为 1
        bbox_head=dict(num_classes=1),
        # mask 分割头类别数也改为 1
        mask_head=dict(num_classes=1)))

# 训练主循环：
# 采用按 epoch 训练，共训练 50 个 epoch，每 5 个 epoch 验证一次。
train_cfg = dict(type='EpochBasedTrainLoop', max_epochs=50, val_interval=5)

# 验证循环类型。
val_cfg = dict(type='ValLoop')

# 测试循环类型。
test_cfg = dict(type='TestLoop')

# 学习率调度器配置。
param_scheduler = [
    # 第一个调度器：LinearLR
    # 作用是 warmup，即训练刚开始前 500 个 iteration 里，
    # 让学习率从正式学习率的 0.1% 线性升到正常值。
    dict(
        type='LinearLR', start_factor=0.001, by_epoch=False, begin=0, end=500),
    # 第二个调度器：MultiStepLR
    # 在第 35 和 45 个 epoch 将学习率分别乘以 gamma=0.1。
    dict(
        type='MultiStepLR',
        begin=0,
        end=50,
        by_epoch=True,
        milestones=[35, 45],
        gamma=0.1)
]

# 优化器封装。
optim_wrapper = dict(
    type='OptimWrapper',
    optimizer=dict(
        # 使用 SGD 优化器
        type='SGD',
        # 基础学习率
        lr=0.005,
        # 动量，帮助优化更平滑
        momentum=0.9,
        # 权重衰减，用于正则化
        weight_decay=0.0001))

# 自动缩放学习率开关。
# 这里关闭自动缩放，表示当前 lr=0.005 是你手工设定的值。
# base_batch_size=2 表示这个学习率大致是按总 batch size=2 的参考值设置的。
auto_scale_lr = dict(enable=False, base_batch_size=2)

# 默认 hooks。
default_hooks = dict(
    # checkpoint hook：
    # 每 1 个 epoch 存一次权重，最多保留 3 个，同时按 segm mAP 保存 best 权重。
    checkpoint=dict(interval=1, max_keep_ckpts=3, save_best='coco/segm_mAP'),
    # visualization hook：
    # 在验证/测试阶段把预测结果画出来，方便你看模型输出效果。
    visualization=dict(
        type='DetVisualizationHook',
        # draw=True 表示真的绘制结果，而不是只跑评估。
        draw=True,
        # interval=1 表示每次验证都执行可视化。
        interval=1,
        # show=False 表示不弹窗显示，而是保存到文件。
        show=False,
        # 可视化输出目录，最终会在 work_dir 下看到对应结果图。
        test_out_dir='vis_data/val_vis'))

# visualizer 定义“怎么记日志、怎么画图”。
visualizer = dict(
    # 使用检测任务本地可视化器。
    type='DetLocalVisualizer',
    vis_backends=[
        # LocalVisBackend：把可视化结果和部分日志写到本地文件。
        dict(type='LocalVisBackend'),
        # TensorboardVisBackend：把训练曲线写到 TensorBoard，方便在线看 loss / mAP。
        dict(type='TensorboardVisBackend')
    ],
    # 可视化器名字
    name='visualizer')
