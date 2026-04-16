# AGENT.md

This file is a working guide for humans and coding agents operating in this
repository.

## Repository Identity

- Project: `mmdetection`
- Version in tree: `3.3.0` from `mmdet/version.py`
- Primary language: Python
- Package style: editable Python package with optional C++/CUDA extensions
- Core stack: PyTorch + MMEngine + MMCV
- Registry model: OpenMMLab registry pattern via `mmdet/registry.py`

The repository is large. A full file inventory shows about 2443 tracked files,
with most files under `configs/`, `mmdet/`, `tests/`, `projects/`, `docs/`,
and `tools/`.

## What This Repo Contains

Top-level directories have clear roles:

- `mmdet/`: the main library package
- `configs/`: primary experiment configs and model zoo configs
- `tests/`: unit tests and fixture data
- `tools/`: train, test, analysis, conversion, deployment, and dataset scripts
- `projects/`: experimental or project-style extensions
- `docs/`: English and Chinese documentation
- `demo/`: notebook and script demos
- `requirements/`: dependency groups
- `docker/`: container and serving assets
- `.github/`: issue templates, deployment workflow, PR template

## Main Runtime Entry Points

The main user-facing commands are:

- `tools/train.py`: single-process training entry
- `tools/test.py`: single-process evaluation entry
- `tools/dist_train.sh`: distributed training launcher
- `tools/dist_test.sh`: distributed evaluation launcher
- `demo/image_demo.py`: basic inference demo
- `mmdet/apis/inference.py`: programmatic init/inference entry points

`tools/train.py` and `tools/test.py` both:

- load a config with `mmengine.config.Config`
- merge `--cfg-options`
- derive `work_dir`
- build a runner from config
- call `runner.train()` or `runner.test()`

This means most behavior changes in this repo should be made through config
composition and registered modules, not by rewriting the launcher scripts.

## Architecture Summary

The codebase follows MMEngine conventions.

- Registries are defined in `mmdet/registry.py`
- Global module registration is handled by
  `mmdet/utils/setup_env.py:register_all_modules`
- Package import side effects matter: `mmdet/models/__init__.py`,
  `mmdet/datasets/__init__.py`, and related `__init__.py` files expose and
  register components
- Inference helpers live in `mmdet/apis/inference.py`
- Default runtime config lives in `configs/_base_/default_runtime.py`

Important package areas:

- `mmdet/models/`: detectors, heads, backbones, layers, losses, MOT, tracking
- `mmdet/datasets/`: dataset classes, wrappers, samplers, transforms
- `mmdet/engine/`: hooks, loops, schedulers, optimizer constructors
- `mmdet/evaluation/`: metrics, evaluator helpers, eval utilities
- `mmdet/structures/`: data sample and structure definitions
- `mmdet/visualization/`: local visualizer and visualization backends

## Config System

This repo relies heavily on MMEngine config inheritance.

Key facts:

- Base configs live under `configs/_base_/`
- Model zoo configs are grouped by algorithm under `configs/<family>/`
- There is also a packaged config mirror under `mmdet/configs/`
- Runtime defaults are usually inherited from `configs/_base_/default_runtime.py`
- Dataset definitions live in `configs/_base_/datasets/`
- Common schedules live in `configs/_base_/schedules/`

When changing model behavior, prefer:

1. Add or update a registered module in `mmdet/`
2. Wire it in through config
3. Add or update a focused test

When adding a custom module, you can:

- import it from the relevant `__init__.py`, or
- use `custom_imports` in the config to avoid broad package edits

## Common Commands

Environment and install:

```bash
pip install -U openmim
mim install mmengine
mim install "mmcv>=2.0.0"
pip install -v -e .
```

Training:

```bash
python tools/train.py configs/rtmdet/rtmdet_tiny_8xb32-300e_coco.py
python tools/train.py <CONFIG> --work-dir <WORK_DIR>
python tools/train.py <CONFIG> --resume
python tools/train.py <CONFIG> --cfg-options key=value
python tools/train.py <CONFIG> --auto-scale-lr
```

Distributed training:

```bash
bash tools/dist_train.sh <CONFIG> <GPUS>
PORT=29501 bash tools/dist_train.sh <CONFIG> <GPUS>
```

Testing:

```bash
python tools/test.py <CONFIG> <CHECKPOINT>
python tools/test.py <CONFIG> <CHECKPOINT> --show-dir <DIR>
python tools/test.py <CONFIG> <CHECKPOINT> --out results.pkl
bash tools/dist_test.sh <CONFIG> <CHECKPOINT> <GPUS>
```

Pytest:

```bash
pytest
pytest tests/test_apis/test_inference.py
pytest tests/test_datasets/test_coco.py
```

Formatting and lint:

```bash
pre-commit run --all-files
flake8
isort .
yapf -ir .
```

## Dependency and Version Constraints

From `mmdet/__init__.py`:

- `mmcv >= 2.0.0rc4, < 2.2.0`
- `mmengine >= 0.7.1, < 1.0.0`

Base runtime deps from `requirements/runtime.txt` include:

- `matplotlib`
- `numpy`
- `pycocotools`
- `scipy`
- `shapely`
- `six`
- `terminaltables`
- `tqdm`

Test-only dependencies are broader and include `pytest`, `xdoctest`,
`parameterized`, `onnx`, `onnxruntime`, `transformers`, and others.

## Testing Layout

Tests are organized by subsystem:

- `tests/test_apis`
- `tests/test_datasets`
- `tests/test_engine`
- `tests/test_evaluation`
- `tests/test_models`
- `tests/test_structures`
- `tests/test_utils`
- `tests/test_visualization`

There is substantial fixture data under `tests/data/`, including:

- COCO-like samples
- VOC fixture trees
- OpenImages samples
- CrowdHuman samples
- MMTrack-related config fixtures

If you change behavior in one subsystem, add or update the nearest matching
test module instead of only running broad smoke tests.

## Style and Tooling

Repo conventions are defined by:

- `setup.cfg`
- `.pre-commit-config.yaml`
- `pytest.ini`

Key style notes:

- `isort` line length is 79
- `yapf` is used for formatting
- `flake8` is enabled
- `codespell` is enabled
- `pytest` runs with `--xdoctest --xdoctest-style=auto`
- pre-commit also checks copyright, algo README consistency, YAML, EOF, line
  endings, and markdown formatting

Before submitting meaningful changes, run `pre-commit run --all-files` if the
environment supports it.

## Change Strategy

Prefer the smallest compatible change that matches OpenMMLab patterns.

Good default workflow:

1. Identify the config family and runtime path involved
2. Locate the registered module that actually implements the behavior
3. Change the implementation in `mmdet/` or `projects/` only where needed
4. Update config or docs if the public behavior changed
5. Add or update focused tests

## High-Risk Areas

Be careful when changing:

- `mmdet/registry.py`: affects object construction across the repo
- package `__init__.py` exports: affects registration/import side effects
- dataset transforms and samplers: they can break many config families
- evaluator outputs: they affect tooling, metrics, and downstream scripts
- default runtime config: broad blast radius
- train/test scripts: many docs and users depend on current CLI shape

## Projects Directory

`projects/` contains separate extensions such as:

- `CO-DETR`
- `Detic`
- `DiffusionDet`
- `EfficientDet`
- `ViTDet`
- `XDecoder`
- and other example or benchmark projects

Treat project code as semi-isolated unless the requested change is meant to be
shared across the main package and project extensions.

## Practical Guidance For Future Agents

- Read the target config before changing code
- Check whether the feature already exists in another detector family
- Reuse registry patterns already present in neighboring modules
- Keep CLI compatibility unless the task explicitly allows breaking changes
- Prefer focused test runs over full-suite runs during iteration
- Do not assume a change in `configs/` alone is enough; many changes also need
  doc or test updates
- Do not edit unrelated model-zoo configs unless the task requires it

## Notes On This File

This guide was generated after broad repository scanning and targeted reading
of the main docs, runtime entry points, config documentation, package
structure, tests, dependency files, and tooling configuration. It is intended
to accelerate safe navigation and modification of this codebase.
