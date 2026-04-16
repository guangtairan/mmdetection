# ENV_SETUP_COMMANDS.md

This document summarizes the environment setup workflow that worked for this
repository on Windows, and gives reusable prompt templates you can use to ask
the agent to repeat the setup in future sessions.

## Goal

Set up a usable `conda` environment for this `mmdetection` repository on
Windows, with GPU support that is compatible with RTX 3050 Ti and RTX 4090.

## Final Working Environment

The environment that was verified successfully is:

- Environment name: `mmdetection`
- Python: `3.8`
- CUDA runtime used by PyTorch: `11.8`
- PyTorch: `2.1.0+cu118`
- torchvision: `0.16.0+cu118`
- torchaudio: `2.1.0+cu118`
- MMCV: `2.1.0`
- MMEngine: `0.10.7`
- MMDetection: editable install from current repo

Verified imports:

- `torch`
- `mmcv`
- `mmengine`
- `mmdet`
- `mmcv._ext`

Verified GPU state on this machine:

- `torch.cuda.is_available() == True`

## What Actually Worked

The successful path was not a fresh clean install from scratch.

What worked:

1. Found that an existing local conda env named `openmmlab` was already valid.
2. Verified it had a working Windows build of:
   - `torch 2.1.0+cu118`
   - `mmcv 2.1.0`
   - `mmengine 0.10.7`
   - working `mmcv._ext`
3. Removed the half-finished `mmdetection` env.
4. Cloned `openmmlab` into a new env named `mmdetection`.
5. Installed the current repository into that cloned env with `pip install -e .`.

This was chosen because it was faster and more reliable than forcing a fresh
Windows `mmcv` build.

## Why The First Attempt Failed

The initial attempt used:

- `conda create -n mmdetection python=3.10`
- pip install of `torch 2.4.1 + cu118`
- attempt to install `mmcv` and `mmengine`

That path failed because:

- `conda` package resolution/downloads were slow
- `conda run` had local temporary file locking issues on this machine
- `mmcv` fell back to source build
- Windows source build was blocked by missing MSVC `cl.exe` in PATH

## Reusable Prompt Commands

Use one of the following prompts next time.

### 1. Best Practical Prompt

If you want the agent to repeat the exact successful strategy:

```text
Set up a conda environment for the current mmdetection repository.
The environment name must be mmdetection.
Prefer reusing the existing local openmmlab environment:
1. First check whether torch, mmcv, mmengine, and mmdet work in openmmlab
2. If openmmlab is usable, remove any half-finished mmdetection environment
3. Clone openmmlab into a new environment named mmdetection
4. In the new environment, run pip install -e . for the current repository
5. Finally verify torch, mmcv, mmengine, mmdet, mmcv._ext, and torch.cuda.is_available()
The result must be compatible with RTX 4090 and RTX 3050 Ti, and print the final versions
```

### 2. Strict Fresh Install Prompt

If you want to try a fresh install first:

```text
Create a fresh conda environment named mmdetection for the current mmdetection repository.
Prefer Python 3.8 + PyTorch 2.1.0 cu118 + MMCV 2.1.0 + MMEngine 0.10.7.
If mmcv installation fails on Windows, automatically switch to the fallback plan:
reuse the local openmmlab environment and clone it into mmdetection.
Finally verify torch, mmcv, mmengine, mmdet, mmcv._ext, and CUDA availability.
```

### 3. Minimal Fast Prompt

If you want the shortest version:

```text
Use the last successful setup plan:
clone openmmlab into mmdetection,
run pip install -e . in the current repository,
then verify GPU availability and mmcv._ext.
```

## Concrete Command Sequence That Was Used

These are the important commands from the successful path:

```powershell
conda env list

D:\software\Anaconda3\envs\openmmlab\python.exe -c "import mmcv, mmengine, torch; print(mmcv.__version__); print(mmengine.__version__); print(torch.__version__)"

D:\software\Anaconda3\envs\openmmlab\python.exe -c "import importlib.util; print(importlib.util.find_spec('mmcv._ext'))"

conda env remove -n mmdetection -y

conda create -n mmdetection --clone openmmlab -y

D:\software\Anaconda3\envs\mmdetection\python.exe -m pip install -v -e .

D:\software\Anaconda3\envs\mmdetection\python.exe -c "import torch, mmcv, mmengine, mmdet; print('torch', torch.__version__); print('cuda', torch.version.cuda); print('cuda_available', torch.cuda.is_available()); print('mmcv', mmcv.__version__); print('mmengine', mmengine.__version__); print('mmdet', mmdet.__version__)"

D:\software\Anaconda3\envs\mmdetection\python.exe -c "import importlib.util; print(importlib.util.find_spec('mmcv._ext'))"
```

## Decision Rules For Future Runs

When repeating this setup on Windows, the agent should prefer:

1. Check whether a working `openmmlab` env already exists.
2. If yes, clone it.
3. Only do a fresh install if there is no usable existing env.
4. If a fresh install is attempted, prefer:
   - Python `3.8`
   - PyTorch `2.1.0+cu118`
   - torchvision `0.16.0+cu118`
   - torchaudio `2.1.0+cu118`
   - MMCV `2.1.0`
   - MMEngine `0.10.7`
5. If `mmcv` falls back to source build on Windows, immediately check:
   - `nvcc --version`
   - whether `cl.exe` is available
6. If MSVC is missing or wheel installation is easier, stop trying to build and
   switch to the clone strategy.

## Validation Checklist

After setup, always verify:

- `python --version`
- `import torch`
- `import mmcv`
- `import mmengine`
- `import mmdet`
- `importlib.util.find_spec('mmcv._ext')`
- `torch.cuda.is_available()`
- `torch.cuda.get_device_name(0)` if CUDA is available

## Related Files

- `environment.yml`: minimal reproducible environment file for this repo
- `AGENT.md`: repository navigation and collaboration guide
