### Model Environment Setup (with Flash Attention 2) - Windows

Simple Oveview: CUDA, Python, Pytorch version needs to be compatible with each other to install Flash Attention 2.

## What is attention?
- Attention is a key part of transformer models like GPT, BERT, and LLaMA.
- Attention mechanism lets a model to focus on the important part of the input (our prompt) when making a prediction.

## What is Flash Attention 2?
- Optimized attention mechanism designed for deep learning models.
- Makes compute process faster and more memory-efficient.

## Why Flash Attention 2 is important?
- Makes it possible to run on consumer-level GPU.
- Faster inference time.
- Allowed mixed precision training/inference, further saves memory.

## Summary: Flash Attention 2 = diet version of attention so GPU can consume model without overloading

-----------------------------------

## Prerequisites: CUDA 12.1, Python 3.12, Pytorch 2.5.1

# Steps
1. Create `venv` with Python 3.12 and activate it. NOTE: `.venv` must be activate at all times

```
python -m venv .venv
```

2. Install pip packages from requirements.txt

```
pip install -r requirements.txt
```

3. Verify the installed torch version (should be torch==2.5.1)

4. Verify CUDA version

```
nvcc --version
```
5. Install Flash Attention 2 (go to https://github.com/Wisdawn/flash-attention-windows/releases/tag/v2.7.4.post1_py312_cu121_torch251 to download the whl file)

```
pip install <path_to_downloaded_wheel_file.whl> --no-build-isolation --no-deps
```

6. Go to src folder, then run `verify_flash_attention.py`

```
python verify_flash_attention.py
```

7. If step 5 success, then run `qwen_pytorch.py`. You should get a response from the Qwen3 model

Happy prompting!