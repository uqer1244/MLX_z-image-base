
# MLX z-image-base 🍎

An efficient **MLX implementation** of [Z-Image-Base](https://huggingface.co/Tongyi-MAI/Z-Image) optimized for Apple Silicon (M1/M2/M3/M4).

This repository allows you to run high-quality image generation locally on your Mac using **4-bit quantization**, significantly reducing memory usage while maintaining quality.

[![Hugging Face](https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-Model-ffc107?style=flat-square)](https://huggingface.co/uqer1244/MLX-z-image-Base)

## 📂 Project Structure

It is recommended to organize your folders as follows:

```text
MLX_z-image/
├── Z-Image-Base-MLX/              # MLX Weights (auto download on first run)
├── mlx_text_encoder.py            # MLX converted Text Encoder
├── mlx_z_image.py                 # MLX converted transformer
├── lora_utils.py                  # Apply lora (WIP)
├── run.py                         # Run Script
├── prompt.txt                     # prompt
└── mlx_pipeline.py                # mlx Pipeline
````
## 📊 Performance & Gallery

### Benchmarks
Inference tests were conducted on Apple Silicon devices using **native MLX** with **4-bit quantization**.

- **Resolution**: 512x512
- **Steps**: 40 (Base)

| Device     | RAM  | Total Time | Denoise Time | Time per Step |
|:-----------|:-----|:-----------|:-------------|:--------------|
| **M3 Pro** | 18GB | ~ 350 s    | 340 s        | 8.5 s/Step    |


### Gallary
Uncurated samples generated directly on a Mac using the 4-bit quantized model.

*"anime digital painting  She sat poised on a ledge of polished peach quartz, the very image of a classical statue brought to wild, impish life within the sunlit cave dwellings. Her Korean features were framed by a stunning ginger hime cut, its straight, . A wild assembly of leather straps and sheer, iridescent fabric served as her lingerie, barely covering her slim figure while perfectly accentuating her narrow waist, tight ass, and breasts. The natural sunlight filtering through the cave's opening bathed her in a warm, rosy glow, making her pale skin seem to glow from within. One hand rested flat on the quartz beside her, supporting her lean, while the other was raised to her mouth, a single finger resting thoughtfully on her lower lip as she watched the dust motes dance in the light."*

|               **MLX**               |
|:-----------------------------------:|
| <img src="img/res.png" width="512"> | 


#### Investigate and resolve visual artifacts (tiling/color issues) currently visible in some generations.


## Installation

### 1\. Clone the repository

```bash
git clone https://github.com/uqer1244/MLX_z-image-base.git
cd MLX_z-image-base
```

### 2\. Install dependencies

Ensure you have Python installed (Python 3.10+ recommended).

```bash
pip install -r requirements.txt
```

*(Note: `huggingface_hub` is required for downloading models)*

-----

## Quick Start

We have packaged everything (Transformer, Text Encoder, VAE, Tokenizer, Scheduler) into a single repository for easy usage.

### Option 1: Automatic Download & Run (Recommended)

Simply run the script. If the model is not found locally, it will automatically download the full 4-bit quantized package from Hugging Face.

```bash
python run.py 
```


> **Note:** The prompt is always loaded from `prompt.txt` to handle long/complex prompts easily.


### Options

| Argument           | Description       | Default                                   |
|:-------------------|:------------------|:------------------------------------------|
| `--width`          | Image Width       | `512`                                     |
| `--height`         | Image Height      | `512`                                     |
| `--steps`          | Inference Steps   | `30`                                      |
| `--seed`           | Random Seed       | `42`                                      |
| `--output`         | Output filename   | `res.png`                                 |
| `--N_prompt`       | Negative Prompt   | `low quality, bad anatomy, worst quality` |
| `--guidance_scale` | Guidance scale    | `3.0`                                     |
| `--cfg`            | cfg_normalization | `True`                                    |




```bash
python run.py \
  --width 512 \ 
  --height 512 \
  --steps 40 \
  --seed 42 \
  --output "res.png" \
  --N_prompt "<Negative Prompts>" \ 
  --guidance_scale 3.0 \
  --cfg True 
  ```

> **Note:** Width and Height resolutions are always able to devide by 8


-----

## Todo & Roadmap

We are actively working on making this implementation pure MLX and bug-free.

  - [ ] **Fix Artifacts**: Investigate and resolve visual artifacts (tiling/color issues) currently visible in some generations.
  - [ ] **Full MLX Pipeline**: Port the remaining PyTorch components (VAE, Text Encoder, Tokenizer, Scheduler) to native MLX to remove the `torch` and `diffusers` dependencies completely.
    - [x] Text Encoder - 4bit
    - [ ] Tokenizer - tokenizer is faster enough
    - [x] Scheduler
    - [x] Transformer - 4bit
    - [ ] VAE - I tried MLX converting for VAE, but pytorch version is more stable
  - [ ] **LoRA Support**: Add support for loading and applying LoRA adapters for style customization.
  - [ ] **ComfyUI Node**: Add custom node for ComfyUI GUI.
  - [ ] **IP over ThunderBolt (or RDMA on TB5) support** : Add support for multiple mac cluster.
  - [ ] **Z-Image-Edit, Base model support** : working on Base model

-----


## Acknowledgements

  - Original Model: [Tongyi-MAI/Z-Image](https://huggingface.co/Tongyi-MAI/Z-Image)
  - MLX Framework: [Apple Machine Learning Research](https://github.com/ml-explore/mlx)

## License

This project is a modification of [Tongyi-MAI/Z-Image](https://github.com/Tongyi-MAI/Z-Image) and is licensed under the **Apache License 2.0**.

  - **Original Code**: Copyright (c) Tongyi-MAI
  - **Modifications**: Ported to Apple MLX by uqer1244

<!-- end list -->

