import argparse
import os
from mlx_pipeline import ZImagePipeline


def main():
    parser = argparse.ArgumentParser(description="Run Z-Image MLX Pipeline")
    parser.add_argument("--output", type=str, default="res.png")
    parser.add_argument("--steps", type=int, default=30)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--height", type=int, default=512)
    parser.add_argument("--width", type=int, default=512)
    parser.add_argument("--N_prompt", type=str, default="low quality, bad anatomy, worst quality")
    parser.add_argument("--guidance_scale", type=float, default=3.0)
    parser.add_argument("--cfg", type=bool, default=True)
    args = parser.parse_args()

    prompt_file = "prompt.txt"
    if not os.path.exists(prompt_file):
        print(f"Error: {prompt_file} not found.")
        return

    with open(prompt_file, "r", encoding="utf-8") as f:
        prompt = f.read().replace("\n", " ").strip()

    pipeline = ZImagePipeline()

    image = pipeline.generate(
        prompt=prompt,
        width=args.width,
        height=args.height,
        seed=args.seed,
        lora_path = "",
        lora_scale = 1.0,
        negative_prompt=args.N_prompt,
        steps=args.steps,
        guidance_scale=args.guidance_scale,
        cfg_normalization=args.cfg,
    )

    image.save(args.output)
    print(f"Image saved to {args.output}")


if __name__ == "__main__":
    main()
