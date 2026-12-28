from itertools import pairwise

import torch
from diffusers.utils import export_to_video
from lightx2v_train.model_zoo.wan.wan_t2v import WanT2VModel


def generate(args, recipe, weights, output):
    config = {
        "model": {
            "name": "wan_t2v",
            "pretrained_model_name_or_path": str(args.base),
            "running_dtype": "bf16",
            "transformer_param_dtype": "fp32",
            "vae_dtype": "fp32",
        },
        "inference": {"num_frames": recipe["frames"]},
        "scheduler": {"num_train_timesteps": 1000},
    }
    model = WanT2VModel(config)
    model.load_components(
        load_transformer=True, load_vae=True, load_condition_encoder=True
    )
    state = torch.load(weights, map_location="cpu", weights_only=True, mmap=True)
    model.denoiser_module().load_state_dict(state, strict=True)
    model.set_denoiser_eval()
    cond = model.encode_condition({"conditioning": {"prompt": args.prompt}})
    generator = torch.Generator(device=model.device).manual_seed(args.seed)
    grid = torch.tensor(recipe["sigmas"], device=model.device)
    latent = model.prepare_infer_latents(args.height, args.width, generator) * grid[0]
    for sigma, next_sigma in pairwise(grid):
        inputs = model.prepare_denoiser_input(latent, condition=cond)
        velocity = model.denoise(inputs, sigma.reshape(1), cond)
        latent = latent.float() + (next_sigma - sigma) * velocity.float()
    export_to_video(
        model.decode_latent(latent)[0],
        str(output),
        fps=recipe["fps"],
        macro_block_size=1,
    )
