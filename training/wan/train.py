"""Wan2.1 PDMD. Keep the LightX2V optimizer, checkpoints and preview pipeline."""

import argparse
import json
import math
import random
from pathlib import Path

import numpy as np
import torch
from lightx2v_train.data import build_data, build_sample_processor
from lightx2v_train.model_zoo import build_model
from lightx2v_train.model_zoo.wan.wan_t2v import WanT2VModel
from lightx2v_train.runtime import (
    cleanup_distributed,
    init_distributed,
    setup_logger,
)
from lightx2v_train.runtime.precision import configure_precision
from lightx2v_train.schedulers.flow_matching import RectifiedFlowMatchingScheduler
from lightx2v_train.trainers.dmd.trainer import DmdTrainer
from prompt_cache import install as install_prompt_cache


def expand(time, latent):
    return time.reshape(-1, *([1] * (latent.ndim - 1)))


def random_time(batch, device):
    u = torch.rand(batch, device=device).double()
    return (5 * u / (1 + 4 * u)).float()


def projected_loss(student, fake, teacher):
    with torch.no_grad():
        x, f, y = (v.detach().double() for v in (student, fake, teacher))
        dims = tuple(range(1, x.ndim))
        delta, residual = f - y, f - x
        scale = (delta * residual).sum(dims, keepdim=True) / (
            residual.square().sum(dims, keepdim=True) + 1e-8
        )
        projected = delta - scale * residual
        target = x - projected / (x - y).abs().mean(dims, keepdim=True).clamp_min(1e-5)
    return (student.double() - target).square().flatten(1).sum(1).mean()


def fake_loss(velocity, target, sigma):
    t = expand(sigma, velocity).double()
    error = (velocity.double() - target.double()).square()
    return (error * (t.square() + (1 - t).square())).flatten(1).sum(1).mean()


def seed_training(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


class WanPDMD(DmdTrainer):
    def _resolve_resume(self):
        checkpoint, iteration = super()._resolve_resume()
        if checkpoint:
            for name in ("model_state.pt", "fake_model/model_state.pt", "training_state.pt"):
                if not (Path(checkpoint) / name).is_file():
                    raise FileNotFoundError(Path(checkpoint) / name)
        self.updates = {"student": iteration, "fake": iteration * self.fake_update_ratio}
        return checkpoint, iteration

    def setup(self, resume_ckpt_path=None):
        super().setup(resume_ckpt_path=resume_ckpt_path)
        if resume_ckpt_path:
            for role, optimizer in (("student", self.optimizer), ("fake", self.fake_optimizer)):
                steps = {int(state["step"]) for state in optimizer.state.values() if "step" in state}
                if steps != {self.updates[role]}:
                    raise RuntimeError(f"Unexpected {role} Adam steps at resume: {steps}")
        # Keep initialization from consuming the training RNG stream.
        seed_training(self.config["seed"])

    def _train_one_stage(self, samples, stage, grad_accum_iters):
        self.rollout_steps = 1 + self.updates[stage] % 4
        result = super()._train_one_stage(samples, stage, grad_accum_iters)
        self.updates[stage] += 1
        return result

    def run_inference(self, current_iter):
        with torch.random.fork_rng(devices=[torch.cuda.current_device()]):
            return super().run_inference(current_iter)

    def forward_loss(self, latent_shape, conditions, stage, initial_noise=None):
        condition, negative = conditions
        for model in (self.student, self.fake, self.teacher):
            model.set_training(False)
        x = (
            initial_noise
            if initial_noise is not None
            else self.sample_initial_latents(latent_shape)
        )
        times = [torch.ones(x.shape[0], device=x.device)]
        for _ in range(self.rollout_steps - 1):
            times.append(torch.minimum(times[-1], random_time(x.shape[0], x.device)))
        for i, time in enumerate(times):
            last = i == len(times) - 1
            with torch.set_grad_enabled(stage == "student" and last):
                velocity = self._predict_velocity(self.student, x, time, condition)
                clean = x - expand(time, x) * velocity
            if not last:
                t = expand(times[i + 1], x)
                x = (1 - t) * clean.detach() + t * torch.randn_like(clean)

        sigma = random_time(x.shape[0], x.device)
        t = expand(sigma, x)
        noise = torch.randn_like(clean)
        noisy = (1 - t) * clean.detach() + t * noise
        if stage == "fake":
            velocity = self._predict_velocity(self.fake, noisy, sigma, condition)
            loss = fake_loss(velocity, noise - clean.detach(), sigma)
        else:
            with torch.no_grad():
                vf = self._predict_velocity(self.fake, noisy, sigma, condition)
                vt = self.teacher.predict_guided_velocity(
                    noisy,
                    sigma,
                    condition,
                    negative,
                    self.guidance_scale,
                    self.cfg_norm,
                )
            loss = projected_loss(clean, noisy - t * vf, noisy - t * vt)
        if not torch.isfinite(loss):
            raise FloatingPointError(f"Nonfinite {stage} loss")
        return {"loss": loss, "dmd": loss.detach()} if stage == "student" else loss


def install_preview_grid(grid):
    make_grid = RectifiedFlowMatchingScheduler.build_inference_sigmas
    prepare = WanT2VModel.prepare_infer_latents

    def sigmas(self, num_inference_steps, sigmas=None, latent_hw=None):
        if num_inference_steps == 4 and sigmas is None:
            sigmas = grid
        return make_grid(self, num_inference_steps, sigmas=sigmas, latent_hw=latent_hw)

    def latents(self, *args, **kwargs):
        x = prepare(self, *args, **kwargs)
        return (
            x * grid[0] if self.config["inference"]["num_inference_steps"] == 4 else x
        )

    RectifiedFlowMatchingScheduler.build_inference_sigmas = sigmas
    WanT2VModel.prepare_infer_latents = latents


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    path = Path(parser.parse_args().config).resolve()
    config = json.loads(path.read_text())
    config["config_path"] = str(path)
    seed_training(config["seed"])
    if config["training"].get("max_grad_norm") is None:
        config["training"]["max_grad_norm"] = math.inf
    install_prompt_cache(config)
    install_preview_grid(config["student_sigmas"])
    configure_precision(config)
    init_distributed(config)
    try:
        setup_logger(config)
        processor = build_sample_processor(config)
        train, val = [
            build_data(config, train_or_val=k, sample_processor=processor)
            for k in ("train", "val")
        ]
        model = build_model(config)
        model.load_components(
            load_transformer=True, load_vae=True, load_condition_encoder=True
        )
        trainer = WanPDMD(config)
        trainer.set_model(model)
        trainer.set_data(train, val)
        trainer.train()
        end = trainer.updates["student"]
        checkpoint = Path(trainer.output_train_dir) / f"checkpoint-{end:09d}"
        if not (checkpoint / "training_state.pt").is_file():
            trainer.save_checkpoint(end, trainer.save_total_limit)
    finally:
        cleanup_distributed()


if __name__ == "__main__":
    main()
