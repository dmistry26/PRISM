"""Fine-tune the Stable Diffusion Inpainting UNet on the clean regions of SynthScars.

Example:
    python scripts/train.py --config configs/prism.yaml --data SynthScars
"""

import argparse
import json
from pathlib import Path

import torch
import torch.nn.functional as F
from accelerate import Accelerator
from accelerate.utils import set_seed
from diffusers import AutoencoderKL, DDIMScheduler, UNet2DConditionModel
from diffusers.optimization import get_cosine_schedule_with_warmup
from diffusers.training_utils import EMAModel
from torch.utils.data import DataLoader, random_split
from tqdm import tqdm
from transformers import CLIPTextModel, CLIPTokenizer

from prism.config import TrainConfig
from prism.data import CleanRegionDataset, load_records
from prism.losses import load_lpips, masked_diffusion_loss, masked_lpips, predict_x0


class Trainer:
    def __init__(self, config, data_root, output_dir, use_wandb=False):
        self.cfg = cfg = config
        self.output_dir = Path(output_dir) / cfg.name
        self.accelerator = Accelerator(
            mixed_precision=cfg.mixed_precision,
            gradient_accumulation_steps=cfg.grad_accum,
            log_with="wandb" if use_wandb else None,
        )
        if use_wandb:
            self.accelerator.init_trackers(
                "prism", config=cfg.to_dict(), init_kwargs={"wandb": {"name": cfg.name}})
        self.device = self.accelerator.device
        self.dtype = {"bf16": torch.bfloat16, "fp16": torch.float16}.get(
            cfg.mixed_precision, torch.float32)

        self._load_models()
        train_loader, val_loader = self._build_loaders(data_root)

        optimizer = torch.optim.AdamW(self.unet.parameters(), lr=cfg.lr)
        lr_scheduler = get_cosine_schedule_with_warmup(
            optimizer, num_warmup_steps=cfg.warmup_steps,
            num_training_steps=len(train_loader) * cfg.epochs)
        self.ema = EMAModel(self.unet.parameters(), model_cls=UNet2DConditionModel,
                            model_config=self.unet.config)
        (self.unet, self.optimizer, self.train_loader, self.val_loader,
         self.lr_scheduler) = self.accelerator.prepare(
            self.unet, optimizer, train_loader, val_loader, lr_scheduler)
        self.ema.to(self.device)
        self.step = 0

    def _load_models(self):
        model = self.cfg.model
        self.tokenizer = CLIPTokenizer.from_pretrained(model, subfolder="tokenizer")
        self.noise_scheduler = DDIMScheduler.from_pretrained(model, subfolder="scheduler")
        self.unet = UNet2DConditionModel.from_pretrained(model, subfolder="unet")
        self.unet.enable_gradient_checkpointing()
        self.vae = AutoencoderKL.from_pretrained(model, subfolder="vae")
        self.text_encoder = CLIPTextModel.from_pretrained(model, subfolder="text_encoder")
        for frozen in (self.vae, self.text_encoder):
            frozen.requires_grad_(False)
            frozen.to(self.device, dtype=self.dtype)
        use_lpips = self.cfg.lambda_lpips > 0
        self.lpips = load_lpips(self.cfg.lpips_spatial).to(self.device) if use_lpips else None

    def _build_loaders(self, data_root):
        cfg = self.cfg
        dataset = CleanRegionDataset(load_records(data_root, "train"), cfg, self.tokenizer)
        n_val = max(1, int(cfg.val_fraction * len(dataset)))
        train_set, val_set = random_split(
            dataset, [len(dataset) - n_val, n_val],
            generator=torch.Generator().manual_seed(cfg.seed))
        self.accelerator.print(f"Training images: {len(train_set)}, validation images: {n_val}")
        shared = dict(batch_size=cfg.batch_size, num_workers=cfg.num_workers,
                      pin_memory=torch.cuda.is_available())
        generator = torch.Generator().manual_seed(cfg.seed)
        return (DataLoader(train_set, shuffle=True, generator=generator, **shared),
                DataLoader(val_set, shuffle=False, **shared))

    @torch.no_grad()
    def _encode(self, images):
        latents = self.vae.encode(images.to(self.device, self.dtype)).latent_dist.sample()
        return latents * self.vae.config.scaling_factor

    def _loss(self, batch, with_lpips):
        """Return the total loss and its parts for one batch."""
        cfg = self.cfg
        latents = self._encode(batch["pixel_values"])
        context = self._encode(batch["context"])
        with torch.no_grad():
            text = self.text_encoder(batch["prompt_ids"])[0]

        noise = torch.randn_like(latents)
        timesteps = torch.randint(
            cfg.timestep_min, cfg.timestep_max, (len(latents),), device=self.device)
        noisy = self.noise_scheduler.add_noise(latents, noise, timesteps)
        mask = F.interpolate(batch["training_mask"].float(), size=latents.shape[-2:], mode="nearest")

        # The inpainting UNet takes 9 channels: noisy latents (4), mask (1), context (4).
        unet_input = torch.cat([noisy, mask, context], dim=1)
        noise_pred = self.unet(unet_input, timesteps, encoder_hidden_states=text).sample

        diffusion = masked_diffusion_loss(noise_pred, noise, mask)
        perceptual = torch.zeros((), device=self.device)
        if with_lpips and self.lpips is not None:
            alphas = self.noise_scheduler.alphas_cumprod.to(self.device)[timesteps].view(-1, 1, 1, 1)
            x0 = predict_x0(noisy, noise_pred, alphas).to(self.dtype)
            decoded = self.vae.decode(x0 / self.vae.config.scaling_factor).sample.float()
            perceptual = masked_lpips(self.lpips, decoded, batch["pixel_values"].float(), mask)
        return diffusion + cfg.lambda_lpips * perceptual, diffusion, perceptual

    @torch.no_grad()
    def validate(self):
        self.unet.eval()
        losses = [self.accelerator.gather(self._loss(batch, with_lpips=True)[0]).mean().item()
                  for batch in self.val_loader]
        return sum(losses) / len(losses)

    def train_epoch(self, epoch):
        self.unet.train()
        bar = tqdm(self.train_loader, desc=f"Epoch {epoch}/{self.cfg.epochs}",
                   disable=not self.accelerator.is_main_process)
        for batch in bar:
            with self.accelerator.accumulate(self.unet):
                # LPIPS needs a VAE decode, so it only runs on every few optimizer steps.
                loss, diffusion, perceptual = self._loss(
                    batch, with_lpips=self.step % self.cfg.lpips_every == 0)
                self.accelerator.backward(loss)
                if not torch.isfinite(loss):
                    self.accelerator.print(f"Skipping non-finite loss at step {self.step}")
                    self.optimizer.zero_grad()
                    continue
                if self.accelerator.sync_gradients:
                    self.accelerator.clip_grad_norm_(self.unet.parameters(), self.cfg.max_grad_norm)
                self.optimizer.step()
                self.lr_scheduler.step()
                self.optimizer.zero_grad()

            if self.accelerator.sync_gradients:
                self.ema.step(self.unet.parameters())
                self.step += 1
                self.accelerator.log({
                    "train/loss": loss.item(), "train/diffusion": diffusion.item(),
                    "train/lpips": perceptual.item(), "train/lr": self.lr_scheduler.get_last_lr()[0],
                }, step=self.step)
            bar.set_postfix(loss=f"{loss.item():.4f}")

    def save(self, tag):
        self.accelerator.wait_for_everyone()
        if self.accelerator.is_main_process:
            self.accelerator.unwrap_model(self.unet).save_pretrained(self.output_dir / tag)

    def fit(self):
        best = float("inf")
        for epoch in range(1, self.cfg.epochs + 1):
            self.train_epoch(epoch)
            val_loss = self.validate()
            self.accelerator.log({"val/loss": val_loss, "epoch": epoch}, step=self.step)
            self.accelerator.print(f"Epoch {epoch}: validation loss {val_loss:.4f}")
            if val_loss < best:
                best = val_loss
                self.save("best")
            if epoch % self.cfg.save_every == 0:
                self.save(f"epoch_{epoch}")

        self.ema.copy_to(self.unet.parameters())
        self.save("ema")
        if self.accelerator.is_main_process:
            summary = {"best_val_loss": best, "config": self.cfg.to_dict()}
            (self.output_dir / "summary.json").write_text(json.dumps(summary, indent=2))
        self.accelerator.end_training()


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", required=True, help="YAML file from configs/")
    parser.add_argument("--data", default="SynthScars", help="SynthScars root folder")
    parser.add_argument("--output", default="checkpoints", help="where checkpoints are written")
    parser.add_argument("--wandb", action="store_true", help="log to Weights & Biases")
    args = parser.parse_args()

    config = TrainConfig.from_yaml(args.config)
    set_seed(config.seed)
    Trainer(config, args.data, args.output, args.wandb).fit()


if __name__ == "__main__":
    main()
