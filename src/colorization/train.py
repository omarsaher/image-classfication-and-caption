"""Two-stage training of the colorizer (ported from notebooks/colorization-unet-gan.ipynb).

Stage 1 trains the U-Net with an L1 loss on the a, b channels and keeps the
epoch with the lowest validation L1 (``generator_l1.pt``). Stage 2 starts from
it and adds a PatchGAN: generator loss = GAN + lambda_l1 * L1. Its last epoch
is kept (``generator_gan.pt``); ``stage2.epochs=0`` skips it.
"""
import json
import math
import time
from collections import defaultdict
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

from src.colorization.color import AB_SCALE
from src.colorization.data import ColorizationPairs, download, make_loader, prepare, split_files
from src.colorization.metrics import autocast, evaluate, generator_fn, no_color, to_rgb
from src.colorization.model import PatchDiscriminator, UNetColorizer
from src.tracking.logger import build_logger
from src.utils.config import save_config
from src.utils.seed import get_device, set_seed
from src.visualization.colorization import plot_colorization_curves, plot_colorization_grid


def check_finite(values):
    if not all(math.isfinite(v) for v in values.values()):
        raise RuntimeError(f"loss is not a number: {values}. Lower the learning rate.")


class ColorizationTrainer:
    def __init__(self, cfg, train_set, val_set, output_dir, logger, device):
        self.cfg = cfg
        self.output_dir = Path(output_dir)
        self.logger = logger
        self.device = device
        self.use_amp = cfg["train"].get("amp", True) and device.type == "cuda"
        self.max_batches = cfg["train"].get("max_batches")
        self.train_loader = make_loader(train_set, cfg, True, device)
        self.val_loader = make_loader(val_set, cfg, False, device)
        if not len(self.train_loader):
            raise ValueError("train.batch_size is larger than the training split")
        # the same few validation photos in every progress picture
        self.fixed_val = torch.stack([val_set[i] for i in range(min(6, len(val_set)))])
        self.baseline = self._evaluate(no_color)

    def _evaluate(self, predict_ab):
        scores = evaluate(predict_ab, self.val_loader, self.device, use_amp=self.use_amp, max_batches=self.max_batches)
        scores.pop("psnr_per_image")
        return scores

    def _batches(self):
        for k, batch in enumerate(self.train_loader):
            if self.max_batches and k >= self.max_batches:
                break
            yield batch

    def _scaler(self):
        return torch.amp.GradScaler(self.device.type, enabled=self.use_amp)

    def _save(self, generator, name, epoch, val):
        path = self.output_dir / name
        temp = path.with_name(path.name + ".tmp")
        torch.save({"generator": generator.state_dict(), "encoder": self.cfg["model"]["encoder"],
                    "image_size": self.cfg["data"]["image_size"], "ab_scale": AB_SCALE, "epoch": epoch,
                    "val": val, "config": self.cfg}, temp)
        temp.replace(path)

    @torch.no_grad()
    def _save_progress(self, generator, stage, epoch, epochs):
        """A picture of the fixed validation photos at epoch 1, the last epoch and every quarter."""
        step = max(1, epochs // 4)
        if epoch not in {1, epochs} and epoch % step:
            return
        generator.eval()
        batch = prepare(self.fixed_val, self.device)
        with autocast(self.device, self.use_amp):
            pred = generator(batch["net_in"], batch["L_norm"])
        path = plot_colorization_grid(
            [("input", batch["gray"]), ("prediction", to_rgb(batch, pred)), ("real", batch["rgb"])],
            self.output_dir / "progress" / f"stage{stage}_epoch{epoch:03d}.png", f"Stage {stage}, epoch {epoch}")

    def _finish_stage(self, history, stage):
        with open(self.output_dir / f"stage{stage}_history.json", "w", encoding="utf-8") as f:
            json.dump(history, f, indent=1)
        plot_colorization_curves(history, self.output_dir / f"stage{stage}_curves.png", self.baseline, stage)

    def log_figures(self):
        """Sent to the tracker only after training: an image logged in between advances the step of W&B."""
        for path in sorted(self.output_dir.glob("stage*_curves.png")):
            self.logger.log_image(path.stem, path)
        pictures = sorted((self.output_dir / "progress").glob("stage*.png"))
        if pictures:
            self.logger.log_image("progress", pictures[-1])

    def stage1(self):
        """U-Net with L1. AdamW, linear warm-up, then cosine decay."""
        s = self.cfg["stage1"]
        epochs = s["epochs"]
        generator = UNetColorizer(self.cfg["model"]["encoder"], self.cfg["model"]["pretrained"]).to(self.device)
        optimizer = torch.optim.AdamW(
            [{"params": generator.encoder_parameters(), "lr": s["encoder_lr"]},
             {"params": generator.decoder_parameters(), "lr": s["decoder_lr"]}], weight_decay=s["weight_decay"])
        steps = len(self.train_loader)
        if self.max_batches:
            steps = min(steps, self.max_batches)
        total = max(1, epochs * steps)
        warmup = min(total, max(1, s["warmup_epochs"] * steps))

        def factor(step):
            if step < warmup:
                return (step + 1) / warmup
            return max(0.01, 0.5 * (1 + math.cos(math.pi * (step - warmup) / max(1, total - warmup))))

        scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, factor)
        scaler = self._scaler()
        history, best = [], float("inf")

        for epoch in range(1, epochs + 1):
            generator.train()
            start, total_loss, n = time.time(), 0.0, 0
            for raw in self._batches():
                batch = prepare(raw, self.device)
                with autocast(self.device, self.use_amp):
                    pred = generator(batch["net_in"], batch["L_norm"])
                loss = F.l1_loss(pred.float(), batch["ab"])
                check_finite({"l1": loss.item()})
                optimizer.zero_grad(set_to_none=True)
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
                scheduler.step()
                total_loss += loss.item()
                n += 1
            generator.eval()
            val = self._evaluate(generator_fn(generator))
            row = {"epoch": epoch, "train_l1": total_loss / n, **{f"val_{k}": v for k, v in val.items()},
                   "lr_decoder": optimizer.param_groups[1]["lr"], "epoch_time_sec": time.time() - start}
            history.append(row)
            self.logger.log_metrics({f"s1_{k}": v for k, v in row.items() if k != "epoch"}, step=epoch)
            is_best = val["ab_l1"] < best
            if is_best:
                best = val["ab_l1"]
                self._save(generator, "generator_l1.pt", epoch, val)
            self._save_progress(generator, 1, epoch, epochs)
            print(f"stage 1 epoch {epoch:3d} | train L1 {row['train_l1']:.4f} | val L1 {val['ab_l1']:.4f} | "
                  f"PSNR {val['psnr']:.2f} | colorfulness {val['colorfulness']:.1f} "
                  f"(real {val['colorfulness_real']:.1f}) | {row['epoch_time_sec']:.0f} s {'*' if is_best else ''}",
                  flush=True)
        self._finish_stage(history, 1)
        return best

    def stage2(self):
        """GAN fine-tuning from the best stage 1 weights. Adam, constant then linearly decaying rate."""
        s = self.cfg["stage2"]
        epochs = s["epochs"]
        start_from = torch.load(self.output_dir / "generator_l1.pt", map_location="cpu", weights_only=True)
        generator = UNetColorizer(self.cfg["model"]["encoder"]).to(self.device)
        generator.load_state_dict(start_from["generator"])
        discriminator = PatchDiscriminator().to(self.device)
        opt_g = torch.optim.Adam([{"params": generator.encoder_parameters(), "lr": s["encoder_lr"]},
                                  {"params": generator.decoder_parameters(), "lr": s["decoder_lr"]}],
                                 betas=(0.5, 0.999))
        opt_d = torch.optim.Adam(discriminator.parameters(), lr=s["d_lr"], betas=(0.5, 0.999))
        half = epochs // 2
        factor = lambda e: 1.0 if e < half else max(0.0, 1 - (e - half + 1) / (epochs - half + 1))
        schedulers = [torch.optim.lr_scheduler.LambdaLR(o, factor) for o in (opt_g, opt_d)]
        scaler_g, scaler_d = self._scaler(), self._scaler()
        bce = nn.BCEWithLogitsLoss()
        history = []

        for epoch in range(1, epochs + 1):
            generator.train()
            discriminator.train()
            start, sums, n = time.time(), defaultdict(float), 0
            for raw in self._batches():
                batch = prepare(raw, self.device)
                real = torch.cat([batch["L_norm"], batch["ab"]], dim=1)
                with autocast(self.device, self.use_amp):
                    fake_ab = generator(batch["net_in"], batch["L_norm"]).float()
                fake = torch.cat([batch["L_norm"], fake_ab], dim=1)

                # 1. Discriminator: real -> real_label, fake -> 0
                discriminator.requires_grad_(True)
                with autocast(self.device, self.use_amp):
                    d_real, d_fake = discriminator(real), discriminator(fake.detach())
                    loss_d = 0.5 * (bce(d_real, torch.full_like(d_real, s["real_label"]))
                                    + bce(d_fake, torch.zeros_like(d_fake)))
                opt_d.zero_grad(set_to_none=True)
                scaler_d.scale(loss_d).backward()
                scaler_d.step(opt_d)
                scaler_d.update()

                # 2. Generator: fool the (frozen) discriminator and stay close to the true colors
                discriminator.requires_grad_(False)
                with autocast(self.device, self.use_amp):
                    d_fake_for_g = discriminator(fake)
                    loss_gan = bce(d_fake_for_g, torch.ones_like(d_fake_for_g))
                loss_l1 = F.l1_loss(fake_ab, batch["ab"])
                opt_g.zero_grad(set_to_none=True)
                scaler_g.scale(loss_gan + s["lambda_l1"] * loss_l1).backward()
                scaler_g.step(opt_g)
                scaler_g.update()

                out = {"d_loss": loss_d.item(), "g_gan": loss_gan.item(), "g_l1": loss_l1.item(),
                       "d_real_prob": torch.sigmoid(d_real.float()).mean().item(),
                       "d_fake_prob": torch.sigmoid(d_fake.float()).mean().item()}
                check_finite(out)
                for name, value in out.items():
                    sums[name] += value
                n += 1
            for scheduler in schedulers:
                scheduler.step()
            generator.eval()
            val = self._evaluate(generator_fn(generator))
            row = {"epoch": epoch, **{name: total / n for name, total in sums.items()},
                   **{f"val_{k}": v for k, v in val.items()}, "epoch_time_sec": time.time() - start}
            history.append(row)
            self.logger.log_metrics({f"s2_{k}": v for k, v in row.items() if k != "epoch"},
                                    step=self.cfg["stage1"]["epochs"] + epoch)
            self._save(generator, "generator_gan.pt", epoch, val)
            self._save_progress(generator, 2, epoch, epochs)
            print(f"stage 2 epoch {epoch:3d} | D {row['d_loss']:.3f} D(real) {row['d_real_prob']:.2f} "
                  f"D(fake) {row['d_fake_prob']:.2f} | G gan {row['g_gan']:.3f} G L1 {row['g_l1']:.4f} | "
                  f"val L1 {val['ab_l1']:.4f} PSNR {val['psnr']:.2f} | colorfulness {val['colorfulness']:.1f} "
                  f"(real {val['colorfulness_real']:.1f}) | {row['epoch_time_sec']:.0f} s", flush=True)
        self._finish_stage(history, 2)


def train_colorizer(cfg, job_type="train"):
    if cfg["stage1"]["epochs"] < 1:
        raise ValueError("stage1.epochs must be at least 1")
    set_seed(cfg["experiment"]["seed"])
    device = get_device()
    torch.backends.cudnn.benchmark = True       # the input size never changes
    run_name = cfg["experiment"]["name"]
    output_dir = Path(cfg["experiment"]["output_dir"]) / run_name
    save_config(cfg, output_dir / "config.yaml")

    download(cfg["data"])
    files = split_files(cfg["data"], cfg["experiment"]["seed"])
    with open(output_dir / "split.json", "w", encoding="utf-8") as f:
        json.dump({part: [p.stem for p in paths] for part, paths in files.items()}, f)
    train_set = ColorizationPairs(files["train"], cfg["data"], augment=True)
    val_set = ColorizationPairs(files["val"], cfg["data"])
    print(f"Run '{run_name}' on {device} | {len(train_set)} train / {len(val_set)} val photos "
          f"({train_set.dropped + val_set.dropped} black and white ones dropped)")

    logger = build_logger(cfg, run_name, job_type=job_type)
    try:
        trainer = ColorizationTrainer(cfg, train_set, val_set, output_dir, logger, device)
        print("validation, gray photo left as it is:",
              {k: round(v, 3) for k, v in trainer.baseline.items()})
        best_l1 = trainer.stage1()
        logger.log_summary({"stage1_best_val_ab_l1": best_l1})
        if cfg["stage2"]["epochs"]:
            trainer.stage2()
        trainer.log_figures()
        name = "generator_gan.pt" if cfg["stage2"]["epochs"] else "generator_l1.pt"
        logger.log_checkpoint(str(output_dir / name), f"{run_name}-generator")
    finally:
        logger.finish()
    print(f"Saved {output_dir / name}")
    return output_dir
