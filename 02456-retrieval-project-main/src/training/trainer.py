import json
import math
import os
import time

import torch
from torch.optim import AdamW
from torch.optim.lr_scheduler import LambdaLR

from src.training.loss import DPRLoss

# retriever.scale may be a number, or "inv_sqrt_d" for 1/sqrt(emb_dim). null = default of 1.0
def resolve_scale(value, emb_dim: int) -> float:
    if value is None:
        return 1.0
    if isinstance(value, str) and value.strip().lower() in ("inv_sqrt_d", "1/sqrt(d)"):
        return 1.0 / math.sqrt(emb_dim)
    return float(value)

# Learning-rate multiplier: linear warmup from 0 to 1, then linear decay back to 0 at total_steps.
def linear_warmup_decay(warmup_steps: int, total_steps: int):
    def schedule(step: int) -> float:
        if warmup_steps > 0 and step < warmup_steps:
            return step / warmup_steps
        return max(0.0, (total_steps - step) / max(1, total_steps - warmup_steps))
    return schedule


class Trainer:
    """
    Trains the DPR query and passage encoders with the in-batch negative loss (DPRLoss).

    @param model: a DPR instance (src/retrievers/dpr.py) in training mode
    @param cfg: the `retriever` section of the config (config/retriever/dpr.yaml)
    @param checkpoint_dir: where epoch_<n>.pt, last.pt, best.pt and history.json are written
    """

    def __init__(self, model, cfg, checkpoint_dir: str):
        self.model = model
        self.cfg = cfg
        self.device = model.device
        self.checkpoint_dir = checkpoint_dir
        self.scale = resolve_scale(cfg.get("scale", None), model.emb_dim)
        self.criterion = DPRLoss(scale=self.scale)

        self.lr = float(cfg.lr)
        self.epochs = int(cfg.epochs)
        self.weight_decay = float(cfg.get("weight_decay", 0.0))
        self.grad_clip = cfg.get("grad_clip", None)
        self.warmup_ratio = float(cfg.get("warmup_ratio", 0.1))
        self.log_every = int(cfg.get("log_every", 50))
        self.max_steps = cfg.get("max_steps", None)
        self.save_every_epoch = bool(cfg.get("save_every_epoch", True))
        # Optimizer state doubles the size of last.pt (about 2.6 GB for two BERT-base encoders); only needed to resume
        self.save_optimizer = bool(cfg.get("save_optimizer", True))

        # Mixed precision (CUDA only): bfloat16 when the GPU supports it, otherwise float16 with gradient scaling
        self.use_amp = bool(cfg.get("use_amp", False)) and self.device.type == "cuda"
        self.amp_dtype = torch.float16
        if self.use_amp and torch.cuda.is_bf16_supported():
            self.amp_dtype = torch.bfloat16
        self.scaler = torch.amp.GradScaler("cuda", enabled=self.use_amp and self.amp_dtype == torch.float16)

        os.makedirs(self.checkpoint_dir, exist_ok=True)

    def __step_batch(self, batch: dict):
        with torch.autocast(device_type="cuda", dtype=self.amp_dtype, enabled=self.use_amp):
            query_vectors = self.model.query_encoder(
                batch["query_input_ids"].to(self.device), batch["query_attention_mask"].to(self.device)
            )
            passage_vectors = self.model.passage_encoder(
                batch["passage_input_ids"].to(self.device), batch["passage_attention_mask"].to(self.device)
            )
        # The loss is computed in float32 (DPRLoss casts), outside autocast
        return query_vectors, passage_vectors

    # Run the training loop. Returns the per-epoch history (also written to history.json)
    def train(self, train_loader, val_loader=None) -> list[dict]:
        steps_per_epoch = len(train_loader)
        total_steps = self.epochs * steps_per_epoch
        if self.max_steps is not None:
            total_steps = min(total_steps, int(self.max_steps))
        warmup_steps = int(self.warmup_ratio * total_steps)

        optimizer = AdamW(self.model.parameters(), lr=self.lr, weight_decay=self.weight_decay)
        scheduler = LambdaLR(optimizer, linear_warmup_decay(warmup_steps, total_steps))

        print(f"Training for {self.epochs} epochs, ~{steps_per_epoch} steps/epoch, {total_steps} steps total "
              f"({warmup_steps} warmup), device={self.device}, scale={self.scale:.4f}, "
              f"mixed_precision={str(self.amp_dtype).replace('torch.', '') if self.use_amp else 'off'}")

        history = []
        best_val_loss = math.inf
        global_step = 0

        for epoch in range(1, self.epochs + 1):
            if hasattr(train_loader.batch_sampler, "set_epoch"):
                train_loader.batch_sampler.set_epoch(epoch)

            self.model.train()
            epoch_loss, epoch_batches, start = 0.0, 0, time.time()

            for batch in train_loader:
                query_vectors, passage_vectors = self.__step_batch(batch)
                loss = self.criterion(query_vectors, passage_vectors).mean()

                optimizer.zero_grad()
                self.scaler.scale(loss).backward()
                if self.grad_clip:
                    self.scaler.unscale_(optimizer)
                    torch.nn.utils.clip_grad_norm_(self.model.parameters(), float(self.grad_clip))
                self.scaler.step(optimizer)
                self.scaler.update()
                scheduler.step()

                global_step += 1
                epoch_loss += loss.item()
                epoch_batches += 1

                if global_step % self.log_every == 0:
                    print(f"epoch {epoch} step {global_step}/{total_steps} loss {loss.item():.4f} "
                          f"lr {scheduler.get_last_lr()[0]:.2e}")

                if global_step >= total_steps:
                    break

            record = {
                "epoch": epoch,
                "step": global_step,
                "train_loss": epoch_loss / max(1, epoch_batches),
                "seconds": round(time.time() - start, 1),
            }
            if val_loader is not None:
                record.update(self.evaluate(val_loader))
            history.append(record)
            print(" | ".join(f"{key} {value:.4f}" if isinstance(value, float) else f"{key} {value}"
                             for key, value in record.items()))

            self.__save_checkpoints(epoch, record, optimizer, scheduler, history, best_val_loss)
            val_loss = record.get("val_loss")
            if val_loss is not None and val_loss < best_val_loss:
                best_val_loss = val_loss

            if global_step >= total_steps:
                break

        with open(os.path.join(self.checkpoint_dir, "history.json"), "w", encoding="utf-8") as stream:
            json.dump(history, stream, indent=2)
        return history

    # Mean in-batch validation loss and in-batch accuracy (weighted by batch size).
    @torch.no_grad()
    def evaluate(self, val_loader) -> dict:
        self.model.eval()
        total_loss, total_accuracy, total_pairs = 0.0, 0.0, 0
        for batch in val_loader:
            query_vectors, passage_vectors = self.__step_batch(batch)
            n = query_vectors.size(0)
            total_loss += self.criterion(query_vectors, passage_vectors).sum().item()
            scores = query_vectors.float() @ passage_vectors.float().T
            labels = torch.arange(n, device=scores.device)
            total_accuracy += (scores.argmax(dim=1) == labels).float().sum().item()
            total_pairs += n
        self.model.train()
        if total_pairs == 0:
            return {}
        return {"val_loss": total_loss / total_pairs, "val_in_batch_acc": total_accuracy / total_pairs}

    def __save_checkpoints(self, epoch, record, optimizer, scheduler, history, best_val_loss) -> None:
        extra = {"epoch": epoch, "metrics": record, "history": history, "scale": self.scale}
        # Optimizer/scheduler state (needed only to resume training) is kept in last.pt only, to save disk space
        last_extra = dict(extra)
        if self.save_optimizer:
            last_extra.update({"optimizer": optimizer.state_dict(), "scheduler": scheduler.state_dict()})
        self.model.save(os.path.join(self.checkpoint_dir, "last.pt"), last_extra)
        if self.save_every_epoch:
            self.model.save(os.path.join(self.checkpoint_dir, f"epoch_{epoch}.pt"), extra)

        # best.pt: lowest validation loss, or simply the latest epoch when there is no validation set
        val_loss = record.get("val_loss")
        if val_loss is None or val_loss < best_val_loss:
            self.model.save(os.path.join(self.checkpoint_dir, "best.pt"), extra)
            print(f"Saved best checkpoint (epoch {epoch}) to {self.checkpoint_dir}")