"""Training and evaluation loops with Weights & Biases logging.

train() runs train_loop and eval_loop once per epoch, logs both to W&B,
stops early when validation macro F1 stops improving, and finally puts the
weights of the best epoch back into the model.
"""

import time
from typing import Dict

import numpy as np
import torch
import wandb
from sklearn.metrics import f1_score
from torch.utils.data import DataLoader


class Trainer:
    def __init__(self, model, optimizer, loss_fn, project_name, device, **kwargs):
        self.model = model
        self.optimizer = optimizer
        self.loss_fn = loss_fn
        self.project_name = project_name
        self.device = device

        # Optional settings. Each one can be overridden through kwargs.
        self.grad_clip = 1.0           # max gradient norm; None turns clipping off
        self.patience = 5              # epochs without a better val F1 before stopping; None never stops
        self.config = {}               # hyperparameters saved with the W&B run
        self.run_name = None           # W&B run name; None lets W&B choose one
        self.group = None              # W&B group, e.g. one per experiment phase
        self.tags = None               # W&B tags
        self.language_token_ids = {}   # e.g. {"english": 2}: adds per-language F1 to the results

        self.__dict__.update(kwargs)
        self.model = self.model.to(self.device)
        self.run_id = None             # set by train()

    def train(self, training_data: DataLoader, validation_data: DataLoader, epochs: int):
        best_result, best_state, epochs_without_gain = None, None, 0

        with wandb.init(project=self.project_name, name=self.run_name, config=self.config,
                        group=self.group, tags=self.tags) as run:
            self.run_id = run.id
            for epoch in range(epochs):
                start = time.time()
                train_result = self.train_loop(training_data)
                eval_result = self.eval_loop(validation_data)
                train_result["epoch_seconds"] = time.time() - start

                self.log_wandb(run, epoch, train_result, eval_result)
                print(f"epoch {epoch:3d} | train loss {train_result['loss']:.4f} "
                      f"f1 {train_result['f1_macro']:.4f} | val loss {eval_result['loss']:.4f} "
                      f"f1 {eval_result['f1_macro']:.4f} | {train_result['epoch_seconds']:.1f}s")

                if best_result is None or eval_result["f1_macro"] > best_result["f1_macro"]:
                    best_result = {"epoch": epoch, **eval_result}
                    # A copy on the CPU: later epochs change the live weights in place.
                    best_state = {k: v.detach().cpu().clone() for k, v in self.model.state_dict().items()}
                    epochs_without_gain = 0
                    run.summary.update({f"best_val/{k}": v for k, v in best_result.items()})
                else:
                    epochs_without_gain += 1
                    if self.patience is not None and epochs_without_gain >= self.patience:
                        print(f"Early stop: no val F1 gain for {self.patience} epochs.")
                        break

        if best_state is not None:
            self.model.load_state_dict(best_state)
            print(f"Restored weights of epoch {best_result['epoch']} (val f1 {best_result['f1_macro']:.4f}).")
        return best_result

    # Returns the metrics of one pass over the training data, with weight updates.
    def train_loop(self, data: DataLoader) -> Dict:
        return self._run_epoch(data, train=True)

    # Returns the metrics of one pass over the evaluation data, without weight updates.
    def eval_loop(self, data: DataLoader) -> Dict:
        return self._run_epoch(data, train=False)

    def log_wandb(self, run, epoch, training_result, eval_result):
        metrics = {"epoch": epoch}
        metrics.update({f"train/{k}": v for k, v in training_result.items()})
        metrics.update({f"val/{k}": v for k, v in eval_result.items()})
        run.log(metrics, step=epoch)

    def _run_epoch(self, data: DataLoader, train: bool) -> Dict:
        # train(False) turns dropout off for evaluation.
        self.model.train(train)
        total_loss, n_samples = 0.0, 0
        y_true, y_pred, first_tokens, batch_f1 = [], [], [], []

        with torch.set_grad_enabled(train):
            for X, y in data:
                X, y = X.to(self.device), y.to(self.device)
                target = y.argmax(dim=1)          # one-hot -> class index
                logits = self.model(X)
                loss = self.loss_fn(logits, target)

                if train:
                    self.optimizer.zero_grad()
                    loss.backward()
                    if self.grad_clip is not None:
                        # LSTMs can produce very large gradients; this caps their norm.
                        torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.grad_clip)
                    self.optimizer.step()

                true = target.cpu().numpy()
                pred = logits.argmax(dim=1).cpu().numpy()
                total_loss += loss.item() * len(true)
                n_samples += len(true)
                y_true.append(true)
                y_pred.append(pred)
                first_tokens.append(X[:, 0].long().cpu().numpy())
                batch_f1.append(f1_score(true, pred, average="macro", zero_division=0))

        y_true, y_pred = np.concatenate(y_true), np.concatenate(y_pred)
        first_tokens = np.concatenate(first_tokens)

        result = {
            "loss": total_loss / n_samples,
            "accuracy": float((y_true == y_pred).mean()),
            # Macro F1 over the whole split: the honest number.
            "f1_macro": f1_score(y_true, y_pred, average="macro", zero_division=0),
            # Mean of per-batch macro F1: how the evaluation script scores the model.
            "f1_macro_batch_avg": float(np.mean(batch_f1)),
            "pred_positive_rate": float(y_pred.mean()),
        }
        for language, token_id in self.language_token_ids.items():
            selected = first_tokens == token_id
            if selected.any():
                result[f"f1_macro_{language}"] = f1_score(y_true[selected], y_pred[selected],
                                                          average="macro", zero_division=0)
        return result
