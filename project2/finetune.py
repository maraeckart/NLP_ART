"""Train RoBERTa (random init or pretrained) on ART."""
import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import lightning as L
import wandb
from lightning.pytorch.callbacks import EarlyStopping, LearningRateMonitor, ModelCheckpoint
from lightning.pytorch.loggers import WandbLogger

from project2.models import TransformerClassifier
from project2.preprocessing import INPUT_FORMATS, TransformerDataModule
from src.predictions import log_predictions

WANDB_ENTITY = "mara-eckart-nlp"
WANDB_PROJECT = "art-p2"
CHECKPOINT_ROOT = ROOT / "checkpoints" / "project2"
MODEL_NAME = "roberta-base"


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--init", required=True, choices=["random", "pretrained"])
    p.add_argument("--input_format", default="separate", choices=INPUT_FORMATS)
    p.add_argument("--architecture", default="cross", choices=["cross", "bi"], help="cross-encoder or bi-encoder")
    p.add_argument("--lr", type=float, default=None, help="default: 3e-5 random / 1e-5 pretrained")
    p.add_argument("--batch_size", type=int, default=128)
    p.add_argument("--clf_hidden_dim", type=int, default=256)
    p.add_argument("--dropout", type=float, default=0.1)  # classifier head only
    p.add_argument("--encoder_dropout", type=float, default=0.3)  # all encoder layers (model hyperparameter: same for both inits)
    p.add_argument("--weight_decay", type=float, default=0.1)
    p.add_argument("--warmup_ratio", type=float, default=0.1)
    p.add_argument("--grad_clip", type=float, default=1.0)
    p.add_argument("--max_epochs", type=int, default=None, help="default: 20 random / 10 pretrained")
    p.add_argument("--patience", type=int, default=None, help="default: 5 random / 3 pretrained")
    p.add_argument("--accelerator", default="cpu", choices=["cpu", "gpu", "mps"])
    p.add_argument("--precision", default="32-true", choices=["32-true", "16-mixed", "bf16-mixed"])
    p.add_argument("--num_workers", type=int, default=0)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--overfit_batches", type=int, default=0, help="debug: train on the same N batches every epoch (no shuffling), to test memorization")
    p.add_argument("--tags", nargs="*", default=[], help="W&B tags, also appended to the run name (e.g. diag)")
    p.add_argument("--test", action="store_true")
    p.add_argument("--test_only", metavar="RUN_ID", default=None,
                   help="no training: test best.ckpt of this W&B run and log the results into that run")
    args = p.parse_args()
    # final configurations (sweeps on validation): random init needs a higher lr and more epochs
    defaults = {"random": {"lr": 3e-5, "max_epochs": 20, "patience": 5},
                "pretrained": {"lr": 1e-5, "max_epochs": 10, "patience": 3}}[args.init]
    for name, value in defaults.items():
        if getattr(args, name) is None:
            setattr(args, name, value)
    return args


def train(args: argparse.Namespace):
    L.seed_everything(args.seed)  # before building the model: makes the random weights reproducible

    dm = TransformerDataModule(MODEL_NAME, input_format=args.input_format, architecture=args.architecture,
                               batch_size=args.batch_size,
                               num_workers=args.num_workers, pin_memory=args.accelerator == "gpu")
    model = TransformerClassifier(MODEL_NAME, init=args.init, input_format=args.input_format,
                                  clf_hidden_dim=args.clf_hidden_dim, dropout=args.dropout, lr=args.lr,
                                  weight_decay=args.weight_decay, warmup_ratio=args.warmup_ratio,
                                  encoder_dropout=args.encoder_dropout, architecture=args.architecture)

    arch = "bi-" if args.architecture == "bi" else ""  # cross-encoder names stay as before
    run_name = (f"{args.init}-{arch}{args.input_format}_lr{args.lr:g}_bs{args.batch_size}_wd{args.weight_decay:g}"
                f"_ed{args.encoder_dropout:g}_s{args.seed}")
    if args.tags:
        run_name += "_" + "-".join(args.tags)
    logger = WandbLogger(entity=WANDB_ENTITY, project=WANDB_PROJECT, group=args.init, name=run_name, tags=args.tags)
    logger.log_hyperparams(vars(args) | {"model_name": MODEL_NAME})

    # early stopping on val/loss, keep the epoch with the best val/acc 
    checkpoint = ModelCheckpoint(dirpath=CHECKPOINT_ROOT / args.init / logger.experiment.id, filename="best",
                                 monitor="val/acc", mode="max", save_top_k=1,
                                 save_weights_only=True)  # ~0.5 GB instead of ~1.5 GB with optimizer state
    early_stopping = EarlyStopping(monitor="val/loss", mode="min", patience=args.patience)

    trainer = L.Trainer(max_epochs=args.max_epochs, accelerator=args.accelerator, devices=1,
                        precision=args.precision, logger=logger, gradient_clip_val=args.grad_clip,
                        callbacks=[checkpoint, early_stopping, LearningRateMonitor(logging_interval="step")],
                        overfit_batches=args.overfit_batches, log_every_n_steps=10,
                        deterministic="warn")  # some GPU ops have no deterministic version
    trainer.fit(model, datamodule=dm)
    logger.experiment.summary["best_val_acc"] = checkpoint.best_model_score.item()
    logger.experiment.summary["best_val_loss"] = early_stopping.best_score.item()
    log_predictions(trainer, model, dm.val_dataloader(), dm.ds["validation"], logger, key="val/predictions")

    if args.test:
        trainer.test(model, datamodule=dm, ckpt_path="best")
        log_predictions(trainer, model, dm.test_dataloader(), dm.ds["test"], logger, key="test/predictions")
    wandb.finish()


def test_only(args: argparse.Namespace):
    model = TransformerClassifier.load_from_checkpoint(CHECKPOINT_ROOT / args.init / args.test_only / "best.ckpt",
                                                       map_location="cpu")
    hp = model.hparams  # format etc. come from the checkpoint, not from the command line
    dm = TransformerDataModule(hp.model_name, input_format=hp.input_format, architecture=hp.architecture,
                               batch_size=args.batch_size,
                               num_workers=args.num_workers, pin_memory=args.accelerator == "gpu")
    # logger=False: Lightning would also write epoch=0 / global_step=0 over the training values in the summary
    trainer = L.Trainer(accelerator=args.accelerator, devices=1, precision=args.precision, logger=False)

    # right checkpoint?
    logged = wandb.Api().run(f"{WANDB_ENTITY}/{WANDB_PROJECT}/{args.test_only}")
    for key in ["init", "input_format", "lr", "weight_decay", "encoder_dropout"]:
        assert hp[key] == logged.config[key], f"{key}: checkpoint {hp[key]} != W&B run {logged.config[key]}"
    assert hp.architecture == logged.config.get("architecture", "cross"), "architecture differs from the W&B run"
    val_acc = trainer.validate(model, datamodule=dm)[0]["val/acc"]
    print(f"check: val acc {val_acc:.3f} | best_val_acc in W&B {logged.summary['best_val_acc']:.3f}")
    assert abs(val_acc - logged.summary["best_val_acc"]) <= 0.005, "checkpoint does not reproduce the run's val result"

    logger = WandbLogger(entity=WANDB_ENTITY, project=WANDB_PROJECT, id=args.test_only, resume="must")
    results = trainer.test(model, datamodule=dm)[0]
    summary = logger.experiment.summary
    last_step = summary.get("trainer/global_step")
    summary.update(results)  # test/acc, test/loss next to best_val_acc in the runs table
    log_predictions(trainer, model, dm.test_dataloader(), dm.ds["test"], logger, key="test/predictions", ckpt_path=None)
    summary["trainer/global_step"] = last_step  # log_table sets it to 0, keep the value from training
    wandb.finish()


if __name__ == "__main__":
    args = parse_args()
    test_only(args) if args.test_only else train(args)
