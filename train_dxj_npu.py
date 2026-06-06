#!/usr/bin/env python
"""Train RF-DETR on the powerpole YOLO dataset with Ascend NPU."""

from __future__ import annotations

import argparse
import os
from typing import Any


class _NPUHCCLDDPStrategyMixin:
    def setup_distributed(self) -> None:
        from pytorch_lightning.strategies.ddp import _init_dist_connection, reset_seed

        reset_seed()
        self.set_world_ranks()
        self._process_group_backend = "hccl"
        assert self.cluster_environment is not None
        _init_dist_connection(
            self.cluster_environment,
            self._process_group_backend,
            timeout=self._timeout,
        )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train RF-DETR on /data/wzh/data/powerpole using Ascend NPU.")
    parser.add_argument("--dataset-dir", default="/data/wzh/data/powerpole", help="YOLO dataset root.")
    parser.add_argument("--output-dir", default="output/rfdetr_npu_powerpole_2xl", help="Training output directory.")
    parser.add_argument("--device-id", default="2", help="ASCEND_RT_VISIBLE_DEVICES value, e.g. 2 or 1,2.")
    parser.add_argument("--devices", type=int, default=1, help="Number of visible NPU devices to use.")
    parser.add_argument("--master-addr", default="127.0.0.1", help="Distributed master address.")
    parser.add_argument("--master-port", default="29671", help="PyTorch distributed master port.")
    parser.add_argument("--hccl-if-base-port", default="47000", help="Ascend HCCL base communication port.")
    parser.add_argument("--strategy", default="auto", choices=["auto", "ddp"], help="Lightning distributed strategy.")
    parser.add_argument("--resolution", type=int, default=640, help="Input resolution. Must be divisible by 32.")
    parser.add_argument("--epochs", type=int, default=300)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--grad-accum-steps", type=int, default=16)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--lr-encoder", type=float, default=1.5e-4)
    parser.add_argument("--pretrain-weights", default=None,
                        help="Checkpoint path or built-in model name (e.g. rf-detr-large-2026.pth). "
                             "Omit to use COCO pretrained weights (recommended for fine-tuning).")
    parser.add_argument("--tensorboard", action="store_true", help="Enable TensorBoard logging.")
    parser.add_argument("--progress-bar", default="tqdm", choices=["tqdm", "rich", "none"], help="Progress bar style.")
    parser.add_argument("--smoke", action="store_true", help="Run one fast-dev batch to verify the setup.")
    return parser.parse_args()


def setup_npu(device_id: str) -> None:
    os.environ.setdefault("ASCEND_RT_VISIBLE_DEVICES", device_id)

    import torch
    import torch_npu  # noqa: F401
    import torch_npu.contrib.transfer_to_npu  # noqa: F401

    # Lightning's CUDA accelerator queries this; transfer_to_npu does not implement it.
    torch.cuda.get_device_capability = lambda *a, **k: (8, 0)


def setup_distributed_env(args: argparse.Namespace) -> None:
    if args.devices <= 1:
        return
    os.environ.setdefault("MASTER_ADDR", args.master_addr)
    os.environ.setdefault("MASTER_PORT", str(args.master_port))
    os.environ.setdefault("HCCL_IF_BASE_PORT", str(args.hccl_if_base_port))


def make_npu_ddp_strategy() -> Any:
    from pytorch_lightning.strategies import DDPStrategy

    class _NPUHCCLDDPStrategy(_NPUHCCLDDPStrategyMixin, DDPStrategy):
        pass

    return _NPUHCCLDDPStrategy(process_group_backend="hccl", find_unused_parameters=True)


def config_strategy(args: argparse.Namespace) -> str:
    if args.devices <= 1:
        return args.strategy
    return "ddp"


def patch_build_trainer_for_npu_ddp(args: argparse.Namespace) -> None:
    if args.devices <= 1:
        return

    import rfdetr.detr as rfdetr_detr
    import rfdetr.training as rfdetr_training
    import rfdetr.training.trainer as rfdetr_trainer

    original_build_trainer = rfdetr_trainer.build_trainer

    def build_trainer_npu_ddp(*build_args: Any, **trainer_kwargs: Any) -> Any:
        trainer_kwargs["strategy"] = make_npu_ddp_strategy()
        trainer_kwargs.setdefault("precision", "32-true")
        return original_build_trainer(*build_args, **trainer_kwargs)

    rfdetr_trainer.build_trainer = build_trainer_npu_ddp
    rfdetr_training.build_trainer = build_trainer_npu_ddp
    rfdetr_detr.build_trainer = build_trainer_npu_ddp


def common_train_kwargs(args: argparse.Namespace) -> dict:
    return dict(
        dataset_dir=args.dataset_dir,
        dataset_file="yolo",
        output_dir=args.output_dir,
        epochs=args.epochs,
        batch_size=args.batch_size,
        grad_accum_steps=args.grad_accum_steps,
        num_workers=args.num_workers,
        lr=args.lr,
        lr_encoder=args.lr_encoder,
        tensorboard=args.tensorboard,
        use_ema=False,
        multi_scale=False,
        expanded_scales=False,
        compute_val_loss=False,
        accelerator="gpu",
        devices=args.devices,
        strategy=config_strategy(args),
        checkpoint_interval=10,
        progress_bar=None if args.progress_bar == "none" else args.progress_bar,
    )


def run_smoke(args: argparse.Namespace) -> None:
    from rfdetr.config import RFDETRLargeConfig, TrainConfig
    from rfdetr.training import RFDETRDataModule, RFDETRModelModule

    patch_build_trainer_for_npu_ddp(args)

    train_kwargs = common_train_kwargs(args)
    train_kwargs.update(
        output_dir="output/rfdetr_npu_smoke",
        epochs=1,
        grad_accum_steps=1,
        num_workers=0,
        tensorboard=False,
    )

    model_kwargs = dict(
        num_classes=1,
        amp=False,
        fused_optimizer=False,
        device="cuda",
        resolution=args.resolution,
    )
    if args.pretrain_weights is not None:
        model_kwargs["pretrain_weights"] = args.pretrain_weights
    model_config = RFDETRLargeConfig(**model_kwargs)
    train_config = TrainConfig(**train_kwargs)
    module = RFDETRModelModule(model_config, train_config)
    datamodule = RFDETRDataModule(model_config, train_config)
    import rfdetr.training as rfdetr_training
    trainer = rfdetr_training.build_trainer(
        train_config,
        model_config,
        accelerator="gpu",
        fast_dev_run=1,
        logger=False,
        precision="32-true",
    )
    trainer.fit(module, datamodule)
    print("SMOKE_OK")


def run_train(args: argparse.Namespace) -> None:
    from rfdetr import RFDETRLarge

    patch_build_trainer_for_npu_ddp(args)

    model_kwargs = dict(
        num_classes=1,
        amp=False,
        fused_optimizer=False,
        device="cuda",
        resolution=args.resolution,
    )
    if args.pretrain_weights is not None:
        model_kwargs["pretrain_weights"] = args.pretrain_weights
    model = RFDETRLarge(**model_kwargs)
    model.train(**common_train_kwargs(args))


def main() -> None:
    args = parse_args()
    if args.resolution % 32 != 0:
        raise ValueError("--resolution must be divisible by 32 for RFDETRLarge.")

    setup_distributed_env(args)
    setup_npu(args.device_id)
    if args.smoke:
        run_smoke(args)
    else:
        run_train(args)


if __name__ == "__main__":
    main()
