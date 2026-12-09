import os

import lightning as L
import torch
import torch.amp
from lightning.fabric.loggers import TensorBoardLogger
from omegaconf import DictConfig, OmegaConf
from timm.loss import LabelSmoothingCrossEntropy

from usdsgen.data import build_loader
from usdsgen.models import build_model
from usdsgen.utils.file_manager import auto_resume_helper
from usdsgen.utils.logger import create_logger
from usdsgen.utils.lr_scheduler import build_scheduler
from usdsgen.utils.optimizer import build_optimizer


# class BaseTrainer:
#     def __init__(self, config: DictConfig) -> None:
#         self.config = config
#         self.fabric = L.Fabric(
#             accelerator=config.L.accelerator,
#             strategy=config.L.strategy,
#             devices=config.L.devices,
#             precision=config.L.precision,
#             loggers=TensorBoardLogger(config.output, "logs"),
#         )
#         self.fabric.launch()
#         self.fabric.seed_everything(42)

#         os.makedirs(config.output, exist_ok=True)
#         self.logger = create_logger(
#             output_dir=config.output,
#             dist_rank=self.fabric.global_rank,
#             name=config.task_name,
#         )

#         self.writer = self.fabric.loggers[0].experiment
#         try:
#             self.scaler = torch.amp.GradScaler("cuda")
#         except Exception:
#             self.scaler = torch.cuda.amp.GradScaler()

#         self.epoch = 0

#         self.make_dataloader()
#         self.make_model()
#         self.make_loss()
#         self.make_optimizer()

#         self.model, self.optimizer = self.fabric.setup(self.model, self.optimizer)
#         self.fabric.loggers[0].log_hyperparams(self.config)

#         self.state = {
#             "model": self.model,
#             "optimizer": self.optimizer,
#             "lr_scheduler": self.lr_scheduler.state_dict(),
#             "scaler": self.scaler,
#             "epoch": self.epoch,
#             "config": self.config,
#         }

#检验AMP
class BaseTrainer:
    def __init__(self, config: DictConfig) -> None:
        self.config = config

        # 实验A：强制关闭AMP，全部使用FP32
        self.fabric = L.Fabric(
            accelerator=config.L.accelerator,
            strategy=config.L.strategy,
            devices=config.L.devices,
            precision="32-true",
            loggers=TensorBoardLogger(config.output, "logs"),
        )
        self.fabric.launch()
        self.fabric.seed_everything(42)

        os.makedirs(config.output, exist_ok=True)
        self.logger = create_logger(
            output_dir=config.output,
            dist_rank=self.fabric.global_rank,
            name=config.task_name,
        )
        self.logger.info("Fabric precision = 32-true")

        self.writer = self.fabric.loggers[0].experiment
        try:
            self.scaler = torch.amp.GradScaler("cuda")
        except Exception:
            self.scaler = torch.cuda.amp.GradScaler()

        self.epoch = 0

        self.make_dataloader()
        self.make_model()
        self.make_loss()
        self.make_optimizer()

        self.model, self.optimizer = self.fabric.setup(self.model, self.optimizer)
        self.fabric.loggers[0].log_hyperparams(self.config)

        self.state = {
            "model": self.model,
            "optimizer": self.optimizer,
            "lr_scheduler": self.lr_scheduler.state_dict(),
            "scaler": self.scaler,
            "epoch": self.epoch,
            "config": self.config,
        }
    def fit(self):
        raise NotImplementedError

    def train_one_epoch(self, data_loader):
        raise NotImplementedError

    @torch.no_grad()
    def validate(self, data_loader):
        raise NotImplementedError

    @torch.no_grad()
    def test(self):
        raise NotImplementedError

    def make_dataloader(self):
        dataloader_train, dataloader_val, dataloader_test = build_loader(
            self.config, self.logger
        )
        self.dataloader_train, self.dataloader_val, self.dataloader_test = (
            self.fabric.setup_dataloaders(
                dataloader_train,
                dataloader_val,
                dataloader_test,
                use_distributed_sampler=self.config.L.use_distributed_sampler,
            )
        )

    def make_model(self):
        self.model = build_model(self.config, self.logger)
        n_parameters = sum(p.numel() for p in self.model.parameters() if p.requires_grad)
        self.logger.info(
            f"Creating model:{self.config.model.model_name}/{OmegaConf.to_container(self.config.model.model_cfg, resolve=True)} for task: {self.config.task}"
        )
        self.logger.info(f"number of params: {n_parameters}")
        if hasattr(self.model, "flops"):
            flops = self.model.flops()
            self.logger.info(f"number of GFLOPs: {flops / 1e9}")

    def make_optimizer(self):
        linear_scaled_lr = (
            self.config.train.base_lr
            * self.config.data.batch_size
            * self.fabric.world_size
            / 512.0
        )
        linear_scaled_warmup_lr = (
            self.config.train.warmup_lr
            * self.config.data.batch_size
            * self.fabric.world_size
            / 512.0
        )
        linear_scaled_min_lr = (
            self.config.train.min_lr
            * self.config.data.batch_size
            * self.fabric.world_size
            / 512.0
        )

        if self.config.train.accumulation_steps > 1:
            linear_scaled_lr = linear_scaled_lr * self.config.train.accumulation_steps
            linear_scaled_warmup_lr = (
                linear_scaled_warmup_lr * self.config.train.accumulation_steps
            )
            linear_scaled_min_lr = (
                linear_scaled_min_lr * self.config.train.accumulation_steps
            )

        self.config.train.base_lr = linear_scaled_lr
        self.config.train.warmup_lr = linear_scaled_warmup_lr
        self.config.train.min_lr = linear_scaled_min_lr

        self.optimizer = build_optimizer(self.config, self.model, self.logger)
        self.lr_scheduler = build_scheduler(
            self.config, self.optimizer, len(self.dataloader_train)
        )

    def make_loss(self):
        # loss_type: "ce" (default) or "bce"
        loss_type = getattr(self.config.train, "loss_type", "ce")
        loss_type = str(loss_type).lower()

        if loss_type == "bce":
            pos_w = float(getattr(self.config.train, "pos_weight", 1.0))
            pos_weight = torch.tensor([pos_w], device=self.fabric.device)
            self.criterion = torch.nn.BCEWithLogitsLoss(pos_weight=pos_weight)
            self.logger.info(f"Loss: BCEWithLogitsLoss(pos_weight={pos_w})")
            return

        if self.config.train.label_smoothing > 0.0:
            self.criterion = LabelSmoothingCrossEntropy(
                smoothing=self.config.train.label_smoothing
            )
            self.logger.info(
                f"Loss: LabelSmoothingCrossEntropy(smoothing={self.config.train.label_smoothing})"
            )
        else:
            self.criterion = torch.nn.CrossEntropyLoss()
            self.logger.info("Loss: CrossEntropyLoss()")

    def check_resume(self):
        self.epoch = 0
        if self.config.model.resume is None and self.config.train.auto_resume:
            checkpoint_check_path = os.path.dirname(os.path.dirname(self.config.output))
            resume_file = auto_resume_helper(checkpoint_check_path, self.logger)
            if resume_file:
                if self.config.model.resume:
                    self.logger.warning(
                        f"auto-resume changing resume file from {self.config.model.resume} to {resume_file}"
                    )
                self.config.model.resume = resume_file
                self.logger.info(f"auto resuming from {resume_file}")
            else:
                self.logger.info(
                    f"no checkpoint found in {checkpoint_check_path}, ignoring auto resume"
                )

    def _load_model_backbone_only(self, ckpt_path: str):
        """
        只加载模型的非 head 参数（兼容你把 head 从 Linear 改成 MLP 的场景）
        - 不恢复 optimizer/scheduler/scaler/epoch
        - epoch 置 0，从头训练
        """
        ckpt = self.fabric.load(ckpt_path)
        if "model" not in ckpt:
            raise KeyError(f"checkpoint has no 'model' key: {ckpt_path}")

        state_dict = ckpt["model"]
        # 过滤掉旧 head 参数（可能是 head.weight/head.bias 或 head.*）
        state_dict = {k: v for k, v in state_dict.items() if not k.startswith("head.")}

        missing, unexpected = self.model.load_state_dict(state_dict, strict=False)
        self.logger.warning(
            f"Backbone-only load due to mismatch. Loaded from: {ckpt_path}"
        )
        self.logger.warning(f"Missing keys (expected with new head): {missing}")
        self.logger.warning(f"Unexpected keys: {unexpected}")

        self.epoch = 0  # 结构/损失已改，重新开始
        return

    def load_resume(self):
        if self.config.model.resume is None:
            self.logger.info("No model resume file, can't resume")
            return

        # 只恢复模型参数（常用于 finetune / 改 head）
        if self.config.train.only_resume_model:
            ckpt = self.fabric.load(self.config.model.resume)
            try:
                self.model.load_state_dict(ckpt["model"], strict=True)
                self.epoch = ckpt.get("epoch", 0)
                self.logger.info(
                    f"Only resume model (strict) from {self.config.model.resume} at epoch {self.epoch}"
                )
            except RuntimeError as e:
                # head 结构变了：退化为 backbone-only
                self.logger.warning(f"Strict model resume failed: {e}")
                self._load_model_backbone_only(self.config.model.resume)
            # only_resume_model 模式下，不强行修改总 epoch 逻辑
            return

        # 恢复全部状态：默认 strict 恢复
        try:
            _ = self.fabric.load(self.config.model.resume, self.state)
            self.epoch = self.state["epoch"]
            self.logger.info(
                f"Resume all states from {self.config.model.resume} at epoch {self.epoch}"
            )
        except RuntimeError as e:
            # 典型原因：你改了 head（Linear->MLP）或 num_classes（2->1）
            self.logger.warning(f"Full resume failed (state mismatch): {e}")
            self._load_model_backbone_only(self.config.model.resume)

    def save_checkpoint(self, epoch, max_accuracy, loginfo, isbest=False):
        raise NotImplementedError


if __name__ == "__main__":
    BaseTrainer()
