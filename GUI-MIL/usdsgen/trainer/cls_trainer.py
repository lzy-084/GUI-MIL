# import datetime
# import os
# import pickle
# import time

# import numpy as np
# import torch
# from omegaconf import DictConfig
# from sklearn.metrics import balanced_accuracy_score, confusion_matrix
# from timm.utils import AverageMeter

# from usdsgen.utils.logger import array_to_markdown
# from usdsgen.utils.modelutils import get_grad_norm

# from .basetrainer import BaseTrainer


# class ClsTrainer(BaseTrainer):
#     def __init__(self, config: DictConfig) -> None:
#         super().__init__(config)
#         self.max_accuracy = 0.0

#         self.state = {
#             "model": self.model,
#             "optimizer": self.optimizer,
#             "lr_scheduler": self.lr_scheduler.state_dict(),
#             "max_accuracy": self.max_accuracy,
#             "scaler": self.scaler,
#             "epoch": self.epoch,
#             "config": self.config,
#         }

#         assert (
#             len(self.dataloader_val.dataset.classes) == self.config.data.num_classes
#         ), "The num of classes in training datafolder is not same to the config."
#         self.logger.info(f"num of classes: {len(self.dataloader_val.dataset.classes)}")
#         self.logger.info(f"class_to_index: {self.dataloader_val.dataset.class_to_idx}")

#         self.row_name = list(self.dataloader_val.dataset.class_to_idx.keys())

#         if not hasattr(self.config.train, "thr"):
#             self.config.train.thr = 0.5

#     def fit(self):
#         self.logger.info("Start fiting")
#         self.check_resume()
#         self.load_resume()

#         isbest = False
#         start_time = time.time()

#         start_epoch = max(self.config.train.start_epoch, self.epoch)
#         for epoch in range(start_epoch, self.config.train.epochs):
#             self.epoch = epoch
#             train_acc, _, train_loss = self.train_one_epoch(self.dataloader_train)
#             tensorboard_log = {
#                 "loss": {"train_loss": train_loss},
#                 "acc": {"train_acc": train_acc},
#             }

#             if epoch % self.config.train.val_freq == 0:
#                 val_acc, _, val_loss, loginfo = self.validate(self.dataloader_val)
#                 tensorboard_log["loss"]["val_loss"] = val_loss
#                 tensorboard_log["acc"]["val_acc"] = val_acc
#                 if val_acc > self.max_accuracy:
#                     self.max_accuracy = val_acc
#                     isbest = True
#                     self.logger.info(f"Max accuracy: {self.max_accuracy:.3f}")
#                     self.save_checkpoint(epoch, self.max_accuracy, loginfo, isbest)

#             if epoch == self.config.train.epochs - 1:
#                 self.save_checkpoint(epoch, self.max_accuracy, loginfo, isbest)

#             total_time = time.time() - start_time
#             total_time_str = str(datetime.timedelta(seconds=int(total_time)))
#             self.logger.info("Training time {}".format(total_time_str))

#             self.fabric.log_dict(tensorboard_log, epoch)
#             self.fabric.log("lr", self.optimizer.param_groups[-1]["lr"], epoch)

#     def train_one_epoch(self, data_loader):
#         self.model.train()

#         num_steps = len(data_loader)
#         batch_time = AverageMeter()
#         loss_meter = AverageMeter()
#         y_t, y_p = [], []
#         norm_meter = AverageMeter()

#         start = time.time()
#         end = time.time()
#         for idx, (samples, labels) in enumerate(data_loader):
#             labels_f = labels.float().view(-1, 1)   # [B,1]
#             logits = self.model(samples)            # [B,1]

#             is_accumulating = idx % self.config.train.accumulation_steps != 0
#             with self.fabric.no_backward_sync(self.model, enabled=is_accumulating):
#                 loss = self.criterion(logits, labels_f)
#                 self.fabric.backward(loss)

#             if not is_accumulating:
#                 if self.config.train.clip_grad:
#                     grad_norm = self.fabric.clip_gradients(
#                         self.model,
#                         self.optimizer,
#                         max_norm=self.config.train.clip_grad,
#                         error_if_nonfinite=False,
#                     )
#                 else:
#                     grad_norm = get_grad_norm(self.model.parameters())

#                 self.optimizer.step()
#                 self.optimizer.zero_grad()

#                 if "plateau" not in type(self.lr_scheduler).__name__.lower():
#                     self.lr_scheduler.step_update(self.epoch * num_steps + idx)

#                 norm_meter.update(grad_norm)

#             loss_meter.update(loss.item(), labels_f.size(0))
#             batch_time.update(time.time() - end)
#             end = time.time()

#             probs = torch.sigmoid(logits.detach()).view(-1)
#             preds = (probs >= float(self.config.train.thr)).long()
#             y_t.append(labels.view(-1).long().detach())
#             y_p.append(preds.detach())

#         y_t = torch.cat(y_t, dim=0)
#         y_p = torch.cat(y_p, dim=0)
#         y_t_all = self.fabric.all_gather(y_t).reshape(-1).cpu().numpy()
#         y_p_all = self.fabric.all_gather(y_p).reshape(-1).cpu().numpy()

#         cm = confusion_matrix(y_t_all, y_p_all)
#         acc = balanced_accuracy_score(y_t_all, y_p_all)

#         if "plateau" in type(self.lr_scheduler).__name__.lower():
#             self.lr_scheduler.step(self.epoch, acc)

#         lr = self.optimizer.param_groups[-1]["lr"]
#         memory_used = torch.cuda.max_memory_allocated() / (1024.0 * 1024.0)
#         etas = batch_time.avg * (num_steps - idx)
#         self.logger.info(
#             f"Train: [{self.epoch}/{self.config.train.epochs}]\t"
#             f"eta {datetime.timedelta(seconds=int(etas))} lr {lr:.6f}\t"
#             f"time {batch_time.val:.4f} ({batch_time.avg:.4f})\t"
#             f"loss {loss_meter.val:.4f} ({loss_meter.avg:.4f})\t"
#             f"acc {acc:2f}\t"
#             f"grad_norm {norm_meter.val:.4f} ({norm_meter.avg:.4f})\t"
#             f"mem {memory_used:.0f}MB"
#         )
#         epoch_time = time.time() - start
#         self.logger.info(
#             f"EPOCH {self.epoch} training takes {datetime.timedelta(seconds=int(epoch_time))}"
#         )

#         self.writer.add_text(
#             "cm/train",
#             f"#train\n{array_to_markdown(cm, self.row_name, self.row_name)}\n\n",
#             self.epoch,
#         )
#         return acc, cm, loss

#     @torch.no_grad()
#     def validate(self, data_loader):
#         self.model.eval()
#         criterion = self.criterion

#         batch_time = AverageMeter()
#         loss_meter = AverageMeter()
#         y_t, y_p = [], []
#         logits_list = []
#         all_feature_list = []

#         end = time.time()
#         for idx, (samples, labels) in enumerate(data_loader):
#             labels_f = labels.float().view(-1, 1)
#             feature = self.model.module.forward_features(samples).detach()
#             logits = self.model(samples)  # [B,1]
#             loss = criterion(logits, labels_f)
#             loss_meter.update(loss.item(), labels_f.size(0))
#             batch_time.update(time.time() - end)
#             end = time.time()

#             probs = torch.sigmoid(logits.detach()).view(-1)
#             preds = (probs >= float(self.config.train.thr)).long()

#             y_t.append(labels.view(-1).long().detach())
#             y_p.append(preds.detach())
#             logits_list.append(logits.view(-1).detach())
#             all_feature_list.append(feature.detach())

#         y_t = torch.cat(y_t, dim=0)
#         y_p = torch.cat(y_p, dim=0)
#         logits_all = torch.cat(logits_list, dim=0)
#         all_feature = torch.cat(all_feature_list, dim=0)

#         y_t_all = self.fabric.all_gather(y_t).reshape(-1).cpu().numpy()
#         y_p_all = self.fabric.all_gather(y_p).reshape(-1).cpu().numpy()
#         logits_np = self.fabric.all_gather(logits_all).reshape(-1).cpu().numpy()
#         all_feature_np = self.fabric.all_gather(all_feature).flatten(0, 1).cpu().numpy()

#         cm = confusion_matrix(y_t_all, y_p_all)
#         acc = balanced_accuracy_score(y_t_all, y_p_all)
#         memory_used = torch.cuda.max_memory_allocated() / (1024.0 * 1024.0)
#         self.logger.info(
#             f"Val: [{self.epoch}/{self.config.train.epochs}]\t"
#             f"time {batch_time.val:.4f} ({batch_time.avg:.4f})\t"
#             f"loss {loss_meter.val:.4f} ({loss_meter.avg:.4f})\t"
#             f"bAcc {acc:.6f}\t"
#             f"mem {memory_used:.0f}MB"
#         )


#         loginfo = {
#             "y_t": y_t_all,
#             "y_p": y_p_all,
#             "logits": logits_np,
#             "all_feature": all_feature_np,
#         }

#         self.writer.add_text(
#             "cm/train",
#             f"#test\n{array_to_markdown(cm, self.row_name, self.row_name)}",
#             self.epoch,
#         )
#         return acc, cm, loss, loginfo

#     @torch.no_grad()
#     def test(self):
#         if self.config.model.resume:
#             self.load_resume()
#         else:
#             raise ValueError("No checkpoint loaded for testing")
#         self.load_resume()
#         self.logger.info("Start testing")
#         acc, cm, loss, loginfo = self.validate(self.dataloader_test)
#         self.logger.info(f"bAccuracy of the network on the test images: {acc:.3f}")
#         self.logger.info(f"Confusion matrix: \n{cm}")
#         self.logger.info(f"Loss: {loss:.3f}")
#         np.savetxt(
#             os.path.join(self.config.output, "prediction_result.csv"),
#             np.concatenate(
#                 [loginfo["y_t"].reshape(-1, 1), loginfo["y_p"].reshape(-1, 1)], axis=1
#             ),
#             delimiter=",",
#             fmt="%d",
#         )

#     def save_checkpoint(self, epoch, max_accuracy, loginfo, isbest=False):
#         self.fabric.barrier()
#         checkpoint_name = "best_ckpt.pth" if isbest else f"ckpt_epoch_{epoch}.pth"
#         self.state.update({"epoch": epoch, "max_accuracy": max_accuracy})
#         self.fabric.save(os.path.join(self.config.output, checkpoint_name), self.state)

#         with self.fabric.rank_zero_first():
#             plot_path_dir = os.path.join(
#                 self.config.output, f"best{epoch}_acc{max_accuracy:.3f}"
#             )
#             os.makedirs(plot_path_dir, exist_ok=True)

#         with open(os.path.join(plot_path_dir, "loginfo.pkl"), "wb") as f:
#             pickle.dump(loginfo, f)


# if __name__ == "__main__":
#     ClsTrainer()


import datetime
import os
import pickle
import time

import numpy as np
import torch
from omegaconf import DictConfig
from sklearn.metrics import balanced_accuracy_score, confusion_matrix
from timm.utils import AverageMeter

from usdsgen.utils.logger import array_to_markdown
from usdsgen.utils.modelutils import get_grad_norm

from .basetrainer import BaseTrainer


class ClsTrainer(BaseTrainer):
    def __init__(self, config: DictConfig) -> None:
        super().__init__(config)
        self.max_accuracy = 0.0

        self.state = {
            "model": self.model,
            "optimizer": self.optimizer,
            "lr_scheduler": self.lr_scheduler.state_dict(),
            "max_accuracy": self.max_accuracy,
            "scaler": self.scaler,
            "epoch": self.epoch,
            "config": self.config,
        }

        assert (
            len(self.dataloader_val.dataset.classes) == self.config.data.num_classes
        ), "The num of classes in training datafolder is not same to the config."
        self.logger.info(f"num of classes: {len(self.dataloader_val.dataset.classes)}")
        self.logger.info(f"class_to_index: {self.dataloader_val.dataset.class_to_idx}")

        self.row_name = list(self.dataloader_val.dataset.class_to_idx.keys())

        if not hasattr(self.config.train, "thr"):
            self.config.train.thr = 0.5

        # guard: accumulation_steps=0 -> treat as 1
        if not hasattr(self.config.train, "accumulation_steps") or int(
            self.config.train.accumulation_steps
        ) <= 0:
            self.config.train.accumulation_steps = 1

        # if self.fabric.is_global_zero:
        #     n0 = n1 = 0
        #     ds = self.dataloader_train.dataset
        #     samples = getattr(ds, "samples", None)
        #     if samples is not None:
        #         for _, c in samples:
        #             if c == 0:
        #                 n0 += 1
        #             elif c == 1:
        #                 n1 += 1
        #     ratio = n0 / max(1, n1)
        #     pw = float(getattr(self.config.train, "pos_weight", 1.0))
        #     self.logger.info(
        #         f"Train image count: N0={n0}, N1={n1}, N0/N1={ratio:.4f}, config.pos_weight={pw:.4f}"
        #     )

                # ===== Observation batch 1: structure / init audit =====
        if self.fabric.is_global_zero:
            self.logger.info(
                f"config.data.num_classes = {getattr(self.config.data, 'num_classes', 'N/A')}"
            )
            self.logger.info(
                f"config.model.model_cfg.num_classes = {getattr(self.config.model.model_cfg, 'num_classes', 'N/A')}"
            )
            self.logger.info(f"model.head = {self.model.head}")

            for n, p in self.model.named_parameters():
                if "head" in n and "weight" in n:
                    self.logger.info(
                        f"{n}: shape={tuple(p.shape)}, "
                        f"mean={p.data.mean().item():.6e}, "
                        f"std={p.data.std().item():.6e}, "
                        f"absmax={p.data.abs().max().item():.6e}"
                    )
                    
    def fit(self):
        self.logger.info("Start fiting")
        self.check_resume()
        self.load_resume()

        start_time = time.time()

        start_epoch = max(self.config.train.start_epoch, self.epoch)
        last_loginfo = None

        for epoch in range(start_epoch, self.config.train.epochs):
            self.epoch = epoch
            isbest = False

            train_acc, _, train_loss = self.train_one_epoch(self.dataloader_train)
            tensorboard_log = {
                "loss": {"train_loss": float(train_loss)},
                "acc": {"train_bacc": float(train_acc)},
            }

            if epoch % self.config.train.val_freq == 0:
                val_acc, _, val_loss, loginfo = self.validate(self.dataloader_val)
                last_loginfo = loginfo

                tensorboard_log["loss"]["val_loss"] = float(val_loss)
                tensorboard_log["acc"]["val_bacc"] = float(val_acc)

                if val_acc > self.max_accuracy:
                    self.max_accuracy = val_acc
                    isbest = True
                    self.logger.info(f"Max accuracy: {self.max_accuracy:.3f}")
                    self.save_checkpoint(epoch, self.max_accuracy, loginfo, isbest)

            if epoch == self.config.train.epochs - 1:
                # If last epoch didn't run val, fallback to last_loginfo if present
                if last_loginfo is not None:
                    self.save_checkpoint(epoch, self.max_accuracy, last_loginfo, False)

            total_time = time.time() - start_time
            total_time_str = str(datetime.timedelta(seconds=int(total_time)))
            self.logger.info("Training time {}".format(total_time_str))

            self.fabric.log_dict(tensorboard_log, epoch)
            self.fabric.log("lr", self.optimizer.param_groups[-1]["lr"], epoch)

    def train_one_epoch(self, data_loader):
        self.model.train()

        num_steps = len(data_loader)
        batch_time = AverageMeter()
        loss_meter = AverageMeter()
        y_t, y_p = [], []
        norm_meter = AverageMeter()

        start = time.time()
        end = time.time()

        acc_steps = int(self.config.train.accumulation_steps)

        for idx, (samples, labels) in enumerate(data_loader):



            
            # labels_f = labels.float().view(-1, 1)  # [B,1]
            # logits = self.model(samples)  # [B,1]

            labels_f = labels.float().view(-1, 1)  # [B,1]

            # first-batch observation: feature stats before head
            m = self.model.module if hasattr(self.model, "module") else self.model
            feat = m.forward_features(samples).detach()

            logits = self.model(samples)  # [B,1]

            # ===== Observation batch 1: only print once at epoch 0, batch 0 =====
            if self.epoch == 0 and idx == 0 and self.fabric.is_global_zero:
                self.logger.info(f"logits.shape = {tuple(logits.shape)}")
                self.logger.info(f"labels_f.shape = {tuple(labels_f.shape)}")
                self.logger.info(
                    f"feature stats: mean={feat.mean().item():.6e}, "
                    f"std={feat.std().item():.6e}, "
                    f"absmax={feat.abs().max().item():.6e}"
                )
                self.logger.info(
                    f"logits stats: mean={logits.detach().mean().item():.6e}, "
                    f"std={logits.detach().std().item():.6e}, "
                    f"min={logits.detach().min().item():.6e}, "
                    f"max={logits.detach().max().item():.6e}"
                )
        
            # 1) logits 数值检查
            if not torch.isfinite(logits).all():
                self.logger.info(
                    f"NONFINITE logits | absmax={float(logits.detach().abs().max().item()):.6e}"
                )
                self.optimizer.zero_grad(set_to_none=True)
                continue
        
            l_absmax = float(logits.detach().abs().max().item())
            if l_absmax > 100:
                self.logger.info(f"ABNORMAL logits absmax={l_absmax:.3f}")
        
            # 2) 标准 accumulation 判定（避免 off-by-one）
            do_update = ((idx + 1) % acc_steps == 0)
        
            with self.fabric.no_backward_sync(self.model, enabled=not do_update):
                loss = self.criterion(logits.float(), labels_f.float())
                self.fabric.backward(loss)
        
            # 3) loss 非有限检查
            if not torch.isfinite(loss):
                self.logger.info("NONFINITE loss -> skip step")
                self.optimizer.zero_grad(set_to_none=True)
                continue
        
            if do_update:
                # 4) 更详细的梯度非有限定位
                bad_name = None
                bad_absmax = 0.0
                for n, p in self.model.named_parameters():
                    if p.grad is None:
                        continue
                    g = p.grad
                    if not torch.isfinite(g).all():
                        bad_name = n
                        bad_absmax = float(g.detach().abs().max().item())
                        break
        
                if bad_name is not None:
                    self.logger.info(
                        f"NONFINITE grad -> skip step | "
                        f"param={bad_name} grad_absmax={bad_absmax:.6e}"
                    )
                    self.optimizer.zero_grad(set_to_none=True)
                    continue
        
                # 5) 梯度裁剪
                if self.config.train.clip_grad:
                    grad_norm = self.fabric.clip_gradients(
                        self.model,
                        self.optimizer,
                        max_norm=self.config.train.clip_grad,
                        error_if_nonfinite=False,
                    )
                else:
                    grad_norm = get_grad_norm(self.model.parameters())
        
                self.optimizer.step()
                self.optimizer.zero_grad()

                if "plateau" not in type(self.lr_scheduler).__name__.lower():
                    self.lr_scheduler.step_update(self.epoch * num_steps + idx)

                norm_meter.update(float(grad_norm) if grad_norm is not None else 0.0)

            loss_meter.update(loss.item(), labels_f.size(0))
            batch_time.update(time.time() - end)
            end = time.time()

            probs = torch.sigmoid(logits.detach()).view(-1)
            preds = (probs >= float(self.config.train.thr)).long()
            y_t.append(labels.view(-1).long().detach())
            y_p.append(preds.detach())

        y_t = torch.cat(y_t, dim=0)
        y_p = torch.cat(y_p, dim=0)
        y_t_all = self.fabric.all_gather(y_t).reshape(-1).cpu().numpy()
        y_p_all = self.fabric.all_gather(y_p).reshape(-1).cpu().numpy()

        cm = confusion_matrix(y_t_all, y_p_all)
        acc = balanced_accuracy_score(y_t_all, y_p_all)

        pred_pos_rate = float((y_p_all == 1).mean())
        true_pos_rate = float((y_t_all == 1).mean())

        if "plateau" in type(self.lr_scheduler).__name__.lower():
            self.lr_scheduler.step(self.epoch, acc)

        lr = self.optimizer.param_groups[-1]["lr"]
        memory_used = torch.cuda.max_memory_allocated() / (1024.0 * 1024.0)
        etas = batch_time.avg * (num_steps - idx)
        self.logger.info(
            f"Train: [{self.epoch}/{self.config.train.epochs}]\t"
            f"eta {datetime.timedelta(seconds=int(etas))} lr {lr:.6f}\t"
            f"time {batch_time.val:.4f} ({batch_time.avg:.4f})\t"
            f"loss {loss_meter.val:.4f} ({loss_meter.avg:.4f})\t"
            f"bAcc {acc:.6f}\t"
            f"p1 {pred_pos_rate:.4f}\t"
            f"t1 {true_pos_rate:.4f}\t"
            f"grad_norm {norm_meter.val:.4f} ({norm_meter.avg:.4f})\t"
            f"mem {memory_used:.0f}MB"
        )
        epoch_time = time.time() - start
        self.logger.info(
            f"EPOCH {self.epoch} training takes {datetime.timedelta(seconds=int(epoch_time))}"
        )

        self.writer.add_text(
            "cm/train",
            f"#train\n{array_to_markdown(cm, self.row_name, self.row_name)}\n\n",
            self.epoch,
        )
        return acc, cm, loss_meter.avg

    @torch.no_grad()
    def validate(self, data_loader):
        self.model.eval()
        criterion = self.criterion

        batch_time = AverageMeter()
        loss_meter = AverageMeter()
        y_t, y_p = [], []
        logits_list = []
        all_feature_list = []

        end = time.time()
        for idx, (samples, labels) in enumerate(data_loader):
            labels_f = labels.float().view(-1, 1)

            m = self.model.module if hasattr(self.model, "module") else self.model
            feature = m.forward_features(samples).detach()

            logits = self.model(samples)  # [B,1]

            #打印 logits 的范围（判断是否 logit 爆炸）
            if not torch.isfinite(logits).all():
                self.logger.info(
                    f"NONFINITE logits | absmax={float(logits.detach().abs().max().item()):.6e}"
                )
                self.optimizer.zero_grad(set_to_none=True)
                continue
        
            l_absmax = float(logits.detach().abs().max().item())
            if l_absmax > 100:
                self.logger.info(f"ABNORMAL logits absmax={l_absmax:.3f}")

            loss = criterion(logits.float(), labels_f.float())

            loss_meter.update(loss.item(), labels_f.size(0))
            batch_time.update(time.time() - end)
            end = time.time()

            probs = torch.sigmoid(logits.detach()).view(-1)
            preds = (probs >= float(self.config.train.thr)).long()

            y_t.append(labels.view(-1).long().detach())
            y_p.append(preds.detach())
            logits_list.append(logits.view(-1).detach())
            all_feature_list.append(feature.detach())

        y_t = torch.cat(y_t, dim=0)
        y_p = torch.cat(y_p, dim=0)
        logits_all = torch.cat(logits_list, dim=0)
        all_feature = torch.cat(all_feature_list, dim=0)

        y_t_all = self.fabric.all_gather(y_t).reshape(-1).cpu().numpy()
        y_p_all = self.fabric.all_gather(y_p).reshape(-1).cpu().numpy()
        logits_np = self.fabric.all_gather(logits_all).reshape(-1).cpu().numpy()
        all_feature_np = self.fabric.all_gather(all_feature).flatten(0, 1).cpu().numpy()

        cm = confusion_matrix(y_t_all, y_p_all)
        acc = balanced_accuracy_score(y_t_all, y_p_all)

        pred_pos_rate = float((y_p_all == 1).mean())
        true_pos_rate = float((y_t_all == 1).mean())
        logits_mean = float(logits_np.mean())
        logits_std = float(logits_np.std())
        logits_min = float(logits_np.min())
        logits_max = float(logits_np.max())

        memory_used = torch.cuda.max_memory_allocated() / (1024.0 * 1024.0)
        self.logger.info(
            f"Val: [{self.epoch}/{self.config.train.epochs}]\t"
            f"time {batch_time.val:.4f} ({batch_time.avg:.4f})\t"
            f"loss {loss_meter.val:.4f} ({loss_meter.avg:.4f})\t"
            f"bAcc {acc:.6f}\t"
            f"p1 {pred_pos_rate:.4f}\t"
            f"t1 {true_pos_rate:.4f}\t"
            f"logit m {logits_mean:.3f} s {logits_std:.3f} "
            f"min {logits_min:.3f} max {logits_max:.3f}\t"
            f"mem {memory_used:.0f}MB"
        )

        loginfo = {
            "y_t": y_t_all,
            "y_p": y_p_all,
            "logits": logits_np,
            "all_feature": all_feature_np,
        }

        self.writer.add_text(
            "cm/val",
            f"#val\n{array_to_markdown(cm, self.row_name, self.row_name)}",
            self.epoch,
        )
        return acc, cm, loss_meter.avg, loginfo

    @torch.no_grad()
    def test(self):
        if self.config.model.resume:
            self.load_resume()
        else:
            raise ValueError("No checkpoint loaded for testing")

        self.logger.info("Start testing")
        acc, cm, loss, loginfo = self.validate(self.dataloader_test)
        self.logger.info(f"bAccuracy of the network on the test images: {acc:.3f}")
        self.logger.info(f"Confusion matrix: \n{cm}")
        self.logger.info(f"Loss: {loss:.3f}")

        np.savetxt(
            os.path.join(self.config.output, "prediction_result.csv"),
            np.concatenate(
                [loginfo["y_t"].reshape(-1, 1), loginfo["y_p"].reshape(-1, 1)], axis=1
            ),
            delimiter=",",
            fmt="%d",
        )

    def save_checkpoint(self, epoch, max_accuracy, loginfo, isbest=False):
        self.fabric.barrier()
        checkpoint_name = "best_ckpt.pth" if isbest else f"ckpt_epoch_{epoch}.pth"
        self.state.update({"epoch": epoch, "max_accuracy": max_accuracy})
        self.fabric.save(os.path.join(self.config.output, checkpoint_name), self.state)

        with self.fabric.rank_zero_first():
            plot_path_dir = os.path.join(
                self.config.output, f"best{epoch}_acc{max_accuracy:.3f}"
            )
            os.makedirs(plot_path_dir, exist_ok=True)

        with open(os.path.join(plot_path_dir, "loginfo.pkl"), "wb") as f:
            pickle.dump(loginfo, f)


if __name__ == "__main__":
    ClsTrainer()
