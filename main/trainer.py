from tqdm.auto import tqdm

class BaseTrainer:
    """
    Minimal trainer:
    - Train for max_epoch epochs
    - Validate each epoch
    - Log losses to logger (e.g., wandb wrapper)
    - Test once via test()
    """

    def __init__(self, policy, logger=None, max_epoch: int = 1):
        self.policy = policy
        self.logger = logger
        self.max_epoch = int(max_epoch)

    def train_epoch(self, dataloader, epoch: int):
        for _, model in self.policy.models['eval_models'].items():
            model.train()

        training_losses = {}
        for batch in tqdm(dataloader, desc=f"Training Epoch {epoch}"):
            loss_dict = self.policy.learn(batch)

            # initialize keys on first batch
            if not training_losses:
                training_losses = {k: [] for k in loss_dict.keys()}

            for k, v in loss_dict.items():
                training_losses[k].append(v)

        # average over batches
        return {k: sum(vs) / len(vs) for k, vs in training_losses.items()}

    def val_epoch(self, dataloader, epoch: int):
        for _, model in self.policy.models['eval_models'].items():
            model.eval()

        val_losses = {}
        for batch in tqdm(dataloader, desc=f"Validating Epoch {epoch}"):
            loss_dict = self.policy.validate(batch)

            if not val_losses:
                val_losses = {k: [] for k in loss_dict.keys()}

            for k, v in loss_dict.items():
                val_losses[k].append(v)

        return {k: sum(vs) / len(vs) for k, vs in val_losses.items()}

    def test_epoch(self, buffer):
        for _, model in self.policy.models['eval_models'].items():
            model.eval()
        return self.policy.test(buffer)

    def train(self, train_dataloader, val_dataloader):
        for epoch in range(1, self.max_epoch + 1):
            train_losses = self.train_epoch(train_dataloader, epoch)
            val_losses = self.val_epoch(val_dataloader, epoch)

            # log everything (train + val) if logger exists
            if self.logger is not None:
                self.logger.update({**train_losses, **val_losses})

        if self.logger is not None:
            if getattr(self.logger, "table", None) is not None:
                self.logger.update({"intermediate_plot": self.logger.table})
            self.logger.finish()

    def test(self, test_buffer):
        return self.test_epoch(test_buffer)


class Trainer(BaseTrainer):
    """
    Keeps your val_epoch logic that logs val_plots + val_losses to wandb logger.
    """
    def val_epoch(self, dataloader, epoch: int):
        for _, model in self.policy.models['eval_models'].items():
            model.eval()

        val_losses = {}
        val_plots = None

        for batch in tqdm(dataloader, desc=f"Validating Epoch {epoch}"):
            val_plots, val_loss = self.policy.validate(batch)

            if not val_losses:
                val_losses = {k: [] for k in val_loss.keys()}

            for k, v in val_loss.items():
                val_losses[k].append(v)

        val_losses = {k: sum(vs) / len(vs) for k, vs in val_losses.items()}

        # keep your wandb-logger behavior
        if self.logger is not None and self.logger.table is None:
            self.logger.init_table(val_plots)
        if self.logger is not None:
            self.logger.log_image_table(val_plots)

        return val_losses