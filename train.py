import hydra
import torch
from hydra.utils import instantiate
from omegaconf import OmegaConf

from src.datasets.data_utils import get_dataloaders
from src.model.decoding import CTCDecoder
from src.trainer import Trainer
from src.utils.init_utils import set_random_seed, setup_saving_and_logging


@hydra.main(version_base=None, config_path="src/configs", config_name="train_transformer")
def main(config):
    set_random_seed(config.trainer.seed)
    device = config.trainer.device
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"

    dataloaders, batch_transforms = get_dataloaders(config, device)
    model = instantiate(config.model).to(device)
    loss = instantiate(config.loss_function).to(device)
    metrics = instantiate(config.metrics)
    decoder = CTCDecoder(config.tokenizer_path, config.vocab_size)
    optimizer = instantiate(config.optimizer, params=model.parameters(), _convert_="all")
    lr_scheduler = instantiate(config.lr_scheduler, optimizer=optimizer)

    logger = setup_saving_and_logging(config)
    writer = instantiate(config.writer, logger, OmegaConf.to_container(config, resolve=True))
    logger.info("Model parameters: %s", sum(p.numel() for p in model.parameters()))

    feature_augment = instantiate(config.transforms.feature_augment)
    if feature_augment is not None:
        feature_augment = feature_augment.to(device)
    trainer = Trainer(
        model=model,
        criterion=loss,
        metrics=metrics,
        optimizer=optimizer,
        lr_scheduler=lr_scheduler,
        config=config,
        device=device,
        dataloaders=dataloaders,
        epoch_len=config.trainer.epoch_len,
        logger=logger,
        writer=writer,
        batch_transforms=batch_transforms,
        feature_augment=feature_augment,
        decoder=decoder,
    )
    trainer.train()


if __name__ == "__main__":
    main()
