import json

import hydra
import torch
from hydra.utils import instantiate

from src.datasets.data_utils import get_dataloaders
from src.trainer import Inferencer
from src.utils.init_utils import set_random_seed
from src.utils.io_utils import ROOT_PATH


@hydra.main(version_base=None, config_path="src/configs", config_name="inference")
def main(config):
    set_random_seed(config.inferencer.seed)
    device = config.inferencer.device
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"

    dataloaders, _ = get_dataloaders(config, device)
    model = instantiate(config.model).to(device)
    save_path = ROOT_PATH / "data" / "saved" / config.inferencer.save_path
    save_path.mkdir(exist_ok=True, parents=True)

    decoder_options = {"model": model} if "beam_size" in config.decoder else {}
    decoder = instantiate(config.decoder, **decoder_options)
    inferencer = Inferencer(
        model=model,
        config=config,
        device=device,
        dataloaders=dataloaders,
        save_path=save_path,
        metrics=instantiate(config.metrics),
        decoder=decoder,
    )
    results = inferencer.run_inference()
    report = json.dumps(results, indent=2)
    (save_path / "metrics.json").write_text(report + "\n", encoding="utf-8")
    print(report)


if __name__ == "__main__":
    main()
