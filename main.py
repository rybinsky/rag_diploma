from omegaconf import DictConfig
import hydra
import logging

from rags import OpenAIEmbeddings


@hydra.main(config_path="config", config_name="rag", version_base="1.1")
def main(cfg: DictConfig) -> None:
    print(cfg)


if __name__ == "__main__":
    main()
