from omegaconf import DictConfig
import hydra
import logging




@hydra.main(config_path="config", config_name="create_frames", version_base="1.3")
def main(cfg: DictConfig) -> None:
    pass


if __name__ == "__main__":
    main()
