import logging
import warnings


def setup_logging():

    warnings.filterwarnings("ignore")

    logging.getLogger("hydra").setLevel(logging.CRITICAL)
    logging.getLogger("hydra.core").setLevel(logging.CRITICAL)

    logging.getLogger().handlers.clear()

    logger = logging.getLogger("main")
    logger.setLevel(logging.INFO)

    handler = logging.StreamHandler()
    handler.setFormatter(logging.Formatter(
        "%(asctime)s - %(name)s - %(levelname)s - %(message)s"
    ))

    logger.addHandler(handler)
    logger.propagate = False

    return logger
