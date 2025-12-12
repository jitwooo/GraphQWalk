from utils import rw_dir
from datetime import datetime as dt
import logging


def get_logger(experiment_name, log_name=""):
    logger = logging.getLogger(log_name)
    logger.setLevel(logging.DEBUG)
    test_format = logging.Formatter("[%(asctime)s][line %(lineno)d][%(levelname)s]: %(message)s")
    file_name = rw_dir.log_file_path(experiment_name, dt.now().strftime("%Y-%m-%d-%H-%M-%S__" + log_name + ".log"))
    test_handler = logging.FileHandler(filename=file_name, mode='a+', encoding='utf-8')
    test_handler.setFormatter(test_format)
    test_handler.setLevel(logging.INFO)
    logger.addHandler(test_handler)
    return logger
