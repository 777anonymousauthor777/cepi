import json
import logging
import os

import yaml


def get_obj_from_config_path(path: str):
    config_path = os.path.join(os.getenv("APP_CONF_DIR"), path)
    with open(config_path, "rb") as file:
        _obj = yaml.load(file, Loader=yaml.FullLoader)
    return _obj


def _get_config_path(suffix_path: str = "") -> str:
    _base_path = ""
    if "MY_HOME" in os.environ:
        _base_path = os.environ["MY_HOME"]
    else:
        logging.warning("MY_HOME not found in os env. base_path now is {}")
        _base_path = "/"
    return os.path.join(_base_path, "config", suffix_path)


def load_json(path, encoding="utf-8"):
    with open(path, "r", encoding=encoding) as file:
        output = json.load(file)

    return output


def load_txt(path, **kwargs):
    encoding = kwargs.get("encoding", "utf-8")
    with open(path, "r", encoding=encoding, **kwargs) as file:
        output = file.read()
    return output
