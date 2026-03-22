import os
from utils import load_json, save_json


class DictLoader(object):
    def __init__(self, path):
        self._path = path
        self._data = {}

    def load(self):
        if self._data: return self._data
        self._data = load_json(self._path) if os.path.exists(self._path) else {}
        return self._data

    @property
    def data(self):
        return self.load()

    def update(self, new_data: dict):
        self._data = new_data

    def save(self, new_dict=None, sort_keys=True):
        if new_dict: self.update(new_dict)
        save_json(self._data, self._path, sort_keys)
