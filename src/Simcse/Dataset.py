from torch.utils.data import Dataset
from typing import List
from configs import MAXLEN


class TrainDataset(Dataset):
    def __init__(self, data: List, tokenizer):
        self.data = data
        self.tokenizer = tokenizer

    def __len__(self):
        return len(self.data)

    def text_2_id(self, text):
        return self.tokenizer([text[0], text[1], text[2]], max_length=MAXLEN, truncation=True, padding='max_length',
                              return_tensors='pt')

    def __getitem__(self, index: int):
        return self.text_2_id(self.data[index])


class TestDataset(Dataset):
    def __init__(self, data: List, tokenizer):
        self.data = data
        self.tokenizer = tokenizer

    def __len__(self):
        return len(self.data)

    def text_2_id(self, text):
        return self.tokenizer(text, max_length=MAXLEN, truncation=True, padding='max_length', return_tensors='pt')

    def __getitem__(self, index):
        line = self.data[index]
        return self.text_2_id([line[0]]), self.text_2_id([line[1]]), int(line[2])
