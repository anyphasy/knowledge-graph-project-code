# coding:utf-8
import os
from torch.utils.data import DataLoader, Dataset
from utils.AI22_process import *
import torch

word2id, id2word = get_word2id(conf.train_data_path)
# 自定义Dataset类
class ReDataset(Dataset):
    def __init__(self, data_path):
        self.data = get_txt_data(data_path)

    def __len__(self):
        return len(self.data[0])

    def __getitem__(self, item):
        sequence = self.data[0][item]
        label = int(self.data[1][item])
        positione1 = self.data[2][item]
        positione2 = self.data[3][item]
        entity = self.data[4][item]
        return sequence, label, positione1, positione2, entity

def test_dataset():
    train_dataset = ReDataset(conf.train_data_path)
    print(train_dataset[0][0])
    print(train_dataset[0][1])
    print(train_dataset[0][2])
    print(train_dataset[0][3])
    print(train_dataset[0][4])

def collate_fn(batch):
    # print(f'batch-->长度{len(batch)}')
    sequences = [data[0] for data in batch]
    labels = [data[1] for data in batch]
    positionE1 = [data[2] for data in batch]
    positionE2 = [data[3] for data in batch]
    entities = [data[4] for data in batch]
    # print(f'positionE1-->{positionE1}')
    # print(f'entities-->{entities}')
    sequences_ids = []
    for sequence in sequences:
        # print(f'sequence--》{sequence}')
        ids = sent_padding(sequence, word2id)
        sequences_ids.append(ids)
    # print(f'sequences_ids--》{sequences_ids}')
    positionE1_ids = []
    positionE2_ids = []
    for position1 in positionE1:
        ids1 = position_padding(position1)
        positionE1_ids.append(ids1)
    for position2 in positionE2:
        ids2 = position_padding(position2)
        positionE2_ids.append(ids2)
    # print(f'positionE1_ids--》{positionE1_ids}')
    # print(f'positionE2_ids--》{positionE2_ids}')
    datas_tensor = torch.tensor(sequences_ids,
                                dtype=torch.long,
                                device=conf.device)

    positionE1_tensor = torch.tensor(positionE1_ids,
                                     dtype=torch.long,
                                     device=conf.device)

    positionE2_tensor = torch.tensor(positionE2_ids,
                                     dtype=torch.long,
                                     device=conf.device)

    labels_tensor = torch.tensor(labels,
                                 dtype=torch.long,
                                 device=conf.device)

    return datas_tensor, positionE1_tensor, positionE2_tensor, labels_tensor, sequences, labels, entities


def get_data_loader():
    train_dataset = ReDataset(conf.train_data_path)

    train_dataloader = DataLoader(dataset=train_dataset,
                                  batch_size=conf.batch_size,
                                  collate_fn=collate_fn,
                                  drop_last=True)

    test_dataset = ReDataset(conf.test_data_path)

    test_dataloader = DataLoader(dataset=test_dataset,
                                  batch_size=conf.batch_size,
                                  collate_fn=collate_fn,
                                  drop_last=True)
    return train_dataloader, test_dataloader
if __name__ == '__main__':
    train_dataloader, test_dataloader = get_data_loader()
    for input, pos1, pos2, labels, _, _, _ in train_dataloader:
        print(f'input--》{input}')
        print(f'pos1--》{pos1.shape}')
        print(f'pos2--》{pos2.shape}')
        print(f'labels--》{labels.shape}')
        break