import json
import torch
from torch.utils.data import DataLoader, Dataset
from torch.nn.utils.rnn import pad_sequence
import os

import sys
# 获取当前文件所在目录（model文件夹）
# current_file_path = os.path.abspath(__file__)
# current_dir = os.path.dirname(current_file_path)
# # 获取上级目录（LSTM_CRF文件夹）
# parent_dir = os.path.dirname(current_dir)
# print(f'上上级目录路径:{parent_dir}')
# # 把utils文件夹加入搜索路径
# sys.path.append(os.path.join(parent_dir, "utils"))
# # sys.path.append(parent_dir)

# # 获取当前文件的绝对路径
# current_file_path = os.path.abspath(__file__)
# print(f"当前文件路径: {current_file_path}")

# # 获取当前文件所在的目录
# current_dir = os.path.dirname(os.path.abspath(__file__))
# print(f"当前文件夹路径: {current_dir}")
# print(f'{os.path.basename(__file__)} sys.path--》', sys.path)
# if __name__ == '__main__':
#     #直接执行时，使用绝对导入
#     from AI22_common import *
# else:
#     # 这种情况需要在AI22_train.py执行,需要再"AI22_common"前加点号
#     # 但是加点号在AI22_dataloader.py执行会报错,所以用if else区分
#     # 作为包导入时，使用相对导入
#     from .AI22_common import *

from AI22_common import build_data, conf



datas, word2id = build_data()


# print(f'样本数量--->{len(datas)}')
# print(f'word2id--->{word2id}')

# 自定义Dataset类

class NERDataset(Dataset):
    def __init__(self, datas):
        super().__init__()
        self.datas = datas

    def __len__(self):
        return len(self.datas)

    def __getitem__(self, item):
        x = self.datas[item][0]
        y = self.datas[item][1]
        return x,  y


def collate_fn(batch):
    # print(f'batch-->{len(batch)}')
    # print(f'batch[0]-->{batch[0][0]}')
    # print(f'batch[0]-->{batch[0][1]}')
    x_train = [torch.tensor([word2id[word] for word in data[0]]) for data in batch]
    y_train = [torch.tensor([conf.tag2id[tag] for tag in data[1]])for data in batch]
    # 对x_train进行句子长短补齐
    x_tensor = pad_sequence(x_train, batch_first=True, padding_value=0)
    # print(f'x_tensor--》{x_tensor.shape}')
    # 对y_train进行标签长短补齐
    y_tensor = pad_sequence(y_train, batch_first=True, padding_value=conf.tag2id['O'])
    # print(f'y_tensor--》{y_tensor.shape}')

    attention_mask = (x_tensor != 0).long()
    return x_tensor, y_tensor, attention_mask

def get_data():
    # 实例化训练Dataset对象
    train_dataset = NERDataset(datas[:6200])
    # 实例化训练集的dataloader
    train_dataloader = DataLoader(dataset=train_dataset,
                                  batch_size=conf.batch_size,
                                  collate_fn=collate_fn,
                                  drop_last=True)

    # 实例化验证Dataset对象
    dev_dataset = NERDataset(datas[6200:])
    # 实例化训练集的dataloader
    dev_dataloader = DataLoader(dataset=dev_dataset,
                                batch_size=conf.batch_size,
                                collate_fn=collate_fn,
                                drop_last=True)
    return train_dataloader, dev_dataloader


if __name__ == '__main__':
    ...
    # train_dataloader, dev_dataloader = get_data()
    # for x, y, attention in train_dataloader:
    #     print(f'x--{x.shape}')
    #     print(f'y--{y.shape}')
    #     print(f'attention--{attention.shape}')
    #     break
