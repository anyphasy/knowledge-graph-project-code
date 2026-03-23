# coding:utf-8
import torch
import os
import sys
current_dir = os.path.dirname(os.path.abspath(__file__))

class Config(object):
    def __init__(self):
        # self.device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
        self.device = 'cuda'
        # self.device = 'cpu'
        self.train_data_path = os.path.join(current_dir, "data/train.txt")
        self.test_data_path = os.path.join(current_dir, "data/test.txt")
        self.rel_data_path = os.path.join(current_dir, "data/relation2id.txt")
        self.embedding_dim = 128
        self.pos_dim = 32
        self.hidden_dim = 200
        self.epochs = 50
        self.batch_size = 32
        self.max_len = 70
        self.learning_rate = 1e-3

if __name__ == '__main__':
    conf = Config()
    print(conf.rel_data_path)
