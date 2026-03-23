import os
import torch
import json

current_dir = os.path.dirname(os.path.abspath(__file__))

class Config(object):
    def __init__(self):
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        # self.device = 'mps'
        self.train_path = os.path.join(current_dir, 'data/train.txt')
        self.vocab_path = os.path.join(current_dir, 'vocab/vocab.txt')
        self.embedding_dim = 512
        self.epochs = 5
        self.batch_size = 8
        self.hidden_dim = 256
        self.lr = 2e-3
        self.dropout = 0.2
        self.model = "BiLSTM_CRF"
        self.tag2id = json.load(open(os.path.join(current_dir, 'data/tag2id.json')))

if __name__ == '__main__':
    conf = Config()
    print(conf.train_path)
    print(conf.tag2id)