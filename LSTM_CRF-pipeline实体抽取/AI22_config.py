import os
import torch
import json

# 尝试再当前目录下找到data文件夹
data_dir = os.path.join(os.path.dirname(__file__), 'data')
# print(f'{os.path.basename(__file__)}--》找data_dir--》{data_dir}')



class Config(object):
    def __init__(self):
        # 如果是windows或者linux电脑（使用GPU）
        # print(f'torch.cuda.is_available()--》{torch.cuda.is_available()}')
        # self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.device =  "cpu"
        # print(f'device--》{self.device}')
        # M1芯片及其以上的电脑（使用GPU）
        self.train_path = os.path.join(data_dir, 'train.txt')
        self.vocab_path = os.path.join(data_dir, 'vocab.txt')
        self.embedding_dim = 300
        self.epochs = 5
        self.batch_size = 16
        self.hidden_dim = 256
        self.lr = 2e-3 # crf的时候，lr可以小点，比如1e-3
        self.dropout = 0.2
        self.model = "BiLSTM_CRF" # 可以只用"BiLSTM"
        self.tag2id = json.load(open(os.path.join(data_dir, 'tag2id.json')))

if __name__ == '__main__':
    conf = Config()
    print(conf.train_path)
    print(conf.tag2id)
