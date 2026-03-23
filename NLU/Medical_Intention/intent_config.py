import torch
import os
current_dir = os.path.dirname(os.path.abspath(__file__))


class Config():
    def __init__(self):
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        # self.device = "mps"
        self.train_path = os.path.join(current_dir, 'data/train.csv')
        self.test_path = os.path.join(current_dir, 'data/test.csv')
        self.label_path = os.path.join(current_dir, 'data/label.txt')
        self.epochs = 10
        self.lr = 2e-5
        self.batch_size = 16
        self.max_len = 60
        self.num_class = 13
        self.bert_path = r"D:\pythoncode\基础4库学习\data\hugging_face_model\bert-base-chinese"


if __name__ == '__main__':
    conf = Config()
    print(conf.device)
    print(conf.epochs)
