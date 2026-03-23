import torch
import torch.nn as nn
from TorchCRF import CRF
import os
import sys

# 添加项目根目录到 Python 路径


# 获取当前文件所在目录（model文件夹）
# current_file_path = os.path.abspath(__file__)
# current_dir = os.path.dirname(current_file_path)
# # 获取上级目录（LSTM_CRF文件夹）
# parent_dir = os.path.dirname(current_dir)
# print(f'parent_dir--》{parent_dir}')
# # 把utils文件夹加入搜索路径
# sys.path.append(os.path.join(parent_dir, "utils"))
# sys.path.append(parent_dir)


class NERLSTM_CRF(nn.Module):
    def __init__(self, embedding_dim, hidden_dim, dropout, word2id, tag2id):
        super().__init__()
        self.name = "BiLSTM_CRF"
        self.embedding_dim = embedding_dim
        self.hidden_dim = hidden_dim
        self.vocab_size = len(word2id) + 1
        self.tag_to_ix = tag2id
        self.tag_size = len(tag2id)

        self.word_embeds = nn.Embedding(self.vocab_size, self.embedding_dim)
        self.dropout = nn.Dropout(dropout)

        # CRF
        self.lstm = nn.LSTM(self.embedding_dim, self.hidden_dim // 2,
                            bidirectional=True, batch_first=True)

        self.hidden2tag = nn.Linear(self.hidden_dim, self.tag_size)
        self.crf = CRF(self.tag_size)

    def forward(self, x, mask):
        # 第一步：调用BiLSTM+linear的到发射分数结果
        outputs = self.get_lstm2linear(x)
        # 第二步： 进行掩码
        outputs = outputs * mask.unsqueeze(-1)
        # 第三步：维特比解码最优结果
        result = self.crf.viterbi_decode(outputs, mask)
        return result

    def log_likelihood(self, x, tags, mask):
        # 第一步：调用BiLSTM+linear的到发射分数结果
        outputs = self.get_lstm2linear(x)
        # 第二步： 进行掩码
        outputs = outputs * mask.unsqueeze(-1)
        # 第三步：送入CRF模型，计算损失值
        return -self.crf(outputs, tags, mask)

    def get_lstm2linear(self, x):
        embedding = self.word_embeds(x)
        outputs, hidden = self.lstm(embedding)
        outputs = self.dropout(outputs)
        outputs = self.hidden2tag(outputs)
        return outputs


if __name__ == '__main__':
    # 获取当前文件所在目录（model文件夹）
    current_file_path = os.path.abspath(__file__)
    current_dir = os.path.dirname(current_file_path)
    # 获取上级目录（LSTM_CRF文件夹）
    parent_dir = os.path.dirname(current_dir)
    # print(f'parent_dir--》{parent_dir}')
    # 把utils文件夹加入搜索路径
    sys.path.append(os.path.join(parent_dir, "utils"))
    sys.path.append(parent_dir)

    # print('sys.path--》', sys.path)
    # print()
    from AI22_config import Config  # 由sys.path.append(parent_dir)
    from AI22_common import build_data  # 由sys.path.append(os.path.join(parent_dir, "utils"))
    from AI22_dataloader import get_data

    datas, word2id = build_data()
    conf = Config()
    ner_lstm_crf = NERLSTM_CRF(conf.embedding_dim, conf.hidden_dim,
                               conf.dropout, word2id, conf.tag2id)
    print(ner_lstm_crf)
    train_dataloader, dev_dataloader = get_data()
    for x, y, attention in train_dataloader:
        mask = attention.to(torch.bool)
        result = ner_lstm_crf.log_likelihood(x, y, mask)
        print(f'result--》{result}')
        break
