import torch
import torch.nn as nn


# 定义只有BiLSTM实现NER任务的模型
class NERBiLSTM(nn.Module):
    def __init__(self, embed_dim, hidden_dim, dropout_p, word2id, tag2id):
        super().__init__()
        # 定义name属性
        self.name = "BiLSTM"
        # 词嵌入纬度
        self.embed_dim = embed_dim

        # BiLSTM模型的隐藏层输出纬度
        self.hidden_dim = hidden_dim

        # word2id：单词表，获得单词的总个数
        self.vocab_size = len(word2id) + 1

        # tag2id：标签字典，获得标签的总个数
        self.tag_size = len(tag2id)

        # 定义Embedding层
        self.embed = nn.Embedding(self.vocab_size, self.embed_dim)
        # 定义BiLSTM层
        self.lstm = nn.LSTM(self.embed_dim, self.hidden_dim//2,
                            bidirectional=True, batch_first=True)

        self.dropout = nn.Dropout(dropout_p)

        # 定义输出层
        self.linear = nn.Linear(self.hidden_dim, self.tag_size)

    def forward(self, x, mask):
        # mask-->shape【4, 78】
        # 1.将x送入embedding层：x-->shape【4, 78】-->embedding-->【4,78,300】
        embed_x = self.embed(x)
        # 2. 将embed_x送入双向LSTM:x-->shape【4,78,300】-->BiLSTM-->【4,78,256】
        output, hidden = self.lstm(embed_x)
        # 3. 将output结果进行掩码(忽略padding的影响)
        output_mask = output * mask.unsqueeze(-1)
        # print(f'output_mask--》{output_mask}')
        # 4. 将output_mask进行随机失活
        dropout_out = self.dropout(output_mask)
        # 5. 送入输出层得到预测分数
        result = self.linear(dropout_out)
        return result


if __name__ == '__main__':
    from AI22_config import *
    from AI22_common import *
    from AI22_dataloader import *
    datas, word2id = build_data()
    conf = Config()
    ner_lstm = NERBiLSTM(conf.embedding_dim, conf.hidden_dim,
                         conf.dropout, word2id, conf.tag2id)
    train_dataloader, dev_dataloader = get_data()
    for x, y, attention in train_dataloader:
        result = ner_lstm(x, attention)
        print(f'result--》{result.shape}')
        break