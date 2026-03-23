# coding:utf8
import torch
import torch.nn as nn
import torch.nn.functional as F

class BiLSTM_ATT(nn.Module):
    def __init__(self, conf, vocab_size, pos_size, tag_size):
        super().__init__()
        self.batch = conf.batch_size
        self.device = conf.device
        self.vocab_size = vocab_size
        self.embedding_dim = conf.embedding_dim
        self.hidden_dim = conf.hidden_dim
        # pos_size代表位置长度大小
        self.pos_size = pos_size
        self.pos_dim = conf.pos_dim
        # tag_size：关系类型的总数
        self.tag_size = tag_size
        # 定义wordEmbedding层
        self.word_embed = nn.Embedding(self.vocab_size, self.embedding_dim)
        # 定义PositionE1--Embedding层
        self.position1_embed = nn.Embedding(self.pos_size, self.pos_dim)
        # 定义PositionE2--Embedding层
        self.position2_embed = nn.Embedding(self.pos_size, self.pos_dim)
        # 定义BiLSTM层
        self.lstm = nn.LSTM(input_size=self.embedding_dim+self.pos_dim*2,
                            hidden_size=self.hidden_dim//2,
                            bidirectional=True)
        # 定义输出层：
        self.out = nn.Linear(self.hidden_dim, self.tag_size)

        # 定义dropout层
        self.dropout1 = nn.Dropout(p=0.2)
        self.dropout2 = nn.Dropout(p=0.2)
        self.dropout3 = nn.Dropout(p=0.2)

        # 定义计算注意力的权重矩阵，这个矩阵代表的是K
        self.atten = nn.Parameter(torch.randn(self.batch, 1, self.hidden_dim, device=conf.device))

    def init_lstmHidden(self):
        h0 = torch.randn(2, self.batch, self.hidden_dim//2, device=self.device)
        c0 = torch.randn(2, self.batch, self.hidden_dim//2, device=self.device)
        return h0, c0

    def attention(self, H):
        # H-->[4, 200, 70]
        M = F.tanh(H)
        # self.atten->[4, 1, 200] * H-->[4, 200, 70]-->a[4, 1, 70]
        a = F.softmax(torch.bmm(self.atten, M), dim=-1)
        a = torch.transpose(a, 1, 2) # a-->[4, 70, 1]代表每个单词都赋予权重
        return torch.bmm(H, a)

    def forward(self, sentence, pos1, pos2):
        # sentence, pos1, pos2-->shape-->[4, 70]
        # 先初始化Bilstm的输入ho,co
        hidden = self.init_lstmHidden()
        # 分别得到wordEmbedding，pos1Embedding, pos2Embedding
        word_embedding = self.word_embed(sentence) # [4,70, 128]
        pos1_embedding = self.position1_embed(pos1) # [4,70, 32]
        pos2_embedding = self.position2_embed(pos2) # [4,70, 32]

        # 合并上述的wordEmbedding，pos1Embedding, pos2Embedding得到input-->[4, 70, 192]
        input = torch.cat((word_embedding, pos1_embedding, pos2_embedding), dim=2)
        # 将数据送入BiLSTM模型，但是因为BiLSTM在实例化的时候默认batch_first=False,因此，input需要转置
        input = self.dropout1(input)
        input = torch.transpose(input, 1, 0) # shape-->[70, 4, 192]
        lstm_out, hn = self.lstm(input, hidden) #lstm_out-->shape-->[70, 4, 200]
        # print(f'lstm_out--》{lstm_out.shape}')
        # 先将BiLSTM模型进行dropout
        lstm_out = self.dropout2(lstm_out)
        # 再进行转置，
        lstm_out = torch.permute(lstm_out, (1, 2, 0))
        # print(f'lstm_out---》{lstm_out.shape}')
        # 进行注意力的计算:atten_out--->[4, 200, 1]
        atten_out = F.tanh(self.attention(lstm_out))
        #  对atten_out进行dropout,再降维：【4，200】
        atten_out = self.dropout3(atten_out).squeeze()
        # atten_out送入输出层
        result = self.out(atten_out)
        return result

if __name__ == '__main__':
    from AI22_config import *
    from AI22_process import *
    from AI22_data_loader import  *
    conf = Config()
    word2id, id2word = get_word2id(datapath=conf.train_data_path)
    vocab_size = len(word2id)
    pos_size = 143
    print(f'relation2id--》{relation2id}')
    tag_size = len(relation2id)
    bl = BiLSTM_ATT(conf, vocab_size, pos_size, tag_size)
    bl.to(conf.device)
    train_dataloader, test_dataloader = get_data_loader()
    for setence, pos1, pos2, labels, _, _, _ in train_dataloader:
        print(bl(setence, pos1, pos2).shape)
