# -*-coding:utf-8-*-
from model.AI22_bistm_atten import *
from utils.AI22_data_loader import *
from utils.AI22_process import *
import torch
import torch.nn as nn
import torch.optim as optim
import time
from tqdm import tqdm
from AI22_config import *

def train(conf, vocab_size, pos_size, tag_size):
    # 1.加载数据集
    train_dataloader, test_dataloader = get_data_loader()
    # 2. 实例化模型
    model = BiLSTM_ATT(conf, vocab_size, pos_size, tag_size).to(conf.device)
    # 3. 实例化优化器
    optimizer = optim.Adam(model.parameters(), lr=conf.learning_rate)
    # 4.实例化损失函数对象
    entropy = nn.CrossEntropyLoss()
    # 5. train()
    model.train()
     # 6. 定义打印日志的参数
    start_time = time.time()
    # 7.开始训练
    for epoch in range(conf.epochs):
        # 每个epoch开始时重置累积变量
        epoch_train_loss = 0  # 当前epoch的损失
        epoch_train_acc = 0  # 当前epoch的准确率
        epoch_iter_num = 0  # 当前epoch的迭代次数
        epoch_sample = 0 # 当前epoch的样本数
        
        for setence, pos1, pos2, labels, _, _, _ in train_dataloader:
            # print(f'labels--》{labels}')
            # 将数据送入模型得到预测的结果--。【batch_size, tag_size】
            logits = model(setence, pos1, pos2)
            # print(f'logits--》{logits.shape}')
            # 计算损失
            loss = entropy(logits, labels)
            # 梯度清零
            optimizer.zero_grad()
            # 反向传播
            loss.backward()
            # 梯度更新
            optimizer.step()
            # 累加损失
            epoch_train_loss += loss.item()
            # 训练迭代次数
            epoch_iter_num += 1
            # 计算一个批次当中预测正确的样本个数
            # print(torch.argmax(logits, dim=-1))
            preds = torch.argmax(logits, dim=-1)
            # print(preds == labels)
            epoch_train_acc += sum(preds == labels).item()
            # 已经训练的样本总数
            epoch_sample += labels.size(0)
            # 每25次训练，打印日志
            if epoch_iter_num % 25 == 0:
                tmploss = epoch_train_loss / epoch_iter_num
                tmpacc = epoch_train_acc / epoch_sample
                end_time = time.time()
                # 换成f-string格式化输出
                # 时间化为x分x秒的格式
                print(f'轮次: {epoch + 1}, 损失: {tmploss:.6f}, \
                时间: {int(end_time - start_time) // 60}分{int(end_time - start_time) % 60}秒, 准确率: {tmpacc:.3f}')
        if epoch % 10 == 0:
            torch.save(model.state_dict(), './save_model/ai22_new_model_%d.bin' % epoch)

if __name__ == '__main__':
    conf = Config()
    word2id, id2word = get_word2id(datapath=conf.train_data_path)
    vocab_size = len(word2id)
    pos_size = 143
    print(f'relation2id--》{relation2id}')
    tag_size = len(relation2id)
    train(conf, vocab_size, pos_size, tag_size)


