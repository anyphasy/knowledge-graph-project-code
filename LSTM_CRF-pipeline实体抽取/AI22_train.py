import time
import sys
import os
# print('sys.path--》', sys.path)
# 追加utils路径
# print(f'当前文件夹路径--》{current_dir}')

current_dir = os.path.dirname(os.path.abspath("__file__"))
sys.path.append(os.path.join(current_dir, 'utils'))
# print('sys.path--》', sys.path)
import torch
import torch.nn as nn
import torch.optim as optim
from model.AI22_BILSTM import *
from model.AI22_BiLSTM_CRF import *
from utils.AI22_dataloader import *
from tqdm import tqdm
# classification_report可以导出字典格式，修改参数：output_dict=True，可以将字典在保存为csv格式输出
from sklearn.metrics import precision_score, recall_score, f1_score, classification_report
from AI22_config import *
conf = Config()
print('device--》', conf.device)


# sys.exit(0)
# print(f'当前文件夹路径--》{os.getcwd()}')


def model2train():
    # 1.获取数据
    train_dataloader, dev_dataloader = get_data()

    # 2.实例化模型
    models = {"BiLSTM": NERBiLSTM,
              "BiLSTM_CRF": NERLSTM_CRF}

    model = models[conf.model](
        conf.embedding_dim, conf.hidden_dim, conf.dropout, word2id, conf.tag2id)
    model = model.to(conf.device)

    print(model)
    # 3. 实例化损失函数对象
    cel = nn.CrossEntropyLoss()

    # 4.实例化优化器
    optimer = optim.Adam(model.parameters(), lr=conf.lr)

    # 5.开始计时
    start_time = time.time()
    # conf.epochs = 1
    print('conf.model--》', conf.model)
    
    # 6.开始训练
    if conf.model == "BiLSTM":
        f1_score = -1000
        for epoch in range(conf.epochs):
            model.train()
            for index, (input, labels, mask) in enumerate(tqdm(train_dataloader,
                                                               desc='BiLSTM训练')):
                x = input.to(conf.device)
                y = labels.to(conf.device)
                # print(f'y--->{y.shape}')
                mask = mask.to(conf.device)
                # 将x和mask送入BiLSTM模型中得到预测结果
                logits = model(x, mask)
                # print(f'logits--》{logits.size()}')
                pred = logits.view(-1, len(conf.tag2id))
                # print(f'pred--》{pred.shape}')
                # print(f'y.view(-1)--》{y.view(-1).shape}')
                loss = cel(pred, y.view(-1))
                # print(f'loss--》{loss}')
                # 梯度清零
                optimer.zero_grad()
                # 反向传播
                loss.backward()
                # 梯度更新
                optimer.step()
                if index % 200 == 0:
                    print('epoch:%04d,------------loss:%f' %
                          (epoch, loss.item()))

            # 模型的验证
            precision, recall, f1, report = model2dev(
                dev_dataloader, model, cel)
            if f1 > f1_score:
                f1_score = f1
                torch.save(model.state_dict(),os.path.join(current_dir,
                           'save_model/ai22_bilstm_best.pth'))
                print(report)
        end_time = time.time()
        print(f'BiLSTM训练总时间--》{end_time-start_time}')
    elif conf.model == 'BiLSTM_CRF':
        f1_score = -1000
        for epoch in range(conf.epochs):
            model.train()
            for index, (input, labels, mask) in enumerate(tqdm(train_dataloader, desc='BiLSTM-CRF训练')):
                x = input.to(conf.device)
                y = labels.to(conf.device)
                # print(f'y--->{y.shape}')
                # 这里的mask需要提前转换为bool类型
                mask = mask.to(torch.bool).to(conf.device)
                # 数据送入模型，得到损失值
                loss = model.log_likelihood(x, y, mask).mean()
                # 梯度清零
                optimer.zero_grad()
                # 反向传播
                loss.backward()
                # 梯度更新
                torch.nn.utils.clip_grad_norm_(
                    parameters=model.parameters(), max_norm=10)
                optimer.step()
                if index % 200 == 0:
                    print('epoch:%04d,------------loss:%f' %
                          (epoch, loss.item()))
                # break

                # 模型的验证
            precision, recall, f1, report = model2dev(dev_dataloader, model)

            if f1 > f1_score:
                f1_score = f1
                torch.save(model.state_dict(),os.path.join(current_dir,
                           'save_model/ai22_bilstm_crf_best.pth'))
                print(f'report-->{report}')
        end_time = time.time()
        # 转为x分x秒格式
        train_time = time.strftime("%M分%S秒", time.gmtime(end_time - start_time))
        print(f'BILSTM_CRF训练总时间--》{train_time}')


def model2dev(dev_iter, model, cel=None):
    '''
    dev_iter:验证集迭代器
    model：模型
    cel:交叉熵损失函数对象，默认值为None
    '''
    avg_loss = 0
    preds, golds = [], []
    model.eval()  # 评估模式
    desc = 'BiLSTM验证' if model.name == 'BiLSTM' else 'BiLSTM-CRF验证'
    for index, (input, labels, mask) in enumerate(tqdm(dev_iter, desc=desc)):
        x = input.to(conf.device)
        y = labels.to(conf.device)
        # print(f'y--->{y.shape}')
        mask = mask.to(conf.device)
        predict = []
        if model.name == 'BiLSTM':
            # 将x和mask送入BiLSTM模型中得到预测结果
            logits = model(x, mask)
            # print(f'logits-->{logits.shape}')
            predict = torch.argmax(logits, -1).tolist()
            # print(f'predict-->{predict}')
            pred = logits.view(-1, len(conf.tag2id))
            # print(f'pred--》{pred.shape}')
            # print(f'y.view(-1)--》{y.view(-1).shape}')
            loss = cel(pred, y.view(-1))
            avg_loss += loss.item()
        elif model.name == 'BiLSTM_CRF':
            mask = mask.to(torch.bool)
            predict = model(x, mask)
            loss = model.log_likelihood(x, y, mask).mean()
            avg_loss += loss.item()
        # 获取非0元素
        # print(f'input-——》{input}')
        # print('*'*80)
        length = []
        for value in input:
            # print(f'value--》{value}')
            tmp = []
            for j in value:
                if j.item() > 0:
                    tmp.append(j.item())
            length.append(tmp)
        # print(f'去除完padding的真实数据--》{leng}')

        # 取出预测的真实句子长度的标签结果
        for idx, value in enumerate(predict):
            preds.extend(value[:len(length[idx])])

        # 提取真实长度的真实标签
        for index, i in enumerate(labels.tolist()):
            golds.extend(i[:len(length[index])])
        # break
    
    avg_loss /= len(dev_iter)
    # print(f'preds--》{len(preds)}')
    # print(f'golds--》{len(golds)}')
    # 计算指标
    precision = precision_score(golds, preds, average='macro')
    recall = recall_score(golds, preds, average='macro')
    f1 = f1_score(golds, preds, average='macro')
    report = classification_report(golds, preds)
    return precision, recall, f1, report


if __name__ == '__main__':
    model2train()