# coding:utf-8
from model.AI22_bilstm_atten import *
from utils.AI22_data_loader import *
from utils.AI22_process import *
import torch
from tqdm import tqdm

conf = Config()

# 获取字典
word2id, id2word = get_word2id(conf.train_data_path)
vocab_size = len(word2id)
print(f'vocab_size-->{vocab_size}')
# vocab_size = 3868
pos_size = pos(9999)+1
print(f'pos_size-->{pos_size}')

print(f'relation2id-->{relation2id}')
tag_size = len(relation2id)
# 获得id2relation字典: 解码的时候使用
id2relation = {int(value): key for key, value in relation2id.items()}
print(f'id2relation-->{id2relation}')
# 加载测试集
_, test_dataloader = get_data_loader()
# 加载训练好的模型
model = BiLSTM_ATT(conf, vocab_size, pos_size, tag_size)
# 遍历model文件夹,取末尾数字最大的bin文件
model_path = './save_model/'
model_files = os.listdir(model_path)
model_files = [f for f in model_files if f.endswith('.bin')]
model_files.sort(key=lambda x: int(x.split('_')[-1].split('.')[0]))
latest_model = model_files[-1]
print(f'latest_model-->{latest_model}')

# 这里改成cpu的话,config里面也要改,因为在 AI22_data_loader.py 中，数据会被加载到了 conf.device 指定的设备
model.load_state_dict(torch.load(os.path.join(model_path, latest_model), 
map_location=conf.device))
model.to(conf.device)

print(model)

def model2predict():
    model.eval()
    with torch.no_grad():
        for sentence, pos1, pos2, labels, original_sequences, original_labels, original_entities in test_dataloader:
            logits = model(sentence, pos1, pos2)  # shape--> [64, 5]
            # print(f'logits-->{logits.shape}')
            preds = torch.argmax(logits, dim=-1).tolist()
            # print(f'preds-->{preds}')
            print(f'sentence-->{sentence.shape}')
            print(f'len(sentence)-->{len(sentence)}')
            for i in range(len(sentence)):  # 遍历每一个样本
                # 获取当前样本原始句子
                original_sentence = ''.join(original_sequences[i])
                # 获取当前样本真实的标签
                original_label = id2relation[original_labels[i]]
                # 获取当前样本的实体对
                entity = original_entities[i]
                # 获取当前样本预测的标签
                pred_label = id2relation[preds[i]]
                print('原始句子：', original_sentence)
                print('原始关系类别：', original_label)
                print('实体列表', entity)
                print('模型预测的关系类别：', pred_label)
                print('*' * 80)

if __name__ == '__main__':
    model2predict()