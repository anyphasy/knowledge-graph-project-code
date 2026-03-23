import torch
import torch.nn as nn
import torch.optim as optim
from model.AI22_BILSTM import *
from model.AI22_BiLSTM_CRF import *
from tqdm import tqdm
from utils.AI22_common import *
from AI22_config import *
# 打印当前文件夹
current_dir = os.path.dirname(os.path.abspath(__file__))
print(f'{__file__}的当前文件夹路径--》{current_dir}')
conf = Config()
_, word2id = build_data()
# 实例化模型
models = {'BiLSTM': NERBiLSTM,
          'BiLSTM_CRF': NERLSTM_CRF}
model = models[conf.model](conf.embedding_dim, conf.hidden_dim, conf.dropout, word2id, conf.tag2id)

# 获取当前文件夹路径
current_dir = os.path.dirname(os.path.abspath(__file__))
print(f'{__file__}的当前文件夹路径--》{current_dir}')
# 加载已经训练好的模型的参数
model.load_state_dict(torch.load(os.path.join(current_dir, 'save_model/ai22_bilstm_crf_best.pth')))
print(f'model--》{model}')
# sys.exit(0)
# 获得id2tag的字典
id2tag = {value: key for key, value in conf.tag2id.items()}
print(f'id2tag--》{id2tag}')


# 定义模型的预测函数
def model2test(sample: str):
    print(f'sample--》{sample}')
    x = []
    # 将sample字符串的每一个token都要转换为id的形式，但是如果token不在word2id里面的话，变成UNK
    for token in sample:
        if token not in word2id:
            token = 'UNK'
        x.append(word2id[token])
    print(f'x--->{x}')
    x_tensor = torch.tensor([x], dtype=torch.long)
    mask = (x_tensor != 0).long()
    print(f'mask--》{mask}')
    print(f'x_tensor--》{x_tensor.shape}')
    model.eval()
    with torch.no_grad():
        if model.name == 'BiLSTM':
            logits = model(x_tensor, mask)

            # 找到预测值
            predicts = torch.argmax(logits, dim=-1)[0]
            tags = [id2tag[i.item()] for i in predicts]
        elif model.name == 'BiLSTM_CRF':
            predicts = model(x_tensor, mask)
            print(f'predicts--》{predicts}')
            tags = [id2tag[i] for i in predicts[0]]
            print(f'tags--》{tags}')
        chars = [char for char in sample]
        assert len(chars) == len(tags)
        result = extract_entities(chars, tags)
        return result

def  extract_entities(chars, tags):
    entites = []
    entity = []
    entity_type = None
    for word, tag in zip(chars, tags):
        if tag.startswith('B-'):
            if entity:
                entites.append((entity_type, ''.join(entity)))
                entity = []
            # print(f'word--》{word}')
            # print(f'tag--》{tag}')
            # 获取实体类型
            entity_type = tag.split('-')[-1]
            # print(f'entity_type--》{entity_type}')
            entity.append(word)
            # print(f'entity--》{entity}')
        elif tag.startswith('I-') and entity:
            entity.append(word)
        else:
            if entity:
                entites.append((entity_type, ''.join(entity)))
                entity = []
                entity_type = None

        # 如果最后一个实体没有保存，手动保存
    if entity:
        entites.append((entity_type, ''.join(entity)))

    return {entity: entity_type for entity_type, entity in entites}

if __name__ == '__main__':
    result = model2test(sample='小明的父亲患有冠心病糖尿病')
    print(result)