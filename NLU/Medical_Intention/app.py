import time
import torch
import torch.optim as optim
import os
from model import *
from intent_config import *
from flask import Flask, request, jsonify
app = Flask(__name__)
conf = Config()

# 获取当前脚本所在目录
current_dir = os.path.dirname(os.path.abspath(__file__))
# 读取标签文件
label_path = os.path.join(current_dir, 'data', 'label.txt')
label_list = [line.strip() for line in open(label_path, 'r', encoding='utf-8')]
print(f'label_path--》{label_path}')
print(f'label_list--》{label_list}')
#获得id2label的字典
id2label = {idx: value for idx, value in enumerate(label_list)}
print(f'id2label--》{id2label}')

# 实例化模型
model = MyModel(bert_path=conf.bert_path, bert_hidden=768, tag_size=conf.num_class)
model_path = os.path.join(current_dir, 'save_model', 'AI22_last_model.pth')
print(f'model_path--》{model_path}')
model.load_state_dict(torch.load(model_path, map_location=conf.device))
model = model.to(conf.device)
# print(model)

def model2predict(sample, model):
    # 对数据进行处理
    inputs = tokenizer.encode_plus(sample,
                                   padding='max_length',
                                   truncation=True,
                                   max_length=60,
                                   return_tensors='pt')
    input_ids = inputs["input_ids"].to(conf.device)
    attention_mask = inputs["attention_mask"].to(conf.device)
    token_type_ids = inputs["token_type_ids"].to(conf.device)
    # 将数据送入模型
    model.eval()
    with torch.no_grad():
        logits = model(input_ids, attention_mask, token_type_ids) # [1, 13]
        # print(f'logits--》{logits}')
    # 将模型预测的结果归一化
    logits = torch.softmax(logits, dim=-1)
    # print(f'logits--》{logits}')
    # 取出预测概率最大值对应的索引
    # label_id = torch.argmax(logits, dim=-1)[0]
    value, idx = torch.topk(logits, k=1)
    # print(value.item())
    # print(idx.item())
    return {"name": id2label[idx.item()], "confidence": round(float(value.item()), 3)}


@app.route("/service/api/bert_intent_recognize", methods=["GET", "POST"])
def bert_intent_recognize():
    data = {"success": 0}
    result = None
    param = request.get_json()
    # print(f'param--》{param}')
    sample = param["text"]
    try:
        result = model2predict(sample, model)
        # print(f'result--》{result}')
        data["result"] = result
        data["success"] = 1
        # print(f'data-->{data}')
    except:
        print('模型有错误')

    return jsonify(data)


if __name__ == '__main__':
    app.run(host='0.0.0.0', port=6001)