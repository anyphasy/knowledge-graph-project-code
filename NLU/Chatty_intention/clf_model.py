import os
import numpy as np
import pickle

class CLFModel():
    def __init__(self, model_save_path):
        # 加载训练好的id2label
        self.id2label = pickle.load(open(os.path.join(model_save_path, 'id2label.pkl'), 'rb'))
        #  加载训练好的vec
        self.vec = pickle.load(open(os.path.join(model_save_path, 'vec.pkl'), 'rb'))
        #  加载训练好的LR
        self.LR = pickle.load(open(os.path.join(model_save_path, 'LR.pkl'), 'rb'))
        #  加载训练好的gbdt
        self.gbdt = pickle.load(open(os.path.join(model_save_path, 'gbdt.pkl'), 'rb'))
    def predict(self, text):
        # 进行数据的处理，字符
        text = ' '.join(list(text.lower()))
        # 获得模型输入
        vector = self.vec.transform([text])
        # print(f'vector--》{vector}')
        # 将输入vector送入模型预测结果
        lr_pred = self.LR.predict_proba(vector)
        # print(f'lr_pred--》{lr_pred}')
        gbdt_pred = self.gbdt.predict_proba(vector)
        # print(f'gbdt_pred--》{gbdt_pred}')
        pred = np.argmax((lr_pred + gbdt_pred) / 2, axis=1)
        return self.id2label[pred[0]]
if __name__ == '__main__':
    model = CLFModel(model_save_path='save_model')
    print(f'model.id2label-->{model.id2label}')
    print(f'model.vec-->{model.vec}')
    text = '头疼该怎么治疗'
    result = model.predict(text)
    print(result)
