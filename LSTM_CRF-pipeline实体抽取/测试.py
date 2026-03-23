from temp.a import *
import torch
import os
print(os.getcwd())
state_dict = torch.load('save_model/ai22_bilstm_crf_best.pth')
print(f'state_dict--》{state_dict}')
