import torch
import torch.nn as nn
from numpy import dtype
from torch.nn import functional as F
#参数
batch_size = 3
block_size = 4
n_embd = 3
#随机种子
torch.manual_seed(1337)
file_name = "myhonglou.txt"
device = "cuda" if torch.cuda.is_available() else "cpu"

#数据预处理——————————————————————————————-----------------------------------------
with open(file_name,'r',encoding='utf-8') as f :
    text = f.read()
#有序、不重复的列表
chars = sorted(list(set(text)))
vocab_size = len(chars)
#字符和整数之间的投影
stoi = {ch:i for i,ch in enumerate(chars)}#字符到整数
itos = {i:ch for i,ch in enumerate(chars)}#整数到字符
encode = lambda str1:[stoi[c] for c in str1]#编码,把字符串转化为数字串
decode = lambda list1:"".join([itos[i] for i in list1])#解码，把数字串转化为字符串

#训练、验证分组
data = torch.tensor(encode(text),dtype=torch.long)#用整数表示字符
n = int(0.9*len(data))#前百分之九十用于训练
train_data = data[:n]
val_data = data[n:]
print(f"文件{file_name}读取完成")

def get_batch(split):
    data = train_data if split == "train" else val_data
    ix = torch.randint(len(data) - block_size,(batch_size,))
    x = torch.stack([data[i:i+block_size] for i in ix])#输入值batch
    y = torch.stack([data[i+1:i+block_size+1] for i in ix])#x向后移一个字符
    x,y = x.to(device),y.to(device)
    return x,y
#模型------------------------------------------------------------------------
class LanguageModel(nn.Module):
    def __init__(self):
        super().__init__()
    def forward(self,index,targets = None):
        #B = batch_size , T = block_size 数据为token形式
        B,T = index.shape
        random_tensor = torch.rand(B,T,vocab_size)
        #正则化
        logits = random_tensor/random_tensor.sum(dim=-1,keepdim=True)
        #损失函数
        loss = None
        return logits,loss







x,y = get_batch("train")
print(x)
model = LanguageModel()
model = model.to(device)
output = model(x)
print(output)



# token_embedding_table = nn.Embedding(vocab_size,n_embd)
# token_embedding_table.to(device)
# token_embd = token_embedding_table(x)
#
# position_embedding_table = nn.Embedding(block_size,n_embd)
# position_embedding_table.to(device)
#
# position_index = torch.arange(block_size)
# position_index = position_index.to(device)
# position_embd = position_embedding_table(position_index)
#
# print(token_embd)
# print(position_embd)

