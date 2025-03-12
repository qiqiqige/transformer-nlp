import torch
import random
import textwrap
import torch.nn as nn
from fontTools.unicodedata import block
from numpy import dtype
from torch.nn import functional as F
from torch.nn.functional import dropout

#参数
batch_size = 8
block_size = 125
n_embd = 16
wrap_width = 50
learning_rate = 0.0003
max_iters = 500
eval_iters = 200
eval_interval = int(max_iters/10)
dropout_value = 0.2

#随机种子
torch.manual_seed(1337)
file_name = "honglou.txt"
device = "cuda" if torch.cuda.is_available() else "cpu"

#数据预处理------------------------------------------------------------------------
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
#损失评测------------------------------------------------------------------------
@torch.no_grad() #不做梯度运算
def estimate_loss(model):
    out = {}
    model.eval() #将模型转化为evaluate模式
    for split in ['train','val']:
        losses = torch.zeros(eval_iters)#建立一个初值为零的容器，储存loss值
        for k in range(eval_iters):
            X,Y = get_batch(split)
            logits,loss = model(X,Y)
            losses[k] = loss.item()
        out[split] = losses.mean()
    model.train()
    return out
#head类------------------------------------------------------------------------
class Head(nn.Module):
    def __init__(self,head_size):
        super().__init__()
        self.value = nn.Linear(n_embd,head_size,bias = False)
        self.register_buffer("tril",torch.tril(torch.ones(block_size,block_size)))#不可训练的
        self.dropout = nn.Dropout(dropout_value)
    def forward(self,x):
        B,T,C = x.shape
        wei = torch.ones(T,T,device=x.device)#注意力方阵
        wei = wei.masked_fill(self.tril == 0,float("-inf"))
        wei = F.softmax(wei,dim=-1)
        wei = self.dropout(wei)#随机去掉一些值，增强网络的稳定性

        v = self.value(x)
        out = wei @ v
        return out

#模型------------------------------------------------------------------------
class LanguageModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.device = device
        self.token_embedding_table = nn.Embedding(vocab_size,n_embd)
        self.position_embedding_table = nn.Embedding(block_size,n_embd)
        self.head = Head(n_embd)
        self.network1 = nn.Linear(n_embd,100)
        self.network2 = nn.Linear(100, vocab_size)

    def forward(self,index,targets = None):
        #B = batch_size , T = block_size 数据为token形式
        B,T = index.shape
        token_embd = self.token_embedding_table(index)
        position_index = torch.arange(T,device=index.device)
        position_embd = self.position_embedding_table(position_index)
        x = token_embd + position_embd
        head_out = self.head(x)
        logits = torch.relu(self.network1(head_out))
        logits = self.network2(logits)

        #损失函数
        if targets is None:
            loss = None
        else:
            B,T,C = logits.shape
            logits = logits.view(B*T,C)#压缩维度
            targets = targets.view(B*T)
            loss = F.cross_entropy(logits,targets)
        return logits,loss
    #toke_sequ已知的上文， max_new_tokens续写的长度
    def generate(self,token_sequ,max_new_tokens):
        token_sequ = token_sequ.to(device)
        for _ in range(max_new_tokens):
            tokens_input = token_sequ[:,-block_size:]
            logits,loss = self.forward(tokens_input)
            logits = logits[:,-1,:]#只去字符串最后一个,概率分布向量的格式
            probs = F.softmax(logits,dim=-1)
            #将概率分布向量变成one-hot向量再变成整数
            token_next = torch.multinomial(probs,num_samples=1)
            token_next = token_next.to(device)
            token_sequ = torch.cat((token_sequ,token_next),dim=1)
        new_tokens = token_sequ[:,-max_new_tokens:]
        return new_tokens

#主函数------------------------------------------------------------------------
def main():
    print(f"训练内容：{file_name}")
    model = LanguageModel()
    model = model.to(device)
    print(sum(p.numel() for p in model.parameters())/1e6,'M paramenters')#打印有多少个参数
    #设定一个优化器
    optimizer = torch.optim.Adam(model.parameters(),lr = learning_rate)
    #训练循环
    for i in range (max_iters):
        if i % eval_interval == 0 or i == max_iters - 1:
            losses = estimate_loss(model)
            print(f"step{i}:train loss{losses['train']},valloss{losses['val']:.4f}")
        #取样
        xb,yb = get_batch("train")
        logits,loss = model(xb,yb)#前馈
        optimizer.zero_grad(set_to_none=True)#旧梯度归零
        loss.backward()#反向传播,计算新的梯度
        optimizer.step()#做一步优化计算

    print("训练结束:")
    max_new_tokens = 500
    start_index = random.randint(0,len(val_data)-block_size-max_new_tokens)

    #上文内容
    context = torch.zeros((1,block_size),dtype=torch.long,device=device)
    context[0,:] = val_data[start_index:start_index+block_size]
    context_str = decode(context[0].tolist())
    wrapped_context_str = textwrap.fill(context_str,width=wrap_width)


    real_next_tokens = torch.zeros((1,max_new_tokens),dtype=torch.long,device=device)
    real_next_tokens[0,:] = val_data[start_index+block_size:start_index+block_size+max_new_tokens]
    real_next_tokens_str = decode(real_next_tokens[0].tolist())
    wrapped_real_next_tokens_str = textwrap.fill(real_next_tokens_str,width=wrap_width)

    generated_tokens = model.generate(context,max_new_tokens)
    generate_str = decode(generated_tokens[0].tolist())
    wrapped_generate_str = textwrap.fill(generate_str,width=wrap_width)

    print("上文")
    print(wrapped_context_str)
    print("生成")
    print(wrapped_generate_str)
    print("真实")
    print(wrapped_real_next_tokens_str)

#执行------------------------------------------------------------------------
main()