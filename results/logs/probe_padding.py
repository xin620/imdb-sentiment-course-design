import torch
from src.paired import create_model,forward_model
torch.manual_seed(42)
p={'embed_dim':12,'num_filters':4,'kernel_sizes':[3,4,5],'hidden_dim':8,'layers':1,'bidirectional':True,'dropout':0.,'network_dropout':0.}
m=create_model('cnn',p,42,12,table_rows=20); m.eval(); m.embedding.table[1:]=torch.randn((19,12))
x=torch.tensor([[1,3,4,0,0,0]]); mask=torch.tensor([[1,1,1,0,0,0]],dtype=torch.bool)
z=m.embedding(x,mask)*mask.unsqueeze(-1); b=z.transpose(1,2); vals=[]
with torch.no_grad():
    for c,k in zip(m.convs,m.kernel_sizes):
        v=torch.cat([torch.nn.functional.pad(b[:,j:,:], (0,0,k-1-j,0), value=0.) for j in range(k)],dim=1)
        w=torch.nn.functional.linear(v.transpose(1,2),c.weight.flatten(1),c.bias)
        q=torch.nn.functional.conv1d(b,c.weight,c.bias)
        print(k,'diff',w[:,:,k//2:k//2+3]-q); vals.append(w.amax(2))
    print('a:',m.fc(torch.cat(vals,1)))
    print('fwd',forward_model('cnn',m,x,torch.tensor([3]),mask))
    print('plain',m(x,torch.tensor([3]),mask))
