import torch
from torch import nn
from models.mmgcn_encoder import DialogueGCNModel
from models.gaussian import GaussianPrototypeHead
class Transfer(nn.Module):
    def __init__(self,a,counts):
        super().__init__()
        self.encoder=DialogueGCNModel('LSTM',768,150,150,100,100,100,100,a.n_speakers,a.max_seq_len,-1,-1,
            dropout=a.dropout,no_cuda=True,graph_type='MMGCN',D_m_a=32,D_m_v=2048,modals='avl',
            att_type='concat_subsequently',Deep_GCN_nlayers=a.gnn_layers,dataset='MELD',use_speaker=True,use_modal=False)
        linear=self.encoder.smax_fc;self.encoder.smax_fc=nn.Identity()
        self.method=a.method
        # Separate, fixed head RNG stream prevents head initialization affecting dropout
        # or minibatch randomness; backbone constructor is identical for all variants.
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(a.seed+1000)
            counts=torch.as_tensor(counts,dtype=torch.float32)
            if a.method in ('cae','full'):counts=counts.max()*(counts/counts.max()).pow(a.tau)
            self.smax_fc=linear if a.method=='linear' else GaussianPrototypeHead(900,7,counts,'fixed' if a.method=='fixed' else 'inverse',a.scale_factor)
    def encode(self,b):
        e=self.encoder; lens=b['lengths']
        a=e.linear_a(b['audio']);v=e.linear_v(b['visual']);l,_=e.lstm_l(e.linear_l(b['text']))
        # Preserve upstream padded BiLSTM behavior; graph contains real utterances only.
        def flat(x):return torch.cat([x[:n,i] for i,n in enumerate(lens)])
        h=e.graph_model(flat(a),flat(v),flat(l),lens,b['qmask'])
        return torch.relu(e.dropout_(h))
    def forward(self,b):
        h=self.encode(b)
        return self.smax_fc(h.contiguous()),h
