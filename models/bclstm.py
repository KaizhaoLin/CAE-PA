# Portions adapted from https://github.com/declare-lab/conv-emotion.
# Copyright (c) 2019 MLURG. Upstream portions are licensed under the MIT License.
# Modified for CAE-PA; see THIRD_PARTY_NOTICES.md for the full upstream notice.

import torch
from torch import nn
from torch.nn import functional as F
from torch.nn.utils.rnn import pad_sequence
from models.attention import SimpleAttention, MatchingAttention
from models.gaussian import GaussianPrototypeHead
from models.losses import MaskedNLLLoss

class LSTMModel(nn.Module):

    def __init__(self, D_m, D_e, D_h, n_classes=7, dropout=0.5, attention=False, 
                 class_counts=None, use_gaussian=False, radius_strategy='inverse', scale_factor=1.0, projection_dim=512):
        
        super(LSTMModel, self).__init__()
        
        self.dropout   = nn.Dropout(dropout)
        self.attention = attention
        
        # Projection Layer
        self.projector = None
        if projection_dim is not None and D_m > projection_dim:
            self.projector = nn.Sequential(
                nn.Linear(D_m, projection_dim),
                nn.ReLU(),
                nn.Dropout(dropout)
            )
            lstm_input_size = projection_dim
        else:
            lstm_input_size = D_m
            
        self.lstm = nn.LSTM(input_size=lstm_input_size, hidden_size=D_e, num_layers=2, bidirectional=True, dropout=dropout)
        
        if self.attention:
            self.matchatt = MatchingAttention(2*D_e, 2*D_e, att_type='general2')
        
        self.linear = nn.Linear(2*D_e, D_h)
        
        if use_gaussian:
            self.smax_fc = GaussianPrototypeHead(D_h, n_classes, class_counts, radius_strategy, scale_factor)
        else:
            self.smax_fc = nn.Linear(D_h, n_classes)

    def forward(self, U, qmask, umask):
        """
        U -> seq_len, batch, D_m
        qmask -> seq_len, batch, party
        """
        if self.projector is not None:
            U = self.projector(U)
            
        emotions, hidden = self.lstm(U)
        alpha, alpha_f, alpha_b = [], [], []
        
        if self.attention:
            att_emotions = []
            alpha = []
            for t in emotions:
                att_em, alpha_ = self.matchatt(emotions, t, mask=umask)
                att_emotions.append(att_em.unsqueeze(0))
                alpha.append(alpha_[:, 0, :])
            att_emotions = torch.cat(att_emotions, dim=0)
            hidden = F.relu(self.linear(att_emotions))
        else:
            hidden = F.relu(self.linear(emotions))
        
        hidden = self.dropout(hidden)
        log_prob = F.log_softmax(self.smax_fc(hidden), 2)
        return log_prob, alpha, alpha_f, alpha_b, hidden
