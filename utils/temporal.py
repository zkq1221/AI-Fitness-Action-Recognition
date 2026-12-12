"""Small recurrent alternatives with the unchanged [batch,30,99] input."""
import torch.nn as nn


class TemporalClassifier(nn.Module):
    def __init__(self,kind='lstm',hidden=32):
        super().__init__()
        recurrent=nn.LSTM if kind=='lstm' else nn.GRU
        self.recurrent=recurrent(99,hidden,num_layers=1,batch_first=True)
        self.classifier=nn.Linear(hidden,3)

    def forward(self,features):
        sequence,_=self.recurrent(features)
        return self.classifier(sequence[:,-1])
