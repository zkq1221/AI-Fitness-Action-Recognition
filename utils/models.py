"""Standalone implementation of the documented 128/64 baseline architecture.

Professor source remains the primary local baseline when present. This equivalent
architecture removes the need to redistribute the original teaching script.
"""
from torch import nn


class PortableMLP(nn.Module):
    def __init__(self,input_size=2970,num_classes=3):
        super().__init__()
        modules=[nn.Flatten()]
        dimensions=[input_size,128,64,num_classes]
        for index in range(3):
            modules.append(nn.Linear(dimensions[index],dimensions[index+1]))
            if index<2:modules.append(nn.ReLU())
        self.network=nn.Sequential(*modules)

    def forward(self,inputs):
        return self.network(inputs)
