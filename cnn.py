import torch
import torch.nn as nn
import torch.optim as optim
import torchvision
import torchvision.transforms as transforms
import torch.nn.functional as F

class CNN (nn.Module):
    def __init__(self,input_channels=4, output_dim=7):
        #NATURE DQN
        super(CNN, self).__init__() 
        #convolutional layer for REGIONS of 2D image:
        #convolution layer (input, output, kernel size)
        #output = (I-K)\S + 1

        #Input: (batch, 4, 84, 84), 4 stacked frames
        self.conv1 = nn.Conv2d(input_channels, 32, kernel_size=8, stride=4) # -->(batch, 32, 20, 20)
        #(84 - 8) / 4 + 1 = 20

        self.conv2 = nn.Conv2d(32, 64, kernel_size=4, stride=2)
        self.conv3 = nn.Conv2d(64, 64, kernel_size=3, stride=1)
        #Output: (batch, 64, 7, 7), 7 discrete actions

        #flattening to 1D:
        #84×84 input
        self.fc1 = nn.Linear(64 * 7 * 7, 512)# 3136px → 512
        self.fc2 = nn.Linear(512, output_dim)#output is flexible
        self._initialize_weights()
    
    def _initialize_weights(self):
        """Initialize weights using orthogonal initialization for better training"""
        for module in self.modules():
            if isinstance(module, nn.Conv2d) or isinstance(module, nn.Linear):
                nn.init.orthogonal_(module.weight, gain=nn.init.calculate_gain('relu'))
                if module.bias is not None:
                    nn.init.constant_(module.bias, 0)
    
    def forward(self, x):
        #how data flows
        #dim has to be 4
        if x.dim() == 3:
            x = x.unsqueeze(0)

        #relu for nonlinearity
        x = F.relu(self.conv1(x))
        x = F.relu(self.conv2(x))
        x = F.relu(self.conv3(x))

        x = x.reshape(x.size(0), -1)  #flatten

        x = F.relu(self.fc1(x))
        x = self.fc2(x)
        return x
    
class actor(nn.Module):
    #there are 7 actions to sample from
    def __init__(self, input_channels=4, action_dim=7):
        super(actor, self).__init__()
        self.cnn = CNN(input_channels, action_dim)
    
    def forward(self, x):
        #action logit
        return self.cnn(x)


class critic(nn.Module):
    def __init__(self, input_channels=4):
        super(critic, self).__init__()
        self.cnn = CNN(input_channels, 1)
    
    def forward(self, x):
        #value V(s)
        return self.cnn(x)


if __name__ == "__main__":
    print("Testing CNN")    





