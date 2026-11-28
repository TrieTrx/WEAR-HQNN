from torch import nn

def Block(in_channels, out_channels) :
    return nn.Sequential(
        nn.Conv1d(in_channels, out_channels, kernel_size=3, padding=2),
        nn.ReLU(),
    )
    

'''
Inspired by ShallowDeepConvLSTM (Bock et al., 2021)

This model will be used as a baseline
'''


class ShallowDeepConvLSTM(nn.Module) :
    def __init__(self, num_classes, channel_hidden, lstm_hidden: int = 128) :
        super().__init__()
        self.cnn1 = Block(12, channel_hidden)
        self.cnn2 = Block(channel_hidden, channel_hidden)
        self.cnn3 = Block(channel_hidden, channel_hidden)

        self.lstm = nn.LSTM(
            input_size=channel_hidden,
            hidden_size=lstm_hidden,
            num_layers=1,
            batch_first=True,
        )

        self.classifier = nn.Linear(lstm_hidden, num_classes)

    def forward(self, x) :
        B, W, limbs, axes = x.shape

        x = x.reshape(B, W, limbs * axes).permute(0, 2, 1) # (B, 12, W)

        x = self.cnn1(x)
        x = self.cnn2(x)
        x = self.cnn3(x) # (B, 64, W)

        x = x.permute(0, 2, 1)
        lstm_out, _ = self.lstm(x)

        logits = self.classifier(lstm_out[:, -1, :])
        return logits