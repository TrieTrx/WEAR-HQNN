from torch import nn
import pennylane as qp

def Block(in_channels, out_channels, dropout=0.2) :
    return nn.Sequential(
        nn.Conv2d(in_channels, out_channels, kernel_size=(5, 1), padding='same'),
        nn.BatchNorm2d(out_channels),
        nn.ReLU(),
        nn.Dropout2d(dropout),
    )

def create_quantum_layer(n_qubits, n_layers, device_name="default.qubit") :
    dev = qp.device(device_name, wires=n_qubits)
    @qp.qnode(dev, interface="torch")
    def qnode(inputs, weights):
        qp.AngleEmbedding(inputs, wires=range(n_qubits), rotation="Y")
        qp.BasicEntanglerLayers(weights, wires=range(n_qubits))
        return [qp.expval(qp.PauliZ(wires=i)) for i in range(n_qubits)]
    weight_shapes = {"weights": (n_layers, n_qubits)}
    return qp.qnn.TorchLayer(qnode, weight_shapes)

class QuantumShallowDeepConvLSTM(nn.Module) :
    def __init__(self, num_classes, channel_hidden, lstm_hidden: int = 128, dropout=0.5, n_qubits=8, n_layers=3) :
        super().__init__()
        self.qdev = qp.device("default.qubit", wires=1)
        self.num_classes = num_classes
        self.cnn1 = Block(1, channel_hidden)
        self.cnn2 = Block(channel_hidden, channel_hidden)
        self.pool = nn.MaxPool2d(kernel_size=(2, 1))
        self.cnn3 = Block(channel_hidden, channel_hidden)
        self.cnn4 = Block(channel_hidden, channel_hidden)

        self.lstm = nn.LSTM(
            input_size=channel_hidden * 12,
            hidden_size=lstm_hidden,
            num_layers=1,
            batch_first=True,
        )
        self.dropout = nn.Dropout(dropout)

        self.proj = nn.Linear(lstm_hidden, n_qubits)
        self.qlayer = create_quantum_layer(n_qubits, n_layers)

        self.classifier = nn.Linear(n_qubits, num_classes)

    def forward(self, x) :
        B, W, limbs, axes = x.shape

        x = x.reshape(B, W, limbs * axes).unsqueeze(-1).permute(0, 3, 1, 2) # (B, W, 4, 3) -> (B, 1, W, 12)

        x = self.cnn1(x)
        x = self.cnn2(x)
        x = self.pool(x)
        x = self.cnn3(x)
        x = self.cnn4(x) # (B, 64, W, 12)

        x = x.permute(0, 2, 1, 3).reshape(B, x.shape[2], 64 * 12)

        lstm_out, _ = self.lstm(x)

        x = self.dropout(lstm_out[:, -1, :])

        x = self.proj(x)
        x = self.qlayer(x)

        logits = self.classifier(x)
        return logits