import torch
from torch import nn

def Block(in_channels, out_channels, dropout=0.2) :
    return nn.Sequential(
        nn.Conv2d(in_channels, out_channels, kernel_size=(5, 1), padding='same'),
        nn.BatchNorm2d(out_channels),
        nn.ReLU(),
        nn.Dropout2d(dropout),
    )

class AngleEmbedding(nn.Module) :
    def __init__(self, rotation: str="Y") :
        super().__init__();
        self.rotation = rotation
    def forward(self, x) :
        B, n_qubits = x.shape
        half_x = x * 0.5
        c_in, s_in = torch.cos(half_x), torch.sin(half_x)
        if self.rotation == "X" :
            c_in = torch.complex(c_in, torch.zeros_like(c_in))
            s_in = torch.complex(torch.zeros_like(s_in), -s_in)

        state = torch.stack([c_in[:, 0], s_in[:, 0]], dim=-1) # (B, 2)
        for q in range(1, n_qubits) :
            q_vec = torch.stack([c_in[:, q], s_in[:, q]], dim=-1)
            state = (state.unsqueeze(-1) * q_vec.unsqueeze(1)).reshape(B, -1)

        if not state.is_complex() :
            state = torch.complex(state, torch.zeros_like(state))
        return state

class BasicEntanglerLayer(nn.Module) :
    def __init__(self, n_qubits, n_layers) :
        super().__init__()
        self.n_qubits = n_qubits
        self.n_layers = n_layers
        self.weights = nn.Parameter(
            torch.empty(n_layers, n_qubits).uniform_(0.0, 2.0 * torch.pi)
        )
        self.angleEmbedding = AngleEmbedding(rotation="Y")
        self.register_buffer("cnot_perm", self._build_cnot(n_qubits))
        self.register_buffer("z_signs", self._build_z_signs(n_qubits))
    @staticmethod
    def _build_cnot(n_qubits) :
        dim = 1 << n_qubits
        if n_qubits == 1:
            pairs = []
        elif n_qubits == 2:
            pairs = [(0, 1)]
        else:
            pairs = [(i, (i + 1) % n_qubits) for i in range(n_qubits)]
        perm = torch.empty(dim, dtype=torch.long)
        for x in range(dim) :
            y = x
            for control, target in pairs :
                ctrl_bit = (y >> (n_qubits - control - 1)) & 1
                if ctrl_bit == 1 :
                    y ^= (1 << (n_qubits - target - 1))
            perm[y] = x
        return perm
    @staticmethod
    def _build_z_signs(n_qubits) :
        dim = 1 << n_qubits
        indices = torch.arange(dim, dtype=torch.long).unsqueeze(1)
        shifts = torch.arange(n_qubits - 1, -1, -1, dtype=torch.long).unsqueeze(0)
        bits = (indices >> shifts) & 1
        return 1.0 - 2.0 * bits.float()

    def forward(self, x) :
        B = x.shape[0]
        state = self.angleEmbedding(x)

        half_w = self.weights * 0.5
        cos_w, sin_w = torch.cos(half_w), torch.sin(half_w)
        for l in range(self.n_layers) :
            for q in range(self.n_qubits) :
                left = 1 << q
                right = 1 << (self.n_qubits - q - 1)
                state_bit = state.view(B, left, 2, right)
                s0 = state_bit[:, :, 0, :]
                s1 = state_bit[:, :, 1, :]
                cw = cos_w[l, q]
                sw = sin_w[l, q]
                new_s0 = cw * s0 - 1j * sw * s1
                new_s1 = cw * s1 - 1j * sw * s0
                state = torch.stack([new_s0, new_s1], dim=2).reshape(B, -1)

            state = state[:, self.cnot_perm]

        probs = (state * state.conj()).real # (B, 2^n) 
        return probs @ self.z_signs.to(probs.dtype)


class QuantumShallowDeepConvLSTM(nn.Module) :
    def __init__(self, num_classes, channel_hidden, lstm_hidden: int = 128, dropout=0.5, n_qubits=8, n_layers=3) :
        super().__init__()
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
        self.qlayer = BasicEntanglerLayer(n_qubits, n_layers)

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
        x = torch.sigmoid(x) * torch.pi
        x = self.qlayer(x)

        logits = self.classifier(x)
        return logits