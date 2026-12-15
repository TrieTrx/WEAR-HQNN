import torch
from torch import nn

def Block(in_channels, out_channels, dropout=0.2) :
    return nn.Sequential(
        nn.Conv2d(in_channels, out_channels, kernel_size=(5, 1), padding='same'),
        nn.BatchNorm2d(out_channels),
        nn.ReLU(),
        nn.Dropout2d(dropout),
    )

def _initialize_variational_parameters(weights, n_layers, n_qubits) :
    max_angle = torch.pi / (n_layers * n_qubits)
    nn.init.uniform_(weights, 0.0, max_angle)

def _initialize_classical_weights(model) :
    for module in model.modules() :
        if isinstance(module, (nn.Conv2d, nn.Linear)) :
            nn.init.xavier_uniform_(module.weight)
            if module.bias is not None :
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.LSTM) :
            for name, parameter in module.named_parameters() :
                if "weight_ih" in name or "weight_hh" in name :
                    for gate_weights in parameter.chunk(4, dim=0) :
                        nn.init.xavier_uniform_(gate_weights)
                elif "bias" in name :
                    nn.init.zeros_(parameter)

class AngleEmbedding(nn.Module) :
    def __init__(self, rotation: str="Y") :
        super().__init__();
        self.rotation = rotation
    def forward(self, x) :
        B, n_qubits = x.shape
        half_x = x * 0.5
        c_in, s_in = torch.cos(half_x), torch.sin(half_x)
        if self.rotation == "X" :
            c_in_re, c_in_im = c_in, torch.zeros_like(c_in)
            s_in_re, s_in_im = torch.zeros_like(s_in), -s_in
        else:
            c_in_re, c_in_im = c_in, torch.zeros_like(c_in)
            s_in_re, s_in_im = s_in, torch.zeros_like(s_in)

        state_re = torch.stack([c_in_re[:, 0], s_in_re[:, 0]], dim=-1)
        state_im = torch.stack([c_in_im[:, 0], s_in_im[:, 0]], dim=-1)
        for q in range(1, n_qubits) :
            q_vec_re = torch.stack([c_in_re[:, q], s_in_re[:, q]], dim=-1)
            q_vec_im = torch.stack([c_in_im[:, q], s_in_im[:, q]], dim=-1)
            state_re_next = (
                state_re.unsqueeze(-1) * q_vec_re.unsqueeze(1)
                - state_im.unsqueeze(-1) * q_vec_im.unsqueeze(1)
            )
            state_im_next = (
                state_re.unsqueeze(-1) * q_vec_im.unsqueeze(1)
                + state_im.unsqueeze(-1) * q_vec_re.unsqueeze(1)
            )
            state_re = state_re_next.reshape(B, -1)
            state_im = state_im_next.reshape(B, -1)

        return state_re, state_im

class BasicEntanglerLayer(nn.Module) :
    def __init__(self, n_qubits, n_layers) :
        super().__init__()
        self.n_qubits = n_qubits
        self.n_layers = n_layers
        self.weights = nn.Parameter(torch.empty(n_layers, n_qubits))
        _initialize_variational_parameters(self.weights, n_layers, n_qubits)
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
        state_re, state_im = self.angleEmbedding(x)

        half_w = self.weights * 0.5
        cos_w, sin_w = torch.cos(half_w), torch.sin(half_w)
        for l in range(self.n_layers) :
            for q in range(self.n_qubits) :
                left = 1 << q
                right = 1 << (self.n_qubits - q - 1)
                state_re_bit = state_re.view(B, left, 2, right)
                state_im_bit = state_im.view(B, left, 2, right)
                s0_re = state_re_bit[:, :, 0, :]
                s1_re = state_re_bit[:, :, 1, :]
                s0_im = state_im_bit[:, :, 0, :]
                s1_im = state_im_bit[:, :, 1, :]
                cw = cos_w[l, q]
                sw = sin_w[l, q]
                new_s0_re = cw * s0_re + sw * s1_im
                new_s0_im = cw * s0_im - sw * s1_re
                new_s1_re = cw * s1_re + sw * s0_im
                new_s1_im = cw * s1_im - sw * s0_re
                state_re = torch.stack(
                    [new_s0_re, new_s1_re], dim=2
                ).reshape(B, -1)
                state_im = torch.stack(
                    [new_s0_im, new_s1_im], dim=2
                ).reshape(B, -1)

            state_re = state_re[:, self.cnot_perm]
            state_im = state_im[:, self.cnot_perm]

        probs = state_re.square() + state_im.square()
        return probs @ self.z_signs.to(probs.dtype)

class MultiHeadQuantumCircuit(nn.Module) :
    def __init__(self, n_qubits, n_layers, n_heads) :
        super().__init__()
        self.n_qubits = n_qubits
        self.mhead = nn.ModuleList([BasicEntanglerLayer(n_qubits, n_layers) for l in range(n_heads)])
    def forward(self, x) :
        chunks = x.split(self.n_qubits, dim=-1)
        return torch.cat([head(chunk) for head, chunk in zip(self.mhead, chunks)], dim=-1)
        

class StronglyEntanglingLayer(nn.Module) :
    def __init__(self, n_qubits, n_layers) :
        super().__init__()
        self.n_qubits = n_qubits
        self.n_layers = n_layers
        self.weights = nn.Parameter(torch.empty(n_layers, n_qubits, 3))
        _initialize_variational_parameters(self.weights, n_layers, n_qubits)
        self.angleEmbedding = AngleEmbedding(rotation="Y")
        self.register_buffer("z_signs", BasicEntanglerLayer._build_z_signs(n_qubits))
        cnot_perms = [
            self._build_cnot(n_qubits, entangling_range)
            for entangling_range in range(1, n_qubits)
        ]
        if cnot_perms :
            self.register_buffer("cnot_perms", torch.stack(cnot_perms))
        else:
            self.register_buffer("cnot_perms", torch.empty(0, 1 << n_qubits, dtype=torch.long))

    @staticmethod
    def _apply_rz(state_re, state_im, angle, batch_size, n_qubits, qubit) :
        left = 1 << qubit
        right = 1 << (n_qubits - qubit - 1)
        state_re_bit = state_re.view(batch_size, left, 2, right)
        state_im_bit = state_im.view(batch_size, left, 2, right)
        cos_a, sin_a = torch.cos(angle * 0.5), torch.sin(angle * 0.5)

        s0_re, s1_re = state_re_bit[:, :, 0, :], state_re_bit[:, :, 1, :]
        s0_im, s1_im = state_im_bit[:, :, 0, :], state_im_bit[:, :, 1, :]
        state_re = torch.stack(
            [cos_a * s0_re + sin_a * s0_im, cos_a * s1_re - sin_a * s1_im],
            dim=2,
        ).reshape(batch_size, -1)
        state_im = torch.stack(
            [cos_a * s0_im - sin_a * s0_re, cos_a * s1_im + sin_a * s1_re],
            dim=2,
        ).reshape(batch_size, -1)
        return state_re, state_im

    @staticmethod
    def _apply_ry(state_re, state_im, angle, batch_size, n_qubits, qubit) :
        left = 1 << qubit
        right = 1 << (n_qubits - qubit - 1)
        state_re_bit = state_re.view(batch_size, left, 2, right)
        state_im_bit = state_im.view(batch_size, left, 2, right)
        cos_a, sin_a = torch.cos(angle * 0.5), torch.sin(angle * 0.5)

        s0_re, s1_re = state_re_bit[:, :, 0, :], state_re_bit[:, :, 1, :]
        s0_im, s1_im = state_im_bit[:, :, 0, :], state_im_bit[:, :, 1, :]
        state_re = torch.stack(
            [cos_a * s0_re - sin_a * s1_re, sin_a * s0_re + cos_a * s1_re],
            dim=2,
        ).reshape(batch_size, -1)
        state_im = torch.stack(
            [cos_a * s0_im - sin_a * s1_im, sin_a * s0_im + cos_a * s1_im],
            dim=2,
        ).reshape(batch_size, -1)
        return state_re, state_im

    @staticmethod
    def _build_cnot(n_qubits, entangling_range) :
        dim = 1 << n_qubits
        pairs = [
            (control, (control + entangling_range) % n_qubits)
            for control in range(n_qubits)
        ] if n_qubits > 1 else []
        perm = torch.empty(dim, dtype=torch.long)
        for x in range(dim) :
            y = x
            for control, target in pairs :
                ctrl_bit = (y >> (n_qubits - control - 1)) & 1
                if ctrl_bit == 1 :
                    y ^= 1 << (n_qubits - target - 1)
            perm[y] = x
        return perm

    def forward(self, x) :
        batch_size = x.shape[0]
        state_re, state_im = self.angleEmbedding(x)

        for layer in range(self.n_layers) :
            for qubit in range(self.n_qubits) :
                phi, theta, omega = self.weights[layer, qubit]
                state_re, state_im = self._apply_rz(
                    state_re, state_im, omega, batch_size, self.n_qubits, qubit
                )
                state_re, state_im = self._apply_ry(
                    state_re, state_im, theta, batch_size, self.n_qubits, qubit
                )
                state_re, state_im = self._apply_rz(
                    state_re, state_im, phi, batch_size, self.n_qubits, qubit
                )

            if self.n_qubits > 1 :
                entangling_range = layer % (self.n_qubits - 1) + 1
                cnot_perm = self.cnot_perms[entangling_range - 1]
                state_re = state_re[:, cnot_perm]
                state_im = state_im[:, cnot_perm]

        probs = state_re.square() + state_im.square()
        return probs @ self.z_signs.to(probs.dtype)


class MultiHeadStronglyEntanglingCircuit(nn.Module) :
    def __init__(self, n_qubits, n_layers, n_heads) :
        super().__init__()
        self.n_qubits = n_qubits
        self.mhead = nn.ModuleList(
            [StronglyEntanglingLayer(n_qubits, n_layers) for _ in range(n_heads)]
        )

    def forward(self, x) :
        chunks = x.split(self.n_qubits, dim=-1)
        return torch.cat(
            [head(chunk) for head, chunk in zip(self.mhead, chunks)], dim=-1
        )


class QuantumShallowDeepConvLSTM(nn.Module) :
    def __init__(self, num_classes, channel_hidden, lstm_hidden: int = 128, dropout=0.5, n_qubits=8, n_layers=3, n_heads=4) :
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

        self.proj = nn.Linear(lstm_hidden, n_qubits * n_heads)
        self.qlayer = MultiHeadQuantumCircuit(n_qubits, n_layers, n_heads)

        self.classifier = nn.Linear(n_qubits * n_heads, num_classes)
        _initialize_classical_weights(self)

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


class QuantumShallowDeepConvLSTMSEL(QuantumShallowDeepConvLSTM) :
    def __init__(self, num_classes, channel_hidden, lstm_hidden: int = 128, dropout=0.5, n_qubits=8, n_layers=3, n_heads=4) :
        super().__init__(
            num_classes,
            channel_hidden,
            lstm_hidden,
            dropout,
            n_qubits,
            n_layers,
            n_heads,
        )
        self.qlayer = MultiHeadStronglyEntanglingCircuit(
            n_qubits, n_layers, n_heads
        )