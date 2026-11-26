
import torch
import torch.nn.functional as F


def fake_quantize(x, bits=4):
    qmax = 2 ** (bits - 1) - 1
    maximum = x.detach().abs().amax(
        dim=-1, keepdim=True
    )
    scale = torch.where(
        maximum > 0,
        maximum / qmax,
        torch.ones_like(maximum)
    )
    codes = torch.round(x / scale)
    codes = codes.clamp(-qmax, qmax)
    return codes * scale


def lstm_forward(state, inputs, activation_bits=None):

    batch_size, steps, _ = inputs.shape
    hidden_size = state["lstm.weight_hh_l0"].shape[1]

    h = inputs.new_zeros(batch_size, hidden_size)
    c = inputs.new_zeros(batch_size, hidden_size)

    def quantize(x):
        if activation_bits is None:
            return x
        return fake_quantize(x, activation_bits)

    for t in range(steps):

        x = quantize(inputs[:, t, :])
        h = quantize(h)

        gates = (
            F.linear(
                x,
                state["lstm.weight_ih_l0"],
                state["lstm.bias_ih_l0"]
            )
            +
            F.linear(
                h,
                state["lstm.weight_hh_l0"],
                state["lstm.bias_hh_l0"]
            )
        )

        i, f, g, o = gates.chunk(4, dim=-1)

        i = quantize(torch.sigmoid(i))
        f = quantize(torch.sigmoid(f))
        g = quantize(torch.tanh(g))
        o = quantize(torch.sigmoid(o))

        c = quantize(f * c + i * g)
        h = quantize(o * torch.tanh(c))

    output = F.linear(
        quantize(h),
        state["output_layer.weight"],
        state["output_layer.bias"]
    )

    return output
