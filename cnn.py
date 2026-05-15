import numpy as np

from layers import ConvLayer
from layers import MaxPool
from layers import Softmax

conv = ConvLayer(8)

pool = MaxPool()

softmax = Softmax(13 * 13 * 8, 10)

def forward(image, label):

    out = conv.forward((image / 255) - 0.5)

    out = pool.forward(out)

    out = softmax.forward(out)

    loss = -np.log(out[label])

    acc = 1 if np.argmax(out) == label else 0

    return out, loss, acc