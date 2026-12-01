import tensorflow as tf
from tensorflow.keras import models
from gat_conv import GATConv


class GAT_AE(models.Model):
    """
    Minimal GAT autoencoder:
      Encoder: GATConv -> GATConv
      Decoder: tied weights (transpose)
    hidden1, hidden2 are interpreted as TOTAL output dimensions.
    With multi-head attention, per-head channels are:
        hidden1 // heads, hidden2 // heads
    so the total width stays fixed across different head counts.
    """
    def __init__(self, in_dim: int, hidden1: int, hidden2: int,
                 heads: int = 1, dropout_rate: float = 0.4):
        super().__init__()

        if heads < 1:
            raise ValueError(f"heads must be >= 1, got {heads}")
        if hidden1 % heads != 0:
            raise ValueError(f"hidden1={hidden1} must be divisible by heads={heads}")
        if hidden2 % heads != 0:
            raise ValueError(f"hidden2={hidden2} must be divisible by heads={heads}")

        self.hidden1 = hidden1
        self.hidden2 = hidden2
        self.heads = heads

        h1_per_head = hidden1 // heads
        h2_per_head = hidden2 // heads

        # Encoder
        self.conv1 = GATConv(
            in_dim, h1_per_head, heads=heads, activation='elu',
            skip_connection=False, _attention=True, _alpha=True,
            dropout_rate=dropout_rate
        )
        self.conv2 = GATConv(
            hidden1, h2_per_head, heads=heads, activation=None,
            skip_connection=False, _attention=False, _alpha=True,
            dropout_rate=dropout_rate
        )

        # Decoder
        self.conv3 = GATConv(
            hidden2, h1_per_head, heads=heads, activation='elu',
            skip_connection=False, _attention=True, _alpha=False,
            dropout_rate=dropout_rate
        )
        self.conv4 = GATConv(
            hidden1, in_dim, heads=1, activation=None,
            skip_connection=False, _attention=False, _alpha=True,
            dropout_rate=dropout_rate
        )

    def call(self, inputs, training=False):
        features, adj_norm, adj = inputs  # adj_norm kept for compatibility

        h1 = self.conv1([features, adj])   # (N, hidden1)
        h2 = self.conv2([h1, adj])         # (N, hidden2)

        # Tie weights safely when shapes match
        if hasattr(self.conv2, "kernel") and hasattr(self.conv3, "kernel"):
            if self.conv3.kernel.shape == tf.transpose(self.conv2.kernel).shape:
                self.conv3.kernel.assign(tf.transpose(self.conv2.kernel))

        if hasattr(self.conv1, "kernel") and hasattr(self.conv4, "kernel"):
            if self.conv4.kernel.shape == tf.transpose(self.conv1.kernel).shape:
                self.conv4.kernel.assign(tf.transpose(self.conv1.kernel))

        h3 = self.conv3([h2, adj], tied_attention=self.conv1.attentions)
        h4 = self.conv4([h3, adj])

        return h2, h2, h4