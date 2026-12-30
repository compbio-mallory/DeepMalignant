import tensorflow as tf
from tensorflow.keras import layers


class GATConv(layers.Layer):
    """
    Graph attention layer with CNA-modulated attention (Methods: Graph attention encoder).

    For each pair of connected cells (i, j), with N(i) = {j : A_ij > 0}:
        e_ij     = LeakyReLU(a_s^T x~_i + a_d^T x~_j)
        beta_ij  = exp(e_ij) / sum_{k in N(i)} exp(e_ik)        (softmax over N(i) only)
        alpha_ij = A_ij * beta_ij                                (not renormalized)
        h_i      = sum_{j in N(i)} alpha_ij x~_j

    Cells outside N(i) receive zero attention. Attention is computed only on the
    stored (nonzero) entries of the sparse CNA adjacency, so memory is O(E), not O(N^2).

    When _attention is False the layer is a linear transformation x~ = x W (no graph
    aggregation), as used for GAT_2 and GAT_4.

    `tied_attention` takes the raw scores e_ij (one per stored edge, in the canonical
    order of the reordered adjacency) from another layer; beta and alpha are then
    recomputed over the same neighborhoods.
    """

    def __init__(self, n_features, n_channels, heads=1, activation=None, skip_connection=True,
                 _attention=False, negative_slope=0.2, dropout_rate=0.0, _alpha=True,
                 tied_to=None, **kwargs):
        super(GATConv, self).__init__(**kwargs)
        if heads != 1:
            raise NotImplementedError("Only heads=1 is supported.")
        self.n_channels = n_channels
        self.heads = heads
        self.skip_connection = skip_connection
        self.activation = tf.keras.activations.get(activation) if activation is not None else None
        self._attention = _attention
        self.negative_slope = negative_slope
        self.dropout_rate = dropout_rate
        self.attentions = None
        self._alpha = _alpha

        # Weight tying (Methods: W_dec = W_enc^T). If `tied_to` is another GATConv, this
        # layer has no kernel of its own and uses the transpose of that layer's kernel,
        # so encoder and decoder share one set of weights and one gradient.
        self.tied_to = tied_to
        if tied_to is None:
            self._kernel = self.add_weight(shape=(n_features, self.heads * self.n_channels),
                                           initializer='glorot_uniform', name='kernel')

        if self._attention and self._alpha:
            self.attention_kernel_src = self.add_weight(shape=(1, self.heads, self.n_channels),
                                                        initializer='glorot_uniform',
                                                        name='attention_kernel_src')
            self.attention_kernel_dst = self.add_weight(shape=(1, self.heads, self.n_channels),
                                                        initializer='glorot_uniform',
                                                        name='attention_kernel_dst')

    @property
    def kernel(self):
        return tf.transpose(self.tied_to.kernel) if self.tied_to is not None else self._kernel

    def _act(self, x):
        return self.activation(x) if self.activation is not None else x

    def call(self, inputs, tied_attention=None, training=False):
        features, adjacency = inputs

        # Linear transformation: x~_i = W x_i
        h = tf.matmul(features, self.kernel)                      # (N, C)

        if not self._attention:
            return self._act(h)

        # Keep only edges with A_ij > 0 and use canonical (row-major) order so that
        # edge indices, A_ij values, e_ij and beta_ij are all aligned.
        adjacency = tf.sparse.reorder(adjacency)
        adjacency = tf.sparse.retain(adjacency, adjacency.values > 0)
        idx = adjacency.indices                                  # (E, 2): (i, j)
        a_vals = adjacency.values                                # (E,)  : A_ij

        if tied_attention is None:
            a_s = tf.reshape(self.attention_kernel_src, (1, -1))  # (1, C)
            a_d = tf.reshape(self.attention_kernel_dst, (1, -1))  # (1, C)
            src_score = tf.reduce_sum(h * a_s, axis=-1)           # a_s^T x~_i, (N,)
            dst_score = tf.reduce_sum(h * a_d, axis=-1)           # a_d^T x~_j, (N,)
            e = tf.gather(src_score, idx[:, 0]) + tf.gather(dst_score, idx[:, 1])
            e = tf.nn.leaky_relu(e, alpha=self.negative_slope)    # e_ij, (E,)
            self.attentions = e
        else:
            e = tied_attention

        # beta_ij: softmax over N(i) only (non-neighbors are not stored -> zero attention)
        beta = tf.sparse.softmax(tf.SparseTensor(idx, e, adjacency.dense_shape))

        # alpha_ij = A_ij * beta_ij (no renormalization)
        alpha_vals = beta.values * a_vals
        if training and self.dropout_rate > 0.0:
            alpha_vals = tf.nn.dropout(alpha_vals, rate=self.dropout_rate)
        alpha = tf.SparseTensor(idx, alpha_vals, adjacency.dense_shape)

        # h_i = sum_{j in N(i)} alpha_ij x~_j
        out = tf.sparse.sparse_dense_matmul(alpha, h)
        return self._act(out)
