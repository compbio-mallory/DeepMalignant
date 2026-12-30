import tensorflow as tf
from tensorflow.keras import layers


class GATConv(layers.Layer):
    """
    Graph attention layer with CNA-modulated attention (revised Methods).

    Per head, for connected cells (i, j), with N(i) = {j : A_ij > 0}:
        e_ij     = LeakyReLU(a_s^T x~_i + a_d^T x~_j)
        beta_ij  = exp(e_ij) / sum_{k in N(i)} exp(e_ik)      (softmax over N(i) only)
        alpha_ij = A_ij * beta_ij                              (not renormalized)
        h_i      = sum_{j in N(i)} alpha_ij x~_j
    Heads are concatenated. Non-neighbors get zero attention. Computed on the stored
    edges of the sparse CNA adjacency only (memory O(E * heads), not O(N^2 * heads)).

    Differences from the previous local layer:
      * A_ij now scales the attention (previously A was used only as a mask: A_ij > 0).
      * Dropout on attention is applied only when training=True (previously always on,
        including when the final latent embedding was extracted).
      * `tied_to`: decoder layers use the transpose of an encoder layer's kernel directly
        (shared variable), instead of copying it in with assign() at every forward pass.

    With _attention=False the layer is linear: x~ = x W (no graph aggregation).
    `tied_attention` takes e_ij of shape (E, heads) from another layer on the same graph.
    """

    def __init__(self, n_features, n_channels, heads=1, activation=None, skip_connection=True,
                 _attention=False, negative_slope=0.2, dropout_rate=0.0, _alpha=True,
                 tied_to=None, **kwargs):
        super(GATConv, self).__init__(**kwargs)
        self.n_channels = n_channels
        self.heads = heads
        self.skip_connection = skip_connection
        self.activation = tf.keras.activations.get(activation) if activation is not None else None
        self._attention = _attention
        self.negative_slope = negative_slope
        self.dropout_rate = dropout_rate
        self.attentions = None
        self._alpha = _alpha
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

        # Linear transform: (N, F) -> (N, H*C)
        h = tf.matmul(features, self.kernel)
        if not self._attention:
            return self._act(h)
        h3 = tf.reshape(h, (-1, self.heads, self.n_channels))       # (N, H, C)

        # Edges with A_ij > 0 in canonical order (indices, A_ij, e_ij, beta_ij aligned)
        adjacency = tf.sparse.reorder(adjacency)
        adjacency = tf.sparse.retain(adjacency, adjacency.values > 0)
        idx = adjacency.indices                                       # (E, 2)
        a_vals = adjacency.values                                     # (E,)

        if tied_attention is None:
            s = tf.reduce_sum(h3 * self.attention_kernel_src, axis=-1)   # (N, H)
            d = tf.reduce_sum(h3 * self.attention_kernel_dst, axis=-1)   # (N, H)
            e = tf.gather(s, idx[:, 0]) + tf.gather(d, idx[:, 1])        # (E, H)
            e = tf.nn.leaky_relu(e, alpha=self.negative_slope)
            self.attentions = e
        else:
            e = tied_attention

        outs = []
        for k in range(self.heads):
            beta = tf.sparse.softmax(tf.SparseTensor(idx, e[:, k], adjacency.dense_shape))
            alpha_vals = beta.values * a_vals                          # alpha = A * beta
            if training and self.dropout_rate > 0.0:
                alpha_vals = tf.nn.dropout(alpha_vals, rate=self.dropout_rate)
            alpha = tf.SparseTensor(idx, alpha_vals, adjacency.dense_shape)
            outs.append(tf.sparse.sparse_dense_matmul(alpha, h3[:, k, :]))   # (N, C)
        out = tf.concat(outs, axis=-1)                                 # (N, H*C)
        return self._act(out)
