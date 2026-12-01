import tensorflow as tf
from tensorflow.keras import layers

class GATConv(layers.Layer):
    def __init__(
        self,
        n_features,
        n_channels,
        heads=1,
        activation=None,
        skip_connection=True,
        _attention=False,
        negative_slope=0.2,
        dropout_rate=0.0,
        _alpha=True,
        **kwargs
    ):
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

        self.kernel = self.add_weight(
            shape=(n_features, self.heads * self.n_channels),
            initializer='glorot_uniform',
            name='kernel'
        )

        if self._attention and self._alpha:
            self.attention_kernel_src = self.add_weight(
                shape=(1, self.heads, self.n_channels),
                initializer='glorot_uniform',
                name='attention_kernel_src'
            )
            self.attention_kernel_dst = self.add_weight(
                shape=(1, self.heads, self.n_channels),
                initializer='glorot_uniform',
                name='attention_kernel_dst'
            )

    def call(self, inputs, tied_attention=None):
        features, adjacency = inputs

        # Linear transform: (N,F) -> (N,H*C) -> (N,H,C)
        features_transformed = tf.matmul(features, self.kernel)
        features_transformed = tf.reshape(features_transformed, (-1, self.heads, self.n_channels))

        if not self._attention:
            features_transformed = tf.reshape(features_transformed, (-1, self.heads * self.n_channels))
            return self.activation(features_transformed) if self.activation is not None else features_transformed

        if tied_attention is None:
            # alpha_src, alpha_dst: (N, H)
            alpha_src = tf.reduce_sum(features_transformed * self.attention_kernel_src, axis=-1)
            alpha_dst = tf.reduce_sum(features_transformed * self.attention_kernel_dst, axis=-1)

            # pairwise per-head attention scores: (N, N, H)
            attention_scores = tf.expand_dims(alpha_src, axis=1) + tf.expand_dims(alpha_dst, axis=0)
            self.attentions = attention_scores
        else:
            attention_scores = tied_attention  # expected shape (N, N, H)

        # adjacency sparse -> dense: (N, N)
        adj_dense = tf.sparse.to_dense(adjacency)
        adj_dense = tf.expand_dims(adj_dense, axis=-1)  # (N, N, 1)

        # mask non-edges before softmax
        neg_inf = tf.constant(-1e9, dtype=attention_scores.dtype)
        attention_scores_weighted = tf.where(adj_dense > 0, attention_scores, neg_inf)

        attention_scores_weighted = tf.nn.leaky_relu(attention_scores_weighted, alpha=self.negative_slope)

        # normalize across neighbors dimension
        attention_coefficients = tf.nn.softmax(attention_scores_weighted, axis=1)  # (N, N, H)
        attention_coefficients = tf.nn.dropout(attention_coefficients, rate=self.dropout_rate)

        # aggregate neighbors: (N, N, H) x (N, H, C) -> (N, H, C)
        output_features = tf.einsum("ijh,jhc->ihc", attention_coefficients, features_transformed)

        output_features = tf.reshape(output_features, (-1, self.heads * self.n_channels))

        if self.activation is not None:
            output_features = self.activation(output_features)

        return output_features