import numpy as np
import os

try:
    import tensorflow as tf
    from tensorflow.keras import layers, Model
    from sklearn.utils import class_weight
    _HAS_TF = True
except ImportError:
    _HAS_TF = False
    tf = None


if _HAS_TF:
    class GradientReversalLayer(layers.Layer):
        """Gradient Reversal Layer for adversarial debiasing.

        During forward pass, acts as identity. During backward pass,
        negates the gradient to remove sensitive attribute information.
        """

        def __init__(self, hp_lambda=1.0, **kwargs):
            super().__init__(**kwargs)
            self.hp_lambda = hp_lambda

        def call(self, x):
            @tf.custom_gradient
            def _reverse(x):
                def grad(dy):
                    return -self.hp_lambda * dy
                return x, grad
            return _reverse(x)


class AdversarialDebiasedLSTM:
    """LSTM with adversarial debiasing via gradient reversal.

    Architecture:
        Input(1, n_features) -> LSTM(128) -> Dropout(0.3) ->
            mortality_head: Dense(1, sigmoid)
            gender_head: GRL -> Dense(1, sigmoid)
    """

    def __init__(self, n_features=14, lstm_units=128, grl_lambda=1.0):
        self.n_features = n_features
        self.lstm_units = lstm_units
        self.grl_lambda = grl_lambda
        self.model = None
        self._fallback = not _HAS_TF
        self._weights = None  # numpy fallback weights

    def build(self):
        if self._fallback:
            # Numpy fallback: random weights for testing
            self._weights = np.random.randn(self.n_features, 1) * 0.1
            return self

        input_layer = layers.Input(shape=(1, self.n_features))
        lstm_out = layers.LSTM(self.lstm_units)(input_layer)
        shared = layers.Dropout(0.3)(lstm_out)

        # Mortality prediction head
        mort_output = layers.Dense(1, activation='sigmoid', name='mortality')(shared)

        # Adversary head with gradient reversal
        grl = GradientReversalLayer(hp_lambda=self.grl_lambda)(shared)
        gender_output = layers.Dense(1, activation='sigmoid', name='gender')(grl)

        self.model = Model(inputs=input_layer, outputs=[mort_output, gender_output])
        return self

    def train(self, X_train, y_mortality, y_gender, epochs=50, batch_size=64):
        """Custom training loop with adversarial debiasing."""
        if self._fallback:
            print("WARNING: TensorFlow not available. Using numpy fallback (no real training).")
            if self._weights is None:
                self.build()
            return

        if self.model is None:
            self.build()

        optimizer = tf.keras.optimizers.Adam(1e-3)
        bce = tf.keras.losses.BinaryCrossentropy()

        # Compute class weights for imbalanced mortality
        cw = class_weight.compute_class_weight(
            class_weight="balanced",
            classes=np.unique(y_mortality),
            y=y_mortality
        )
        cw_dict = {0: cw[0], 1: cw[1]}

        # Reshape for LSTM: (batch, 1, features)
        if len(X_train.shape) == 2:
            X_train = X_train.reshape(X_train.shape[0], 1, X_train.shape[1])

        n_samples = X_train.shape[0]

        for epoch in range(epochs):
            idx = np.random.permutation(n_samples)
            X_shuffled = X_train[idx]
            y_mort_shuffled = y_mortality[idx]
            y_gender_shuffled = y_gender[idx]

            epoch_loss = 0.0
            n_batches = 0

            for start in range(0, n_samples, batch_size):
                end = start + batch_size
                X_batch = X_shuffled[start:end]
                y_mort_batch = y_mort_shuffled[start:end]
                y_gender_batch = y_gender_shuffled[start:end]

                with tf.GradientTape() as tape:
                    mort_pred, gender_pred = self.model(X_batch, training=True)
                    weights = np.array([cw_dict[int(y)] for y in y_mort_batch]).reshape(-1, 1)
                    loss_mort = tf.reduce_mean(bce(y_mort_batch, mort_pred) * weights)
                    loss_gender = tf.reduce_mean(bce(y_gender_batch, gender_pred))
                    loss_total = loss_mort + loss_gender

                grads = tape.gradient(loss_total, self.model.trainable_variables)
                optimizer.apply_gradients(zip(grads, self.model.trainable_variables))

                epoch_loss += loss_total.numpy()
                n_batches += 1

            if (epoch + 1) % 10 == 0:
                avg_loss = epoch_loss / max(n_batches, 1)
                print(f"Epoch {epoch+1}/{epochs} - Loss: {avg_loss:.4f}")

    def predict_mortality(self, X) -> np.ndarray:
        """Return mortality probabilities."""
        if self._fallback:
            if len(X.shape) == 3:
                X = X.reshape(X.shape[0], X.shape[2])
            logits = X @ self._weights
            return (1 / (1 + np.exp(-logits))).ravel()

        if len(X.shape) == 2:
            X = X.reshape(X.shape[0], 1, X.shape[1])
        mort_pred, _ = self.model.predict(X, verbose=0)
        return mort_pred.ravel()

    def predict_gender(self, X) -> np.ndarray:
        """Return gender predictions (for bias auditing)."""
        if self._fallback:
            return np.full(X.shape[0], 0.5)

        if len(X.shape) == 2:
            X = X.reshape(X.shape[0], 1, X.shape[1])
        _, gender_pred = self.model.predict(X, verbose=0)
        return gender_pred.ravel()

    def save(self, path: str):
        """Save model weights."""
        os.makedirs(os.path.dirname(path) if os.path.dirname(path) else '.', exist_ok=True)
        if self._fallback:
            np.save(path, self._weights)
        else:
            self.model.save_weights(path)

    def load(self, path: str):
        """Load model weights. Must call build() first."""
        if self._fallback:
            if self._weights is None:
                self.build()
            if os.path.exists(path + '.npy'):
                self._weights = np.load(path + '.npy')
            return self
        if self.model is None:
            self.build()
        self.model.load_weights(path)
        return self
