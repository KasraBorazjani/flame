import tensorflow as tf
from tensorflow import keras
from keras import optimizers
import numpy as np
from abc import ABC, abstractmethod

class TFClient(ABC):

    def __init__(self, data, labels, args, n_classes) -> None:
        super().__init__()
        self.data = data
        self.labels = labels
        self.args = args
        self.n_classes = n_classes
        self.build_model = self.get_bm_func()
        self.model_kwargs = {}
        if args.block_type == 'encoder-decoder':
            self.model_kwargs['encoder_depth'] = args.encoder_depth

    def get_bm_func(self):
        if self.args.block_type == 'encoder-decoder':
            from utils.model_ed import build_model_ed as build_model
        else:
            from utils.model import build_model
        
        return build_model

    def sync_params(self, global_model):
        self.model.load_state_dict(global_model.state_dict())

    @abstractmethod
    def train_once(self, global_model):
        raise NotImplementedError("This method should be overridden by subclasses.")
        

class FedAvgClient(TFClient):

    def __init__(self, data, labels, args, n_classes) -> None:
        super().__init__(data, labels, args, n_classes)
    
    def train_once(self, global_model):
        local_model = self.build_model(input_shape=(256, 2, self.args.num_modalities), num_outputs=self.n_classes, activation_function='softmax', block_type=self.args.block_type, **self.model_kwargs)
        #Defines the preferred optimizer function with our desired learning rate for each local model:
        local_optimizer = tf.keras.optimizers.legacy.Adam(learning_rate = self.args.local_learning_rate)
        #prepares the model for training
        local_model.compile(optimizer=local_optimizer, loss='categorical_crossentropy', metrics=['accuracy'], jit_compile=False)
        #sets the initial weights of the local model to be those of the global model
        local_model.set_weights(global_model.get_weights())
        available_idxs = np.arange(self.data.shape[0])
        for _ in range(self.args.local_rounds):
            # select batch
            if len(available_idxs) < self.args.batch_size:
                rand_values = available_idxs
            else:
                rand_values = np.random.choice(available_idxs, self.args.batch_size, replace=False)
                available_idxs = np.setdiff1d(available_idxs, rand_values)
            # Train local model
            local_model.train_on_batch(self.data[rand_values, :, :, :], self.labels[rand_values, :])
            # If all data is used, reset available indices
            if len(available_idxs) == 0:
                available_idxs = np.arange(self.data.shape[0])
                # Shuffle the data indices for the next round
                np.random.shuffle(available_idxs)
        # Return the updated local model
        return local_model.get_weights()


class FedProxClient(TFClient):

    def __init__(self, data, labels, args, n_classes) -> None:
        super(FedProxClient, self).__init__(data, labels, args, n_classes)

    def _fedprox_term(self, model, w0, mu):
        prox = tf.constant(0.0, dtype=tf.float32)
        for w, w_init in zip(model.trainable_weights, w0):
            prox += tf.reduce_sum(tf.square(w - w_init))
        return 0.5 * mu * prox
    
    def _snapshot_trainable(self, model):
        # Detached copy of current trainable weights (global snapshot)
        return [tf.identity(w) for w in model.trainable_weights]

    def train_once(self, global_model): 
        local_model = self.build_model(input_shape=(256, 2, self.args.num_modalities), num_outputs=self.n_classes, activation_function='softmax', block_type=self.args.block_type)
        #Defines the preferred optimizer function with our desired learning rate for each local model:
        local_optimizer = tf.keras.optimizers.legacy.Adam(learning_rate = self.args.local_learning_rate)
        loss_fn = tf.keras.losses.CategoricalCrossentropy(from_logits=False)
        train_acc = tf.keras.metrics.CategoricalAccuracy()
        #sets the initial weights of the local model to be those of the global model
        local_model.set_weights(global_model.get_weights())
        available_idxs = np.arange(self.data.shape[0])

        # === FedProx: snapshot global weights after sync ===
        w0 = self._snapshot_trainable(local_model)
        mu = self.args.mu  # default if not set

        for _ in range(self.args.local_rounds):
            # select batch
            if len(available_idxs) < self.args.batch_size:
                rand_values = available_idxs
            else:
                rand_values = np.random.choice(available_idxs, self.args.batch_size, replace=False)
                available_idxs = np.setdiff1d(available_idxs, rand_values)
            x = tf.convert_to_tensor(self.data[rand_values, :, :, :], dtype=tf.float32)
            y = tf.convert_to_tensor(self.labels[rand_values, :], dtype=tf.float32)

            with tf.GradientTape() as tape:
                y_pred = local_model(x, training=True)
                task_loss = loss_fn(y, y_pred)
                prox_loss = self._fedprox_term(local_model, w0, mu)
                loss = task_loss + prox_loss
            
            grads = tape.gradient(loss, local_model.trainable_weights)
            local_optimizer.apply_gradients(zip(grads, local_model.trainable_weights))
            train_acc.update_state(y, y_pred)

            # If all data is used, reset available indices
            if len(available_idxs) == 0:
                available_idxs = np.arange(self.data.shape[0])
                # Shuffle the data indices for the next round
                np.random.shuffle(available_idxs)
        # Return the updated local model
        return local_model.get_weights()

class SCAFFOLDClient(TFClient):

    def __init__(self, data, labels, args, n_classes) -> None:
        super(SCAFFOLDClient, self).__init__(data, labels, args, n_classes)
        self.c_i = None

    def _zeros_like_trainable(self, model):
        return [tf.zeros_like(w) for w in model.trainable_weights]

    def train_once(self, global_model, global_c): 
        local_model = self.build_model(input_shape=(256, 2, self.args.num_modalities), num_outputs=self.n_classes, activation_function='softmax', block_type=self.args.block_type)
        #Defines the preferred optimizer function with our desired learning rate for each local model:
        local_optimizer = tf.keras.optimizers.legacy.SGD(learning_rate = self.args.local_learning_rate)
        loss_fn = tf.keras.losses.CategoricalCrossentropy(from_logits=False)
        #sets the initial weights of the local model to be those of the global model
        local_model.set_weights(global_model.get_weights())
        # Initialize client's control variate if first time
        if self.c_i is None:
            self.c_i = self._zeros_like_trainable(local_model)
        # Align shapes/order
        assert len(self.c_i) == len(local_model.trainable_weights), "c_i/trainables mismatch"
        assert len(global_c) == len(local_model.trainable_weights), "c/trainables mismatch"
        # Snapshot initial trainable weights (w0)
        w0 = [tf.identity(w) for w in local_model.trainable_weights]
        # We’ll need c_i_old to compute the delta we return to the server
        c_i_old = [tf.identity(t) for t in self.c_i]

        available_idxs = np.arange(self.data.shape[0])
        steps = 0 # number of gradient updates (τ in SCAFFOLD)

        for _ in range(self.args.local_rounds):
            # select batch
            if len(available_idxs) < self.args.batch_size:
                rand_values = available_idxs
            else:
                rand_values = np.random.choice(available_idxs, self.args.batch_size, replace=False)
                available_idxs = np.setdiff1d(available_idxs, rand_values)
            
            x = tf.convert_to_tensor(self.data[rand_values, :, :, :], dtype=tf.float32)
            y = tf.convert_to_tensor(self.labels[rand_values, :], dtype=tf.float32)
    
            # SCAFFOLD training
            with tf.GradientTape() as tape:
                y_pred = local_model(x, training=True)
                task_loss = loss_fn(y, y_pred)
            
            grads = tape.gradient(task_loss, local_model.trainable_weights)

            # SCAFFOLD gradient correction: g' = g - c_i + c
            corrected_grads = [
                g - c_i_w + c_w
                for g, c_i_w, c_w in zip(grads, self.c_i, global_c)
            ]
            local_optimizer.apply_gradients(zip(corrected_grads, local_model.trainable_weights))
            steps += 1

            # If all data is used, reset available indices
            if len(available_idxs) == 0:
                available_idxs = np.arange(self.data.shape[0])
                # Shuffle the data indices for the next round
                np.random.shuffle(available_idxs)
        
        # Update client control variate:
        # c_i_new = c_i_old - c + (1 / (steps * lr)) * (w0 - w_T)
        lr = float(self.args.local_learning_rate)
        scale = 1.0 / max(1, steps) / lr
        c_i_new = [
            c_i_old_w - c_w + scale * (w0_w - w_w)
            for (c_i_old_w, c_w, w0_w, w_w)
            in zip(c_i_old, global_c, w0, local_model.trainable_weights)
        ]

        # Compute delta to send back to server; then store new c_i locally
        c_i_delta = [new - old for new, old in zip(c_i_new, self.c_i)]
        self.c_i = [tf.identity(new) for new in c_i_new]

        # Return the updated local model
        return local_model.get_weights(), [d.numpy() for d in c_i_delta]
