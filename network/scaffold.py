import numpy as np
import os

from .client import *
from .utils import find_dirichlet_solution
from utils.viz import plot_data_distribution, plot_cluster_ratios, plot_cluster_ratios_hist


class SCAFFOLDNetwork(TFNetwork):

    def __init__(self, train_data, train_labels, test_data, test_labels, args, num_modalities, current_run_path, client_type) -> None:
        super().__init__()

        self.args = args
        self.clients = []
        self.num_modalities = args.num_modalities
        self.current_run_path = current_run_path

        class_indices = np.argmax(train_labels, axis=1)
        is_in_top_classes = self.filter_data_ratios(class_indices)

        # One-hot encode the labels based on the remaining number of classes
        train_data_filtered = train_data[is_in_top_classes, :]
        class_indices_filtered = class_indices[is_in_top_classes]
        remaining_classes = np.unique(class_indices_filtered)
        # print(remaining_classes, "classes remaining from train data")
        n_classes_filtered = len(remaining_classes)
        class_mapping = {old_label: new_label for new_label, old_label in enumerate(remaining_classes)}
        class_indices_filtered = np.vectorize(class_mapping.get)(class_indices_filtered)
        train_labels_filtered = np.zeros((class_indices_filtered.shape[0], n_classes_filtered))
        train_labels_filtered[np.arange(class_indices_filtered.shape[0]), class_indices_filtered] = 1
        
        # One-hot encode the test labels based on the new classes
        test_class_indices = np.argmax(test_labels, axis=1)
        is_in_top_classes_test = np.isin(test_class_indices, remaining_classes)
        test_class_indices_filtered = test_class_indices[is_in_top_classes_test]
        test_class_indices_filtered = np.vectorize(class_mapping.get)(test_class_indices_filtered)
        test_labels_filtered = np.zeros((test_class_indices_filtered.shape[0], n_classes_filtered))
        test_labels_filtered[np.arange(test_class_indices_filtered.shape[0]), test_class_indices_filtered] = 1

        self.clients, self.client_weights = self.distribute_data_dirichlet(train_data_filtered, train_labels_filtered, class_indices_filtered, client_type)

        self.test_data = test_data[is_in_top_classes_test, :]
        self.test_labels = test_labels_filtered
        # raise KeyboardInterrupt("Stop here!")

        # Set up global model
        self.global_model = build_model(input_shape=(256, 2, num_modalities), num_outputs=n_classes_filtered, activation_function='softmax', block_type=args.block_type)
        global_optimizer = tf.keras.optimizers.legacy.Adam(learning_rate = args.global_learning_rate)
        self.global_model.compile(optimizer = global_optimizer, loss='categorical_crossentropy', metrics=['accuracy'], jit_compile=False)

        # After building/compiling self.global_model
        self.c = [tf.zeros_like(w) for w in self.global_model.trainable_weights]  # global control variate
    
    def filter_data_ratios(self, class_indices):
        class_avail_idxs = {i: np.where(class_indices == i)[0] for i in range(self.args.n_classes)}

        # Plot the original label distribution across class labels
        cluster_nums = np.array([len(class_avail_idxs[i]) for i in range(self.args.n_classes)])
        cluster_ratios = cluster_nums / np.sum(cluster_nums)
        plot_cluster_ratios(cluster_ratios, save_dir=self.current_run_path, plt_title='Original Cluster Ratios')
        plot_cluster_ratios_hist(cluster_ratios, save_dir=self.current_run_path, plt_title='Original Cluster Ratios Histogram')

        # Filter out classes that don't meet the minimum cluster ratio
        top_classes = np.where(cluster_ratios > self.args.min_cluster_ratio)[0]

        print(f"Using {sum(cluster_ratios[top_classes])/sum(cluster_ratios) * 100 :.3f}% of the original data")

        # Plot the new label distribution across class labels
        cluster_nums_filtered = cluster_nums[top_classes]
        cluster_ratios_filtered = cluster_nums_filtered / np.sum(cluster_nums_filtered)
        plot_cluster_ratios(cluster_ratios_filtered, save_dir=self.current_run_path, plt_title='Filtered Cluster Ratios')
        plot_cluster_ratios_hist(cluster_ratios_filtered, save_dir=self.current_run_path, plt_title='Filtered Cluster Ratios Histogram')
        is_in_top_classes = np.array([i in top_classes for i in class_indices])

        return is_in_top_classes
    
    def distribute_data_dirichlet(self, train_data, train_labels, class_indices, client_type):
        rng = np.random.default_rng(seed=self.args.random_seed)
        for attempt in range(1, self.args.max_dirichlet_retries + 1):
            try:
                client_indices, mix_matrix = find_dirichlet_solution(class_indices, self.args.n_clients, self.args.alpha, rng=rng)
                break
            except AssertionError as e:
                if attempt%1000==0:
                    print(f"Attempt {attempt} Assertion error!")
                if attempt == self.args.max_dirichlet_retries:
                    raise

        mix_matrix_ratios = mix_matrix / np.sum(mix_matrix, axis=1, keepdims=True)
        client_weights = np.sum(mix_matrix, axis=1)/ np.sum(mix_matrix)
        plot_data_distribution(self.args.n_clients, mix_matrix.shape[1], self.args.alpha, mix_matrix_ratios, save_dir=self.current_run_path)
        clients = []
        for client_id in range(self.args.n_clients):
            print(len(client_indices[client_id]), "samples for client", client_id)
            client_data = train_data[client_indices[client_id]]
            client_labels = train_labels[client_indices[client_id]]
            clients.append(client_type(client_data, client_labels, self.args, mix_matrix.shape[1]))

        return clients, client_weights

    def train(self):
        self.metrics = np.zeros((self.args.global_rounds, 3))
        for round in range(self.args.global_rounds):
            print(f"Global round {round}")

            # === SCAFFOLD: accumulate model weights and c_i deltas ===
            # Model aggregation (keep your weighting, or switch to simple average by toggling below)
            use_simple_average = getattr(self.args, "scaffold_simple_average", True)

            if use_simple_average:
                # simple arithmetic mean over clients
                agg_weights = None
            else:
                # weighted by your precomputed data ratios
                agg_weights = [np.zeros_like(w) for w in self.global_model.get_weights()]

            # for global c update
            ci_delta_sums = [tf.zeros_like(w) for w in self.global_model.trainable_weights]
            num_participants = len(self.clients)  # adjust if you sample

            for i, client in enumerate(self.clients):
                local_weights, ci_delta = client.train_once(self.global_model, self.c)

                if use_simple_average:
                    if agg_weights is None:
                        # initialize with the first client's shapes
                        agg_weights = [np.array(w, copy=True) for w in local_weights]
                    else:
                        for j in range(len(agg_weights)):
                            agg_weights[j] += local_weights[j]
                else:
                    for j in range(len(agg_weights)):
                        agg_weights[j] += local_weights[j] * self.client_weights[i]

                # sum c_i deltas
                for j, d in enumerate(ci_delta):
                    ci_delta_sums[j] = ci_delta_sums[j] + tf.convert_to_tensor(d)

            # finish aggregation
            if use_simple_average:
                agg_weights = [w / float(num_participants) for w in agg_weights]

            # set new global model weights
            self.global_model.set_weights(agg_weights)

            # === SCAFFOLD: update global control variate ===
            avg_ci_delta = [d / float(num_participants) for d in ci_delta_sums]
            self.c = [c_w + dc_w for c_w, dc_w in zip(self.c, avg_ci_delta)]

            # Evaluate
            tf.keras.backend.clear_session()
            scores = self.global_model.evaluate(self.test_data, self.test_labels, verbose=0)
            print('comm_round: {} | global_acc: {:.3%} | global_loss: {}'.format(round+1, scores[1], scores[0]))

            self.metrics[round, 0] = round + 1
            self.metrics[round, 1] = scores[0]
            self.metrics[round, 2] = scores[1]
    
    def save_metrics(self, save_dir, modalities):
        filename = f"federated_{modalities}_lr_{self.args.local_learning_rate}_rounds_{self.args.global_rounds}_clients_{self.args.n_clients}_alpha_{self.args.alpha}_batch_size_{self.args.batch_size}_local_rounds_{self.args.local_rounds}.npy"
        np.save(os.path.join(save_dir, filename), self.metrics)