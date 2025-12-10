import numpy as np
import os
from abc import ABC, abstractmethod
import glob

from .client import *
from .utils import find_dirichlet_solution
from utils.viz import plot_data_distribution, plot_cluster_ratios, plot_cluster_ratios_hist, plot_data_distributions_list

class TFNetwork(ABC):

    def __init__(self, train_data, train_labels, test_data, test_labels, args, num_modalities, current_run_path, client_type) -> None:
        super().__init__()

        self.args = args
        self.clients = []
        self.num_modalities = args.num_modalities
        self.current_run_path = current_run_path
        self.build_model = self.get_bm_func()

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

        print(len(train_data_filtered), "samples after filtering train data")
        print(len(test_data[is_in_top_classes_test, :]), "samples after filtering test data")

        self.clients, self.client_weights = self.distribute_data_dirichlet(train_data_filtered, train_labels_filtered, class_indices_filtered, client_type)
        # raise KeyboardInterrupt("Stop here!")
        self.test_data = test_data[is_in_top_classes_test, :]
        self.test_labels = test_labels_filtered

        # Set up global model
        # add encoder_depth to kwargs if block_type is encoder-decoder
        g_model_kwargs = {}
        if args.block_type == 'encoder-decoder':
            g_model_kwargs['encoder_depth'] = args.encoder_depth
        self.global_model = self.build_model(input_shape=(256, 2, num_modalities), num_outputs=n_classes_filtered, activation_function='softmax', block_type=args.block_type, **g_model_kwargs)
        global_optimizer = tf.keras.optimizers.legacy.Adam(learning_rate = args.global_learning_rate)
        self.global_model.compile(optimizer = global_optimizer, loss='categorical_crossentropy', metrics=['accuracy'], jit_compile=False)
        self.metrics = np.zeros((self.args.global_rounds, 3))
        self.init_rounds = 0

        # load from checkpoint if specified in args
        if self.args.from_chkpt:
            self._load_chkpt()
            
    
    def get_bm_func(self):
        if self.args.block_type == 'encoder-decoder':
            from utils.model_ed import build_model_ed as build_model
        else:
            from utils.model import build_model

        return build_model
    
    def filter_data_ratios(self, class_indices):
        class_avail_idxs = {i: np.where(class_indices == i)[0] for i in range(self.args.n_classes)}

        # Plot the original label distribution across class labels
        cluster_nums = np.array([len(class_avail_idxs[i]) for i in range(self.args.n_classes)])
        cluster_ratios = cluster_nums / np.sum(cluster_nums)
        plot_cluster_ratios(cluster_ratios, save_dir=self.current_run_path, plt_title='Original Cluster Ratios', mode='orig')
        plot_cluster_ratios_hist(cluster_ratios, save_dir=self.current_run_path, plt_title='Original Cluster Ratios Histogram', mode='orig')

        # Filter out classes that don't meet the minimum cluster ratio
        top_classes = np.where(cluster_ratios > self.args.min_cluster_ratio)[0]

        print(f"Using {sum(cluster_ratios[top_classes])/sum(cluster_ratios) * 100 :.3f}% of the original data")

        # Plot the new label distribution across class labels
        cluster_nums_filtered = cluster_nums[top_classes]
        cluster_ratios_filtered = cluster_nums_filtered / np.sum(cluster_nums_filtered)
        plot_cluster_ratios(cluster_ratios_filtered, save_dir=self.current_run_path, plt_title='Filtered Cluster Ratios', mode='filtered')
        plot_cluster_ratios_hist(cluster_ratios_filtered, save_dir=self.current_run_path, plt_title='Filtered Cluster Ratios Histogram', mode='filtered')
        is_in_top_classes = np.array([i in top_classes for i in class_indices])

        return is_in_top_classes
    
    def distribute_data_dirichlet(self, train_data, train_labels, class_indices, client_type):
        if self.args.test_mode:
            mix_matrix_ratio_list = []
            for alpha in [0.01, 1.0, 1000.0]:
                rng = np.random.default_rng(seed=self.args.random_seed)
                for attempt in range(1, self.args.max_dirichlet_retries + 1):
                    try:
                        client_indices, mix_matrix = find_dirichlet_solution(class_indices, self.args.n_clients, alpha, rng=rng)
                        break
                    except AssertionError as e:
                        if attempt%100==0:
                            print(f"Attempt {attempt} Assertion error!")
                        if attempt == self.args.max_dirichlet_retries:
                            raise

                mix_matrix_ratios = mix_matrix / np.sum(mix_matrix, axis=1, keepdims=True)
                client_weights = np.sum(mix_matrix, axis=1)/ np.sum(mix_matrix)
                mix_matrix_ratio_list.append(mix_matrix_ratios)
            plot_data_distributions_list(mix_matrix_ratio_list, [0.1, 1.0, 1000.0], save_dir=self.current_run_path)
            # raise KeyboardInterrupt("Test mode: stopping after plotting data distributions for different alphas")
        else:
            rng = np.random.default_rng(seed=self.args.random_seed)
            for attempt in range(1, self.args.max_dirichlet_retries + 1):
                try:
                    client_indices, mix_matrix = find_dirichlet_solution(class_indices, self.args.n_clients, self.args.alpha, rng=rng)
                    break
                except AssertionError as e:
                    if attempt%10==0:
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

    @abstractmethod
    def train(self):
        raise NotImplementedError("This method should be overridden by subclasses.")
    
    def save_metrics(self, save_dir, modalities):
        filename = f"federated_{modalities}_lr_{self.args.local_learning_rate}_rounds_{self.args.global_rounds}_clients_{self.args.n_clients}_alpha_{self.args.alpha}_batch_size_{self.args.batch_size}_local_rounds_{self.args.local_rounds}.npy"
        np.save(os.path.join(save_dir, filename), self.metrics)
    
    def save_chkpt(self, save_dir, global_round):
        # Save the global model and the training history
        base_filename = f"federated_{self.args.modalities}_lr_{self.args.local_learning_rate}_rounds_{self.args.global_rounds}_clients_{self.args.n_clients}_alpha_{self.args.alpha}_batch_size_{self.args.batch_size}_local_rounds_{self.args.local_rounds}"
        # remove previously saved files if they exist
        for ext in ['_weights.keras', '_metrics.npy', '_control_variates.npz']:
            # remove files ending with the extension
            for file in os.listdir(save_dir):
                if file.endswith(ext) and base_filename in file:
                    os.remove(os.path.join(save_dir, file)) 
        self.global_model.save(os.path.join(save_dir, base_filename + f'_global_round_{global_round}_weights.keras'))
        np.save(os.path.join(save_dir, base_filename + f'_global_round_{global_round}_metrics.npy'), self.metrics)
        # Save the global control variates in the case of scaffold
        if self.args.method == 'scaffold':
            np.savez(os.path.join(save_dir, base_filename + f'_global_round_{global_round}_control_variates.npz'), **{f'c_{i}': w.numpy() for i, w in enumerate(self.c)})
    
    def _load_chkpt(self):
        parent_dir = self.current_run_path.rsplit('/', 1)[0]
        # find all instances of filename with pattern in result directory
        filename_pattern = f"federated_{self.args.modalities}_lr_{self.args.local_learning_rate}_rounds_*_clients_{self.args.n_clients}_alpha_{self.args.alpha}_batch_size_{self.args.batch_size}_local_rounds_{self.args.local_rounds}"
        # glob the parent dir for files matching the pattern
        print("Searching for pattern:", os.path.join(parent_dir, '*', filename_pattern + '_global_round_*_weights.keras'))
        weight_chkpt_files = glob.glob(os.path.join(parent_dir, '*', filename_pattern + '_global_round_*_weights.keras'))
        # weight_chkpt_files = [f for f in os.listdir(args.load_chkpt) if f.startswith(filename_pattern) and f.endswith('_weights.keras')]
        if len(weight_chkpt_files) == 0:
            raise ValueError(f"No checkpoint files found with pattern {filename_pattern}")
        # if multiple files found, get the one with the highest global round number
        if len(weight_chkpt_files) > 1:
            weight_chkpt_files.sort(key=lambda x: int(x.split('_global_round_')[1].split('_weights.keras')[0]), reverse=True)
        for weight_chkpt_file in weight_chkpt_files:
            global_round = int(weight_chkpt_file.split('_global_round_')[1].split('_weights.keras')[0])
            metric_chkpt_file = weight_chkpt_file.replace('_weights.keras', '_metrics.npy')
            if os.path.exists(os.path.join(metric_chkpt_file)):
                print(f"Loading checkpoint from directory {os.path.dirname(weight_chkpt_file)}")
                self.global_model.load_weights(os.path.join(weight_chkpt_file))
                metrics_chkpt = np.load(os.path.join(metric_chkpt_file))
                self.metrics[:metrics_chkpt.shape[0], :] = metrics_chkpt
                self.init_rounds = global_round
                if self.args.method == 'scaffold':
                    # control_variates_chkpt_file = weight_chkpt_file.replace('_weights.keras', '_control_variates.npy')
                    control_variates_chkpt_file = weight_chkpt_file.replace('_weights.keras', '_control_variates.npz')
                    if os.path.exists(os.path.join(control_variates_chkpt_file)):
                        print(f"Loading checkpoint from directory {os.path.dirname(weight_chkpt_file)}")
                        data = np.load(os.path.join(control_variates_chkpt_file))
                        self.c = [data[f'c_{i}'] for i in range(len(data.files))]
                        self.c = [tf.Variable(w, dtype=tf.float32) for w in self.c]

                        return # successfully loaded
                        # self.c = [tf.Variable(np.load(os.path.join(control_variates_chkpt_file))[i], dtype=tf.float32) for i in range(len(self.c))]
                    else:
                        continue
                else:
                    print("I know we're not scaffold")
                    return # successfully loaded
        raise FileNotFoundError(f"No matching weights and metrics checkpoint file found for config {filename_pattern}")


class FedAvgNetwork(TFNetwork):

    def __init__(self, train_data, train_labels, test_data, test_labels, args, num_modalities, current_run_path, client_type) -> None:
        super(FedAvgNetwork, self).__init__(train_data, train_labels, test_data, test_labels, args, num_modalities, current_run_path, client_type)

    def train(self):
        for round in range(self.init_rounds, self.args.global_rounds):
            print(f"Global round {round+1}")
            # print(self.global_model.get_weights())
            new_weights = [np.zeros_like(weight) for weight in self.global_model.get_weights()]
            # sampled_clients = np.random.choice(self.clients, self.args.clients_per_round, replace=False)
            # local_models = []
            for i, client in enumerate(self.clients):
                local_model_weights = client.train_once(self.global_model)
                for j in range(len(new_weights)):
                    new_weights[j] += local_model_weights[j] * self.client_weights[i]
            # Aggregate local models
            # new_weights = [np.zeros_like(weight) for weight in self.global_model.get_weights()]
            # for local_model in local_models:
            #     local_weights = local_model.get_weights()
            #     for i in range(len(new_weights)):
            #         new_weights[i] += local_weights[i]
            # new_weights = [weight / len(local_models) for weight in new_weights]
            self.global_model.set_weights(new_weights)
            # Evaluate global model
            # if round % self.args.eval_every == 0 or round == self.args.global_rounds - 1:
            #     loss, accuracy = self.global_model.evaluate(x_test_phasor, y_test, verbose=0)
            #     print(f"Global model evaluation - Loss: {loss}, Accuracy: {accuracy}")

            tf.keras.backend.clear_session()  # Clear the session to free up memory
            scores = self.global_model.evaluate(self.test_data, self.test_labels, verbose=0)
            print('comm_round: {} | global_acc: {:.3%} | global_loss: {}'.format(round+1, scores[1], scores[0]))
            
            # save metrics
            self.metrics[round, 0] = round+1 # training round
            self.metrics[round, 1] = scores[0] # loss
            self.metrics[round, 2] = scores[1] # acc

            if (round+1) % self.args.save_every == 0:
                self.save_chkpt(self.current_run_path, round+1)
        
        self.save_chkpt(self.current_run_path, self.args.global_rounds)


class SCAFFOLDNetwork(TFNetwork):

    def __init__(self, train_data, train_labels, test_data, test_labels, args, num_modalities, current_run_path, client_type) -> None:
        super(SCAFFOLDNetwork, self).__init__(train_data, train_labels, test_data, test_labels, args, num_modalities, current_run_path, client_type)

        # After building/compiling self.global_model
        self.c = [tf.zeros_like(w) for w in self.global_model.trainable_weights]  # global control variate

    def train(self):
        for round in range(self.init_rounds, self.args.global_rounds):
            print(f"Global round {round+1}")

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
            if (round+1) % self.args.save_every == 0:
                self.save_chkpt(self.current_run_path, round+1)
        
        self.save_chkpt(self.current_run_path, self.args.global_rounds)