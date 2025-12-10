import os
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'  # Suppress TensorFlow INFO and WARNING messages
import tensorflow as tf
tf.get_logger().setLevel('ERROR')  # Suppress TensorFlow warnings and info logs

from tensorflow import keras
#For our CNN model:
from keras.layers import Conv2D, BatchNormalization, Activation, MaxPooling2D, ReLU, Input, Add, Dense, Flatten, Dropout
#allows for a model build that's more complicated than a basic sequential:
from keras.models import Model
from sklearn import utils

from keras import layers, models
from keras.utils import to_categorical

import numpy as np
import pickle
import matplotlib.pyplot as plt
from collections import defaultdict

from argparse import ArgumentParser
import time
import utils
import network

np.random.seed(42)  # For reproducibility
tf.random.set_seed(42)  # For reproducibility in TensorFlow
tf.keras.backend.clear_session()

## Define an argparse with the following arguments:
## args=type('obj', (object,), {
    # 'n_clients': 10,
    # 'n_classes': 163,
    # 'num_modalities': 1,
    # 'alpha': 100000,
    # 'local_rounds': 3,
    # 'global_rounds': 50,
    # 'batch_size':32,
    # 'local_learning_rate': 0.0003,
    # 'max_dirichlet_trials': 1000000,
    # 'min_cluster_ratio': 0.014,
    # 'random_seed': 21,
    # 'max_dirichlet_retries': 100000,
    # 'global_learning_rate': 0.0001}

def parse_args():
    parser = ArgumentParser()
    parser.add_argument('--n_clients', type=int, default=10)
    parser.add_argument('--n_classes', type=int, default=163)
    parser.add_argument('--alpha', type=float, default=100000)
    parser.add_argument('--local_rounds', type=int, default=3)
    parser.add_argument('--global_rounds', type=int, default=50)
    parser.add_argument('--batch_size', type=int, default=32)
    parser.add_argument('--local_learning_rate', type=float, default=0.0003)
    parser.add_argument('--max_dirichlet_trials', type=int, default=1000000)
    parser.add_argument('--min_cluster_ratio', type=float, default=0.014)
    parser.add_argument('--random_seed', type=int, default=21)
    parser.add_argument('--max_dirichlet_retries', type=int, default=100000)
    parser.add_argument('--global_learning_rate', type=float, default=0.0001)
    parser.add_argument('--modalities', type=str, default='multimodal', choices=['multimodal', 'phasor', 'freq', 'raw', 'raw_freq', 'raw_phasor', 'freq_phasor'])
    parser.add_argument('--data_path', type=str, default='./data')
    parser.add_argument('--dataset', type=str, default='orbit', choices=['orbit', 'oracle'])
    parser.add_argument('--result_path', type=str, default='./results')
    parser.add_argument('--method', type=str, default='fedavg', choices=['fedavg', 'fedprox', 'scaffold'])
    parser.add_argument('--mu', type=float, default=None, help='FedProx proximal term constant')
    parser.add_argument('--scaffold_simple_average', action='store_true')
    parser.add_argument('--block_type', type=str, default='residual', choices=['normal', 'residual', 'encoder-decoder', 'residual_small'])
    parser.add_argument('--encoder_depth', type=int, default=2, help='Depth of the encoder-decoder model')
    parser.add_argument('--save_every', type=int, default=10, help='Frequency (in global rounds) to save model and metrics checkpoints')
    parser.add_argument('--from_chkpt', action='store_true', help='Whether to load global model and metrics from a checkpoint')
    parser.add_argument('--test_mode', action='store_true', help='If set, will run in test mode with limited data and rounds for quick debugging')

    # -------- first pass: only to read --dataset --------
    pre, _ = parser.parse_known_args()

    # -------- conditionally add oracle-only flags --------
    if pre.dataset == 'oracle':
        grp = parser.add_argument_group('oracle-only')
        grp.add_argument('--distance', type=int, default=62, help='which oracle subset to read from')
        grp.add_argument('--length', type=int, default=256, help='length of each sample')
        grp.add_argument('--overlap', type=float, default=0.5, help='ratio of overlap between samples')
        grp.add_argument('--test_ratio', type=float, default=0.0032, help='ratio of data to use for testing')
        grp.add_argument('--samples_per_radio', type=int, default=None, help='number of samples to create per radio')
        # add more oracle-only args here if needed
        # grp.add_argument('--oracle-mode', choices=['a','b'], default='a')

    # -------- final parse with full schema --------
    return parser.parse_args()

args = parse_args()

if args.dataset == 'oracle':
    path_middle_args = [f'{args.dataset}', f'{args.method}_hyperparams', args.modalities, f"{args.n_clients}_{args.alpha}_{args.local_rounds}_{args.block_type}"]
else:
    path_middle_args = [f'{args.method}_hyperparams', args.modalities, f"{args.n_clients}_{args.alpha}_{args.local_rounds}_{args.block_type}"]

if args.method == 'fedprox':
    path_middle_args.append(f'mu_{args.mu}')
if args.block_type == 'encoder-decoder':
    path_middle_args.append(f'depth_{args.encoder_depth}')
current_run_path = utils.startup.create_result_dir(args.result_path, path_middle_args)


##########################
##### Pre-processing #####
##########################

if args.dataset == 'orbit':
    (x_train, y_train), (x_test, y_test) = utils.data.read_train_test_orbit(args.data_path)
elif args.dataset == 'oracle':
    (x_train, y_train), (x_test, y_test) = utils.data.read_train_test_oracle(args)

#assigning the training data:
# x_train = combined_data
# y_train = labels
# #assigning the testing data:
# x_test = combined_data_test
# y_test = labels_test

# converting training and testing data to frequency domain
x_train_freq = utils.data.convert_to_freq_domain(x_train)
x_test_freq = utils.data.convert_to_freq_domain(x_test)

x_train_phasor = utils.data.extract_phasor_info(x_train)
x_test_phasor = utils.data.extract_phasor_info(x_test)


if args.modalities == 'multimodal':
    x_train_multimodal = np.stack((x_train, x_train_freq, x_train_phasor), axis=-1)
    x_test_multimodal = np.stack((x_test, x_test_freq, x_test_phasor), axis=-1)
    args.num_modalities = 3
elif args.modalities == 'phasor':
    x_train_multimodal = x_train_phasor.reshape(x_train_phasor.shape[0], x_train_phasor.shape[1], x_train_phasor.shape[2], 1)
    x_test_multimodal = x_test_phasor.reshape(x_test_phasor.shape[0], x_test_phasor.shape[1], x_test_phasor.shape[2], 1)
    args.num_modalities = 1
elif args.modalities == 'freq':
    x_train_multimodal = x_train_freq.reshape(x_train_freq.shape[0], x_train_freq.shape[1], x_train_freq.shape[2], 1)
    x_test_multimodal = x_test_freq.reshape(x_test_freq.shape[0], x_test_freq.shape[1], x_test_freq.shape[2], 1)
    args.num_modalities = 1
elif args.modalities == 'raw':
    x_train_multimodal = x_train.reshape(x_train.shape[0], x_train.shape[1], x_train.shape[2], 1)
    x_test_multimodal = x_test.reshape(x_test.shape[0], x_test.shape[1], x_test.shape[2], 1)
    args.num_modalities = 1
elif args.modalities == 'raw_freq':
    x_train_multimodal = np.stack((x_train, x_train_freq), axis=-1)
    x_test_multimodal = np.stack((x_test, x_test_freq), axis=-1)
    args.num_modalities = 2
elif args.modalities == 'raw_phasor':
    x_train_multimodal = np.stack((x_train, x_train_phasor), axis=-1)
    x_test_multimodal = np.stack((x_test, x_test_phasor), axis=-1)
    args.num_modalities = 2
elif args.modalities == 'freq_phasor':
    x_train_multimodal = np.stack((x_train_freq, x_train_phasor), axis=-1)
    x_test_multimodal = np.stack((x_test_freq, x_test_phasor), axis=-1)
    args.num_modalities = 2


print(x_train_multimodal.shape, "training data shape")


if args.method == 'fedavg':
    sample_network = network.FedAvgNetwork(x_train_multimodal, y_train, x_test_multimodal, y_test, args, num_modalities=args.num_modalities, current_run_path=current_run_path, client_type=network.FedAvgClient)
elif args.method == 'fedprox':
    assert args.mu is not None, "Please specify a value for mu when using FedProx."
    sample_network = network.FedAvgNetwork(x_train_multimodal, y_train, x_test_multimodal, y_test, args, num_modalities=args.num_modalities, current_run_path=current_run_path, client_type=network.FedProxClient)
elif args.method == 'scaffold':
    sample_network = network.SCAFFOLDNetwork(x_train_multimodal, y_train, x_test_multimodal, y_test, args, num_modalities=args.num_modalities, current_run_path=current_run_path, client_type=network.SCAFFOLDClient)
# raise KeyboardInterrupt("Stop here!")
sample_network.train()
# sample_network.save_metrics(current_run_path, args.modalities)