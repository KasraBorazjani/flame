import os
from tensorflow import keras
from keras.utils import to_categorical
import numpy as np
import pickle
import matplotlib.pyplot as plt
import json
from sklearn.model_selection import train_test_split


# WIFI = 0
# WIFI_PREAM = WIFI + 0
# WIFI_PLD = WIFI +  1
# WIFI_PLD2 = WIFI + 2

# WIFI2 = 10
# WIFI2_PREAM = WIFI2 + 0 #?


# WIFI3 = 20
# WIFI3_PREAM = WIFI3 + 0 #?

# WIFI4 = 30
# WIFI4_PREAM = WIFI4 + 0 #?

# WIFI5 = 40
# WIFI5_PREAM = WIFI5 + 0 #?


# def load_from_disk(root_dir, dataset_index):
#     if dataset_index == WIFI_PREAM:
#         dataset_name = 'grid_2019_12_25.pkl'
#     elif dataset_index == WIFI2_PREAM:
#         dataset_name = 'grid_2020_02_03.pkl'
#     elif dataset_index == WIFI3_PREAM:
#         dataset_name = 'grid_2020_02_04.pkl'
#     elif dataset_index == WIFI4_PREAM:
#         dataset_name = 'grid_2020_02_05.pkl'
#     elif dataset_index == WIFI5_PREAM:
#         dataset_name = 'grid_2020_02_06.pkl'

#     else:
#         raise ValueError('Wrong dataset index')
#     #Originally the following line said:    dataset_path = root_dir + dataset_name
#     dataset_path = os.path.join(root_dir, dataset_name)
#     with open(dataset_path,'rb') as f:
#         dataset = pickle.load(f)
#     return dataset

#################################
# Pre-processing ORBIT dataset #
#################################

# Merge multiple datasets
def merge_datasets(datasets):
    # Merge node lists
    full_list = []
    for d in datasets:
        full_list = full_list + d['node_list']
    full_list = sorted(list(set(full_list)))

    # Initialize destination dataset
    full_dataset = {}
    full_dataset['node_list'] = full_list
    full_dataset['data'] = [[] for i in range(len(full_list))]
    full_dataset['data']
    # Place data in lists for each node
    for d in datasets:
        for src_i,src_n in enumerate(d['node_list']):
            dest_i = full_dataset['node_list'].index(src_n)
            full_dataset['data'][dest_i].append(d['data'][src_i])

    # Merge lists for each node and shuffle
    for i,d in enumerate(full_dataset['data']):
        if len(d)==1:
            dd = d[0]
        else:
            dd = np.concatenate(d)
        full_dataset['data'][i] = dd
        np.random.shuffle(full_dataset['data'][i])
    return full_dataset



def fetch_mdatasets(root_dir):

    # collect all the .pkl files in root_dir
    data_files = [f for f in os.listdir(root_dir) if f.endswith('.pkl')]
    data_files = sorted(data_files)
    train_datasets = []
    for i, data_file in enumerate(data_files):
        dataset_path = os.path.join(root_dir, data_file)
        with open(dataset_path,'rb') as f:
            dataset = pickle.load(f)
        train_datasets.append(dataset)
        if i == len(data_files) - 2:
            break
    train_dataset =  merge_datasets(train_datasets)

    # Load test dataset
    dataset_path = os.path.join(root_dir, data_files[-1])
    with open(dataset_path,'rb') as f:
        test_dataset = pickle.load(f)

    ## Get the number of samples in each dataset
    num_train_samples = sum([arr.shape[0] for arr in train_dataset['data']])
    num_test_samples = sum([arr.shape[0] for arr in test_dataset['data']])
    print(f"Number of training samples: {num_train_samples}")
    print(f"Number of testing samples: {num_test_samples}")

    return (train_dataset,test_dataset)


def one_hot_encode(data, key_indices):
    labels = []
    start_idx = 0
    for i, num_samples in enumerate( [arr.shape[0] for arr in data]):
        labels.extend([key_indices[i]] * num_samples)
        start_idx += num_samples

    labels = np.array(labels)

    return to_categorical(labels, num_classes=163)


def read_train_test_orbit(root_dir):

    dataset, test_dataset = fetch_mdatasets(root_dir)

    key_values = dataset['node_list']
    data = dataset['data']

    key_values_test = test_dataset['node_list']
    data_test = test_dataset['data']

    #for training data:
    combined_data = np.concatenate(data, axis=0)
    #for testing data:
    combined_data_test = np.concatenate(data_test, axis=0)


    #for training data:
    key_indices = np.arange(len(key_values))

    #for testing data:
    key_indices_test = []
    for i in key_values_test:
        j = key_values.index(i)
        key_indices_test.append(j)

    key_indices_test = np.array(key_indices_test)

    labels = one_hot_encode(data, key_indices)
    labels_test = one_hot_encode(data_test, key_indices_test)

    return (combined_data, labels), (combined_data_test, labels_test)


#################################
# Pre-processing ORACLE dataset #
#################################

def power_norm(x):
    for i in range(x.shape[0]):
        max_power = (np.power(x[i,0,:],2) + np.power(x[i,1,:],2)).max()
        x[i] = x[i] / np.power(max_power, 1/2)
    return x

def WiFi_Dataset_slice(ft, data_dir, num_classes=16, length=256, overlap=0.5, num_samples=None):
    
    devicenames = ['3123D7B', '3123D7D', '3123D7E', '3123D52', '3123D54', '3123D58', '3123D64', '3123D65',
                  '3123D70', '3123D76', '3123D78', '3123D79', '3123D80', '3123D89', '3123EFE', '3124E4A']
    
    data_iq_wifis = []
    data_targets = []
    for class_n in range(num_classes):
        # print(f"Loading device {devicenames[class_n]} data...")
        inputFilename = os.path.join(data_dir, f'{ft}ft', f'WiFi_air_X310_{devicenames[class_n]}_{ft}ft_run1')
        with open(f"{inputFilename}.sigmf-meta",'rb') as read_file:
            meta_dict = json.load(read_file)
        with open(f"{inputFilename}.sigmf-data",'rb') as read_file:
            binary_data = read_file.read()
        fullVect = np.frombuffer(binary_data, dtype=np.complex128) # len ~ 200k
        even = np.real(fullVect) 
        odd = np.imag(fullVect)
        
        #### WITHOUT OVERLAP ####
        # n_samples = int(len(even)/length)
        # print(f"{n_samples} samples with length {length} for class {class_n}")

        # data_IQ_wifi = np.zeros((n_samples, length, 2))
        # data_target = np.zeros((n_samples,))

        # data_IQ_wifi[:, :, 0] = even[:n_samples*length].reshape(n_samples,length)
        # data_IQ_wifi[:, :, 1] = odd[:n_samples*length].reshape(n_samples,length)
        # data_target[:] = class_n

        # data_iq_wifis.append(data_IQ_wifi)
        # data_targets.append(data_target)
        
        #### WITH OVERLAP ####
        stride = int(length * (1 - overlap))
        if num_samples is None:
            n_samples = int((len(even) - length) / stride) + 1
        else:
            n_samples = num_samples
        data_iq_wifi = []
        # print(f"{n_samples} samples with length {length} and overlap {overlap} for class {class_n}")

        for sample_idx in range(n_samples):
            start_idx = sample_idx * stride
            end_idx = start_idx + length
            iq_sample = np.zeros((1, length, 2))
            iq_sample[0, :, 0] = even[start_idx:end_idx]
            iq_sample[0, :, 1] = odd[start_idx:end_idx]
            data_iq_wifi.append(iq_sample)

        data_iq_wifi = np.vstack(data_iq_wifi)
        data_target = np.ones((n_samples,)) * class_n
        # print(data_iq_wifi.shape, data_target.shape)
        

        data_iq_wifis.append(data_iq_wifi)
        data_targets.append(data_target)

    data_IQ_wifi_all = np.concatenate(data_iq_wifis, axis=0)
    data_target_all = np.concatenate(data_targets, axis=0)

    print(f"Final dataset shape: {data_IQ_wifi_all.shape}, {data_target_all.shape}")

    return data_IQ_wifi_all, data_target_all

def read_train_test_oracle(args):
    x, y = WiFi_Dataset_slice(args.distance, args.data_path, args.n_classes, args.length, args.overlap, args.samples_per_radio)
    x = power_norm(x)
    y = y.astype(np.uint8)

    x_train, x_test, y_train, y_test = train_test_split(x, y, test_size=args.test_ratio, random_state=args.random_seed, stratify=y)
    
    y_train = to_categorical(y_train, num_classes=args.n_classes)
    y_test = to_categorical(y_test, num_classes=args.n_classes)

    print(f"Number of training samples: {x_train.shape[0]}")
    print(f"Number of testing samples: {x_test.shape[0]}")
    
    return (x_train, y_train), (x_test, y_test)



#################################
## Extracting other modalities ##
#################################

def convert_to_freq_domain(iq_data):
  """Converts our IQ data to frequency domain.

  Args:
    iq_data: A NumPy array of shape (num_samples, 256, 2) that contains our IQ data.

  Returns:
    A NumPy array of shape (num_samples, 256, 2) containing frequency-domain features.
  """
  freq_domain_data = np.zeros((iq_data.shape[0], 256, 2))
  for i in range(iq_data.shape[0]):
    #Convert to complex samples:
    complex_samples = iq_data[i, :, 0] + 1j * iq_data[i, :, 1]

    #perform FFT
    fft_result = np.fft.fft(complex_samples)

    #Extract the real and imaginary parts:
    freq_domain_data[i, :, 0] = fft_result.real
    freq_domain_data[i, :, 1] = fft_result.imag

  return freq_domain_data

def extract_phasor_info(x_data):
    #labeling new variables so to not override x_train and x_test:
    x_data_phasor = x_data.copy()

    #for training data:
    #Extracting the I and Q components for x_train
    I_data = x_data[:, :, 0] #has shape (305289, 256, 1)
    Q_data = x_data[:, :, 1] #has shape (305289, 256, 1)

    #Calculating the magnitude and phase:
    magnitude_data = np.sqrt(I_data**2 + Q_data**2)
    phase_data = np.arctan2(Q_data, I_data)

    x_data_phasor[:, :, 0] = magnitude_data
    x_data_phasor[:, :, 1] = phase_data

    return x_data_phasor

# if __name__ == "__main__":
#     root_dir = './data'
#     (x_train, y_train), (x_test, y_test) = read_train_test_orbit(root_dir)
#     # print(x_train.shape, y_train.shape, x_test.shape, y_test.shape)
#     # x_train_freq = convert_to_freq_domain(x_train)
#     # x_test_freq = convert_to_freq_domain(x_test)
#     # print(x_train_freq.shape, x_test_freq.shape)
#     # x_train_phasor = extract_phasor_info(x_train)
#     # x_test_phasor = extract_phasor_info(x_test)
#     # print(x_train_phasor.shape, x_test_phasor.shape)

#     # #visualizing some samples:
#     # sample_index = 1000
#     # plt.figure(figsize=(12, 6))
#     # plt.subplot(3, 1, 1)
#     # plt.plot(x_train[sample_index, :, 0], label='I')
#     # plt.plot(x_train[sample_index, :, 1], label='Q')
#     # plt.title('Raw IQ Data')
#     # plt.xlabel('Sample Index')
#     # plt.ylabel('Amplitude')
#     # plt.legend()

#     # plt.subplot(3, 1, 2)
#     # plt.plot(x_train_freq[sample_index, :, 0], label='Real')
#     # plt.plot(x_train_freq[sample_index, :, 1], label='Imaginary')
#     # plt.title('Frequency Domain Data')
#     # plt.xlabel('Frequency Bin')
#     # plt.ylabel('Magnitude')
#     # plt.legend()

#     # plt.subplot(3, 1, 3)
#     # plt.plot(x_train_phasor[sample_index, :, 0], label='Magnitude')
#     # plt.plot(x_train_phasor[sample_index, :, 1], label='Phase')
#     # plt.title('Phasor Data')
#     # plt.xlabel('Sample Index')
#     # plt.ylabel('Value')
#     # plt.legend()

#     # plt.tight_layout()
#     # plt.show()