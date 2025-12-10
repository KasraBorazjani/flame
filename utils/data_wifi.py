import torch
import numpy as np
from sklearn.model_selection import train_test_split
import random
from sklearn.model_selection import train_test_split
from numpy import sum,sqrt
from numpy.random import standard_normal, uniform
from scipy import signal
import math
import json
import h5py
from collections import Counter
import os


def convert_to_I_Q_complex(data):
    '''Convert the loaded data to complex I and Q samples.'''
    num_row = data.shape[0]
    num_col = data.shape[1]
    data_complex = np.zeros([num_row, 2, round(num_col/2)])
    data_complex[:,0,:] = data[:,:round(num_col/2)]
    data_complex[:,1,:] = data[:,round(num_col/2):]

    return data_complex


def Power_Normalization(x):
    for i in range(x.shape[0]):
        max_power = (np.power(x[i,0,:],2) + np.power(x[i,1,:],2)).max()
        x[i] = x[i] / np.power(max_power, 1/2)
    return x

def WiFi_Dataset_slice(ft, data_dir, num_classes=16, length=256, overlap=0.5):
    devicename = ['3123D7B', '3123D7D', '3123D7E', '3123D52', '3123D54', '3123D58', '3123D64', '3123D65',
                  '3123D70', '3123D76', '3123D78', '3123D79', '3123D80', '3123D89', '3123EFE', '3124E4A']
    # data_IQ_wifi_all = np.zeros((1,2,6000))
    # data_target_all = np.zeros((1,))
    # target = 0
    data_iq_wifis = []
    data_targets = []
    for class_n in range(num_classes):
        print(f"Loading device {devicename[class_n]} data...")
        inputFilename = os.path.join(data_dir, f'{ft}ft', f'WiFi_air_X310_{devicename[class_n]}_{ft}ft_run1')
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
        n_samples = int((len(even) - length) / stride) + 1
        data_iq_wifi = []
        print(f"{n_samples} samples with length {length} and overlap {overlap} for class {class_n}")

        for sample_idx in range(n_samples):
            start_idx = sample_idx * stride
            end_idx = start_idx + length
            iq_sample = np.zeros((1, length, 2))
            iq_sample[0, :, 0] = even[start_idx:end_idx]
            iq_sample[0, :, 1] = odd[start_idx:end_idx]
            data_iq_wifi.append(iq_sample)

        data_iq_wifi = np.vstack(data_iq_wifi)
        data_target = np.ones((n_samples,)) * class_n
        print(data_iq_wifi.shape, data_target.shape)
        

        data_iq_wifis.append(data_iq_wifi)
        data_targets.append(data_target)
        


        # raise KeyboardInterrupt("Stop here!")   
        # num = 0
        
        
        # data_IQ_wifi[:,:,0] = even[:n_samples*length].reshape(n_samples,length)
        # data_IQ_wifi[:,:,1] = odd[:n_samples*length].reshape(n_samples,length)
        # data_target = np.ones((n_samples,))
        # print(data_IQ_wifi.shape, data_target.shape)
        
        # # for begin in range(0,len(even)-(len(even)-n_samples*length),length):
        # #     data_IQ_wifi[num,0,:] = even[begin:begin+length]
        # #     data_IQ_wifi[num,1,:] = odd[begin:begin+length]
        # #     data_target[num,] = target
        # #     num = num + 1

        # for sample in range(n_samples):
        #     data_IQ_wifi[sample,0,:] = signal.detrend(data_IQ_wifi[sample,0,:])
        #     data_IQ_wifi[sample,1,:] = signal.detrend(data_IQ_wifi[sample,1,:])
        
        # data_target[:] = class_n
        
        # data_IQ_wifi_all = np.concatenate((data_IQ_wifi_all,data_IQ_wifi),axis=0)
        # data_target_all = np.concatenate((data_target_all, data_target), axis=0)
        # # target = target + 1

    data_IQ_wifi_all = np.concatenate(data_iq_wifis, axis=0)
    data_target_all = np.concatenate(data_targets, axis=0)

    print(f"Final dataset shape: {data_IQ_wifi_all.shape}, {data_target_all.shape}")

    return data_IQ_wifi_all, data_target_all

def train_test_split_data(args):
    x, y = WiFi_Dataset_slice(args.ft, args.data_dir, args.num_classes, args.length, args.overlap)
    x = Power_Normalization(x)
    y = y.astype(np.uint8)

    x_train, x_test, y_train, y_test = train_test_split(x, y, test_size=args.test_ratio, random_state=args.random_seed, stratify=y)
    
    y_train = to_categorical(y_train, num_classes=args.num_classes)
    y_test = to_categorical(y_test, num_classes=args.num_classes)
    
    return x_train, x_test, y_train, y_test

# def Dataset_KshotRround(num, k, seed, ft, args):
#     X_train, Y_train = task_IL(args.ft, args.data_dir)
#     random_index_shot = []
#     random.seed(seed)
#     for i in range(num):
#         index_shot = [index for index, value in enumerate(Y_train) if value == i]
#         random_index_shot += random.sample(index_shot, k)
#     random.shuffle(random_index_shot)
#     X_train_K_Shot = X_train[random_index_shot, :, :]
#     Y_train_K_Shot = Y_train[random_index_shot]
#     X_train_val, X_test, Y_train_val, Y_test = train_test_split(X_train_K_Shot, Y_train_K_Shot, test_size=0.05,random_state=30, stratify=Y_train_K_Shot)
#     return X_train_val, X_test, Y_train_val, Y_test


# def WiFi_wrongdataset(num, k, ratio, seed, ft, args):
#     # X_train_all, X_test, Y_train_all, Y_test = Dataset_KshotRround(num, k, seed, ft, args)
#     X_train_all, X_test, Y_train_all, Y_test = Dataset_KshotRround(args.num_classes, args.number, args.random_seed, args.ft, args.data_dir)
#     z_all = torch.zeros(Y_train_all.shape[0]).numpy()
#     wrong_num = int(ratio * Y_train_all.shape[0])
#     index = list(range(Y_train_all.shape[0]))
#     random.seed(seed)
#     wrong_index = random.sample(index, wrong_num)
#     for i in wrong_index:
#         remain_class = [m for m in range(num) if m != Y_train_all[i]]
#         Y_train_all[i] = random.choice(remain_class)
#         z_all[i] = 1
#     X_train, X_val, Y_train, Y_val, Z_train, Z_val = train_test_split(X_train_all, Y_train_all, z_all, test_size=0.1,random_state=30, stratify=Y_train_all)
#     return X_train_all, Y_train_all, z_all, X_train, X_val, X_test, Y_train, Y_val, Y_test, Z_train, Z_val


# def WiFi_asymmetric_wrongdataset(num, k, ratio, seed, ft):
#     X_train_all, X_test, Y_train_all, Y_test = Dataset_KshotRround(num, k,seed, ft)
#     z_all = torch.zeros(Y_train_all.shape[0]).numpy()
#     wrong_num = int(Y_train_all.shape[0]* ratio)
#     index = list(range(Y_train_all.shape[0]))

#     for i in index:
#         if ratio == 0:
#             Y_train_all[i] = str(Y_train_all[i])
#         if ratio == 0.1:
#             if Y_train_all[i] == 0:
#                 Y_train_all[i] = str(Y_train_all[i]).replace('0', '9')
#                 z_all[i] = 1
#         if ratio == 0.2:
#             if Y_train_all[i] == 0:
#                 Y_train_all[i] = str(Y_train_all[i]).replace('0', '9')
#                 z_all[i] = 1
#             if Y_train_all[i] == 1:
#                 Y_train_all[i] = str(Y_train_all[i]).replace('1', '9')
#                 z_all[i] = 1
#         if ratio == 0.4:
#             if Y_train_all[i] == 0:
#                 Y_train_all[i] = str(Y_train_all[i]).replace('0', '9')
#                 z_all[i] = 1
#             if Y_train_all[i] == 1:
#                 Y_train_all[i] = str(Y_train_all[i]).replace('1', '9')
#                 z_all[i] = 1
#             if Y_train_all[i] == 2:
#                 Y_train_all[i] = str(Y_train_all[i]).replace('2', '9')
#                 z_all[i] = 1
#             if Y_train_all[i] == 3:
#                 Y_train_all[i] = str(Y_train_all[i]).replace('3', '9')
#                 z_all[i] = 1
#         elif ratio == 0.6:
#             if Y_train_all[i] == 0:
#                 Y_train_all[i] = str(Y_train_all[i]).replace('0', '9')
#                 z_all[i] = 1
#             if Y_train_all[i] == 1:
#                 Y_train_all[i] = str(Y_train_all[i]).replace('1', '9')
#                 z_all[i] = 1
#             if Y_train_all[i] == 2:
#                 Y_train_all[i] = str(Y_train_all[i]).replace('2', '9')
#                 z_all[i] = 1
#             if Y_train_all[i] == 3:
#                 Y_train_all[i] = str(Y_train_all[i]).replace('3', '9')
#                 z_all[i] = 1
#             if Y_train_all[i] == 4:
#                 Y_train_all[i] = str(Y_train_all[i]).replace('4', '9')
#                 z_all[i] = 1
#             if Y_train_all[i] == 5:
#                 Y_train_all[i] = str(Y_train_all[i]).replace('5', '9')
#                 z_all[i] = 1

#     X_train, X_val, Y_train, Y_val, Z_train, Z_val = train_test_split(X_train_all, Y_train_all, z_all, test_size=0.1,random_state=30, stratify=Y_train_all)
#     return X_train_all, Y_train_all, z_all, X_train, X_val, X_test, Y_train, Y_val, Y_test, Z_train, Z_val




if __name__ == '__main__':
    ft = 62
    #X_train, X_test, Y_train, Y_test = task_IL(ft)
    # print(X_train.shape)
    # print(Y_train.shape)
    # print(X_test.shape)
    # print(Y_test.shape)
    #WiFi_IL100(ft)
    # print(X_train)
    # print(Y_train)
    # X = np.load("E:\pythoncode\未知信号_145tmy+yzy\WiFi_newdata\X_train_split_1.npy")
    # Y = np.load("E:\pythoncode\未知信号_145tmy+yzy\WiFi_newdata\Y_train_split_1.npy")
    # # # X = np.load("E:\pythoncode\未知信号_145tmy+yzy\WiFi_newdata\X_test.npy")
    # # # Y = np.load("E:\pythoncode\未知信号_145tmy+yzy\WiFi_newdata\Y_test.npy")
    # X, Y = task_IL(ft)

    # print(X.shape)
    # print(Y.shape)
    # print(X)
    # print(Y)
    # print(Counter(Y))
    # X_train, X_test, Y_train, Y_test = Dataset_KshotRround(16, 300, 1000, ft)
    # print(X_train.shape)
    # print(Y_train.shape)
    # print(X_test.shape)
    # print(Y_test.shape)
    # print(Y_train)
    # print(Y_test)
    # print(Counter(Y_train))
    # print(Counter(Y_test))


    # X_train_all, Y_train_all, Z_all, X_train, X_val, X_test, Y_train, Y_val, Y_test, Z_train, Z_val = WiFi_asymmetric_wrongdataset(16, 3000, 0.2, 1000, ft)
    # print(Y_train_all)
    # print(Y_test)
    # a = Counter(Y_train_all)
    # print(a)
    # c = Counter(Y_test)
    # print(c)
    # print('Y_train: ', Y_train_all.shape)
    # print('Y_test: ', Y_test.shape)
    # print('Z_all: ', Z_all.shape)
    # print('Z_train_1: ', torch.nonzero(torch.tensor(Z_all)).squeeze())
    # print('Z_train_1_num: ', torch.nonzero(torch.tensor(Z_all)).squeeze().shape)

    # a, b = WiFi_Dataset_slice(62, "../ORACLE/", num_classes=16)

    # build args for test
    class Args:
        def __init__(self):
            self.ft = 62
            self.data_dir = "../ORACLE/"
            self.num_classes = 16
            self.length = 256
            self.overlap = 0.5
            self.random_seed = 30
            self.test_ratio = 0.0032
    args = Args()
    x_train, x_test, y_train, y_test = train_test_split_data(args)
    
    # one-hot encode the labels
    from tensorflow.keras.utils import to_categorical
    
    print(x_train.shape, y_train.shape)
    print(x_test.shape, y_test.shape)