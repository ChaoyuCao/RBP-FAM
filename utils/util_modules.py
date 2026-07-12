import pickle
import os
import numpy as np
import json
import torch


# save and load pkl file
def pkl_saver(path, data):
    file = open(path, 'wb')
    pickle.dump(data, file)
    file.close()


# read pkl file
def pkl_loader(path):
    file = open(path, 'rb')
    data = pickle.load(file)
    return data


# check dir exists
def check_dir(path):
    if not os.path.exists(path):
        os.makedirs(path)
        
        
