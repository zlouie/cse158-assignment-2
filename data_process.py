import gzip
import math
import pandas as pd
import numpy as np
import random
import sklearn
import string
from collections import defaultdict
from sklearn import linear_model
from dateutil import parser

def get_data(size:str):
    dataset = []
    path = ''
    if size == 'test':
        path = "100k_a.csv"
        dataset = pd.read_csv(path, names = ['userID', 'streamID', 'streamerName', 'timeStart', 'timeStop'])
    else:
        path = "full_a.csv.gz"
        f = gzip.open(path, 'rt')
        for l in f:
            d = eval(l)
            dataset.append(d)
            
        f.close()
        dataset = pd.DataFrame(dataset, columns = ['userID', 'streamID', 'streamerName', 'timeStart', 'timeStop'])
    return dataset

def data_process(dataset):
    dataset['duration_mins'] = (pd.to_datetime(dataset['timeStop']) - pd.to_datetime(dataset['timeStart'])) * 10
    dataset = dataset.groupby(['userID', 'streamerName']).agg({'duration_mins': 'sum', 'streamID': 'count'}).reset_index()
    dataset = dataset.rename(columns={'streamID': 'num_streams_watched'})

    return dataset.sort_values(by=['userID', 'duration_mins'], ascending = [True, False]).reset_index(drop=True)