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
    '''Get the data from the csv file. If size is 'test', it will try to pull from the smaller csv file.

    '''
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
    '''
    Process the data to get the total duration of streams watched by each user for each streamer, and the number of streams watched. Builds user streamer interaction matrix with userID and streamerName as the index and columns, respectively. The values are the total duration of streams watched by each user for each streamer.

    '''
    dataset['duration_mins'] = (pd.to_datetime(dataset['timeStop']) - pd.to_datetime(dataset['timeStart'])) * 10
    dataset = dataset.groupby(['userID', 'streamerName']).agg({'duration_mins': 'sum', 'streamID': 'count'}).reset_index()
    dataset = dataset.rename(columns={'streamID': 'num_streams_watched'})
    dataset = dataset.pivot(index='userID', columns='streamerName', values='duration_mins').fillna(0)

    return dataset

def cosine_similarity(user1, user2):
    '''Calculate the cosine similarity between two users based on their stream watching durations.

    '''
    dot_product = np.dot(user1, user2)
    norm_user1 = np.linalg.norm(user1)
    norm_user2 = np.linalg.norm(user2)
    
    if norm_user1 == 0 or norm_user2 == 0:
        return 0.0
    
    return dot_product / (norm_user1 * norm_user2)

def nearest_users(user_id, user_stream_matrix, k=10):
    '''Find the k nearest users to a given user based on cosine similarity.
        Returns a list of (userID, similarity, normalized watchtime by streamer)
        tuples, sorted by similarity score in descending order.
    '''
    if user_id not in user_stream_matrix.index:
        return []

    user_vector = user_stream_matrix.loc[user_id].values
    similarities = []

    for other_user_id in user_stream_matrix.index:
        if other_user_id == user_id:
            continue

        other_vector = user_stream_matrix.loc[other_user_id].values
        similarity = cosine_similarity(user_vector, other_vector)
        average_watchtime = np.mean(other_vector)
        if average_watchtime == 0:
            normalized_watchtime = np.zeros_like(other_vector)
        else:
            normalized_watchtime = other_vector / average_watchtime

        watchtime_by_streamer = dict(zip(user_stream_matrix.columns, normalized_watchtime))
        similarities.append((other_user_id, similarity, watchtime_by_streamer))

    similarities.sort(key=lambda result: result[1], reverse=True)
    return similarities[:max(k, 0)]

def recommend_streamers(user_id, user_stream_matrix, k=10):
    '''Recommend streamers to a given user based on the streamers watched by their nearest users.
        Returns a list of (streamerName, score) tuples, sorted by score in descending order. These do not include streamers that the user has already watched.
    '''
    nearest = nearest_users(user_id, user_stream_matrix, k)
    if not nearest:
        return []

    streamer_scores = defaultdict(float)

    for other_user_id, similarity, watchtime_by_streamer in nearest:
        for streamer, normalized_watchtime in watchtime_by_streamer.items():
            streamer_scores[streamer] += similarity * normalized_watchtime

    recommended_streamers = sorted(streamer_scores.items(), key=lambda x: x[1], reverse=True)
    # Exclude streamers that the user has already watched
    user_watched_streamers = set(user_stream_matrix.columns[user_stream_matrix.loc[user_id] > 0])
    recommended_streamers = [(streamer, score) for streamer, score in recommended_streamers if streamer not in user_watched_streamers]
    return recommended_streamers