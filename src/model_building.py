import numpy as np
import pandas as pd

import pickle

from sklearn.ensemble import GradientBoostingClassifier
import yaml

n_estimators = yaml.safe_load(open('params.yaml', 'r'))['model_building']['n_estimators']
learning_rate = yaml.safe_load(open('params.yaml', 'r'))['model_building']['learning_rate']

# fetch the data from data/features
train_data = pd.read_csv('./data/features/train_bow.csv')


x_train = train_data.iloc[:, :-1]
y_train = train_data.iloc[:, -1]

clf = GradientBoostingClassifier(n_estimators=n_estimators, learning_rate=learning_rate)
clf.fit(x_train, y_train)

# save the model for next step
pickle.dump(clf, open("model.pkl", 'wb'))
