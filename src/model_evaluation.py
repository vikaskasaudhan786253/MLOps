import numpy as np
import pandas as pd
import json
import pickle
from sklearn.metrics import precision_score, recall_score,roc_auc_score,accuracy_score



clf = pickle.load(open('model.pkl', 'rb'))
test_data = pd.read_csv('./data/features/test_bow.csv')

x_test = test_data.iloc[:, 0:-1].values
y_test = test_data.iloc[:, -1].values


## make prediction
y_pred = clf.predict(x_test)

## Evaluate the model

## make prediction
y_pred = clf.predict(x_test)
y_pred_proba = clf.predict_proba(x_test)[:, 1]

# calculate evaluation metrics
accuracy = accuracy_score(y_test, y_pred)
precision = precision_score(y_test, y_pred,average='weighted')
recall = recall_score(y_test, y_pred,average='weighted')
auc = roc_auc_score(y_test, y_pred_proba,average='weighted')


metric_dict = {
    'accuracy':accuracy,
    'precision':precision,
    'recall':recall,
    'roc_auc':auc
}

with open('metrics.json', 'w') as file:
    json.dump(metric_dict, file, indent = 4)
