
"""
# ===============================================
#  Created by: Kenny Davila Castellanos
#              for CSC 480
#
#  MODIFIED BY: Matt Byars
# ===============================================
"""

import sys
import numpy as np
import pickle
import time

from auxiliary_functions import *

from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report
from pprint import pprint

# =======================================================================
#    This is an optional function that you can use to print your metrics
#    in a format that makes it easier to tabulate
#
#    This one is up to you. It won't be evaluated!
# =======================================================================
def custom_metric_print(metrics_dict):

    for key in metrics_dict.keys():
        print(f"{key}:")
        for key2 in metrics_dict[key].keys():
            if key2=="accuracy" or key2=="train time sum" or key2=="validation time sum":
                print(f"\t{key2}: {metrics_dict[key][key2]}")
            else:
                print(f"\t{key2}:")
                for key3 in metrics_dict[key][key2].keys():
                    print(f"\t\t{key3}:{metrics_dict[key][key2][key3]}")


# =======================================================================================================
#   This function runs cross-validation using the provided
#     - raw dataset: a dataset which has not been normalized,
#          represented by raw X and raw Y
#     - n_folds:   number of data splits to use during the process
#     - classifier_name: name of the classifier algorithm to use
#     - hyperparameter: configuration for the classifier to use
#
#   Keep in mind that dataset normalization should be applied independently
#   for each dataset split. That is, create the merged training set and
#   then normalize this data, and then use the same normalization parameters
#   to normalize the corresponding test split.
#
#   For the evaluation part, you should use classification_report from scikit-learn:
#      https://scikit-learn.org/stable/modules/generated/sklearn.metrics.classification_report.html
#
#   The function runs the cross-validation step, computes the metrics per split, aggregates them and
#   returns a dictionary with the aggregated metrics. This dictionary should follow this format:
#     {
#         "train": sub_metrics_dict,
#         "validation": sub_metrics_dict
#     }
#
#   Where each sub_metrics_dict follows this format:
#     {
#           "class 1 name": group_metrics,
#           "class 2 name": group_metrics,
#              ...
#           "class N name": group_metrics,
#           "accuracy": [AVG accuracy value],
#           "macro avg": group_metrics,
#           "weighted avg": group_metrics
#     }
#
#   Where each group_metrics follows this format:
#     {
#           "precision": [AVG value for this metric],
#           "recall":    [AVG value for this metric],
#           "f1-score":  [AVG value for this metric],
#           "support":   [SUM value for this metric]
#     }
#
#   Note that this is a modified of the dictionary returned by classification_report
# =======================================================================================================
def cross_validation(raw_x: np.ndarray, raw_y: np.ndarray, n_folds: int, classifier_name: str, hyper_params: Dict) -> Dict:
    # TODO: 1) split the dataset ....
    datafolds=split_dataset(raw_x,raw_y,n_folds)

    # TODO: 2) for each split ...
    #         2.1) prepare the split training dataset (concatenate and normalize)
    #         2.2) prepare the split validation dataset (normalize)
    #         2.3) train your classifier on the training split
    #         2.4) evaluate your classifier on the training split (compute and print metrics)
    #         2.5) evaluate your classifier on the validation split (compute and print metrics)
    #         2.6) collect your metrics
    train_reports=[]
    validation_reports=[]
    train_times=[]
    validation_times=[]
    for validation_set in range(0,n_folds): 
        training_dataX=[]
        training_dataY=[]
        validation_dataX=datafolds[validation_set][0]
        validation_dataY=datafolds[validation_set][1]
        for training_fold in range(0,n_folds):
            if training_fold==validation_set:
                continue
            training_dataX.append(datafolds[training_fold][0])
            training_dataY.append(datafolds[training_fold][1])

        training_dataX=np.concatenate(training_dataX)
        training_dataY=np.concatenate(training_dataY)
        normalized_training_dataX, training_scaler= apply_normalization(training_dataX,scaler=None)
        normalized_validation_dataX= apply_normalization(validation_dataX, training_scaler)[0]
        
        start=time.perf_counter()
        training_classifier=train_classifier(classifier_name, hyper_params,normalized_training_dataX, training_dataY)
        training_time= time.perf_counter()-start
        training_predicitions=training_classifier.predict(normalized_training_dataX)
        training_report=classification_report(training_dataY, training_predicitions,output_dict=True, zero_division=0)
        
        start=time.perf_counter()
        validation_predictions=training_classifier.predict(normalized_validation_dataX)
        validation_time=time.perf_counter()-start
        validation_report=classification_report(validation_dataY, validation_predictions, output_dict=True, zero_division=0)
        
        train_reports.append(training_report)
        validation_reports.append(validation_report)
        train_times.append(training_time)
        validation_times.append(validation_time)
        
        print(f"Fold {validation_set+1} -Training Set Report:")
        print(classification_report(training_dataY,training_predicitions))
        print(f"Fold {validation_set+1} -Validation Set Report")
        print(classification_report(validation_dataY, validation_predictions))

    # TODO: 3) compute the averaged metrics
    #          5.1) compute and print training metrics
    #          5.2) compute and print validation metrics
    final_metrics = {
        "train": {
           "java": {"precision": None, "recall": None, "f1-score": None, "support": None},
           "python": {"precision": None, "recall": None, "f1-score": None, "support": None},
           "accuracy": None,
           "macro avg": {"precision": None, "recall": None, "f1-score": None, "support": None},
           "weighted avg": {"precision": None, "recall": None, "f1-score": None, "support": None}
        },
        "validation": {
            "java": {"precision": None, "recall": None, "f1-score": None, "support": None},
            "python": {"precision": None, "recall": None, "f1-score": None, "support": None},
            "accuracy": None,
            "macro avg": {"precision": None, "recall": None, "f1-score": None, "support": None},
            "weighted avg": {"precision": None, "recall": None, "f1-score": None, "support": None}
        }
    }
    for key in final_metrics:
        for language in final_metrics[key]:
            if language== "accuracy":
                final_metrics[key][language]=0
            else:
                for statistic in final_metrics[key][language]:
                    final_metrics[key][language][statistic]=0

    for report in train_reports:
        for key in report:
            if key=="accuracy":
                final_metrics["train"][key]+=report[key]/n_folds
            else:
                for statistic in report[key]:
                    if statistic=="support":
                        final_metrics["train"][key][statistic]+=report[key][statistic]
                    else:
                        final_metrics["train"][key][statistic]+=report[key][statistic]/n_folds

    for report in validation_reports:
        for key in report:
            if key=="accuracy":
                final_metrics["validation"][key]+=report[key]/n_folds
            else:
                for statistic in report[key]:
                    if statistic=="support":
                        final_metrics["validation"][key][statistic]+=report[key][statistic]
                    else:
                        final_metrics["validation"][key][statistic]+=report[key][statistic]/n_folds
    
    final_metrics["train"]["train time sum"]=sum(train_times)

    final_metrics["validation"]["validation time sum"]= sum(validation_times)

    custom_metric_print(final_metrics)
    
    # TODO: 4) return your metrics
    return final_metrics

def main():
    if len(sys.argv) < 4:
        print("Usage:")
        print(f"\tpython {sys.argv[0]} in_config in_raw_data n_folds")
        return

    in_config_filename = sys.argv[1]
    in_raw_data_filename = sys.argv[2]
    try:
        n_folds = int(sys.argv[3])
        if n_folds < 2:
            print("Invalid value for n_folds. Must be an integer >= 2")
            return
    except:
        print("invalid value for n_folds. Must be an integer >= 2")
        return

    # TODO: 1) Load your (cross-validation) hyper-parameters
    classifier, class_config=load_hyperparameters(in_config_filename, "cross_validation")
    # TODO: 2) Load your data
    datasetX, datasetY=load_raw_dataset(in_raw_data_filename)
    # TODO: 3) Run cross-validation
    print("Cross Validation Results:")
    cross_validation(datasetX,datasetY,n_folds,classifier,class_config)
    # FINISHED!


if __name__ == "__main__":
    main()
