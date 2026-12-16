
"""
# ===============================================
#  Created by: Kenny Davila Castellanos
#              for CSC 480
#
#  MODIFIED BY: Matt Byars
# ===============================================
"""

import sys
import pickle

from auxiliary_functions import *

from sklearn.metrics import classification_report

def main():
    if len(sys.argv) < 4:
        print("Usage:")
        print(f"\tpython {sys.argv[0]} in_raw_data in_normalizer in_classifier")
        return

    in_raw_data_filename = sys.argv[1]
    in_normalizer_filename = sys.argv[2]
    in_classifier_filename = sys.argv[3]

    # TODO: 1) Load your data
    datasetX, datasetY= load_raw_dataset(in_raw_data_filename)
    # TODO: 2) Load the normalizer
    with open(in_normalizer_filename, 'rb') as file:
        scaler= pickle.load(file)
    # TODO: 3) Load the classifier
    with open(in_classifier_filename, 'rb') as file:
        classifier= pickle.load(file)
    # TODO: 4) normalize the data ...
    normalized_dataX, scaler=apply_normalization(datasetX,scaler)
    # TODO: 5) evaluate your classifier on the testing dataset (compute and print metrics)
    predictions=classifier.predict(normalized_dataX)
    print(classification_report(datasetY,predictions, zero_division=0))
    # FINISHED!


if __name__ == "__main__":
    main()
