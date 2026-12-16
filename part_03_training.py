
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
    if len(sys.argv) < 5:
        print("Usage:")
        print(f"\tpython {sys.argv[0]} in_config in_raw_data out_normalizer out_classifier")
        return

    in_config_filename = sys.argv[1]
    in_raw_data_filename = sys.argv[2]
    out_normalizer_filename = sys.argv[3]
    out_classifier_filename = sys.argv[4]

    # TODO: 1) Load your (training) hyper-parameters
    active_classifier, configuration= load_hyperparameters(in_config_filename, "training")
    # TODO: 2) Load your data
    datasetX,datasetY=load_raw_dataset(in_raw_data_filename)
    # TODO: 3) normalize the data ...
    normalized_datasetX, scaler=apply_normalization(datasetX,None)
    # TODO: 4) train your classifier on the training split
    trained_classifier=train_classifier(active_classifier,configuration,normalized_datasetX,datasetY)
    # TODO: 5) evaluate your classifier on the training dataset (compute and print metrics)
    predictions= trained_classifier.predict(normalized_datasetX)

    print(classification_report(datasetY, predictions))
    # TODO: 6) save the classifier and the standard scaler ... (pickle library is fine)
    with open(out_normalizer_filename,"wb") as file:
        pickle.dump(scaler, file)

    with open(out_classifier_filename, 'wb') as file:
        pickle.dump(trained_classifier, file)
    # FINISHED!


if __name__ == "__main__":
    main()
