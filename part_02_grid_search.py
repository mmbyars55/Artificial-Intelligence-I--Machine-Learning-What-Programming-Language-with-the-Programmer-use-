
"""
# ===============================================
#  Created by: Kenny Davila Castellanos
#              for CSC 480
#
#  MODIFIED BY: Matt Byars
# ===============================================
"""

import sys
import itertools

from auxiliary_functions import *
from part_01_cross_validation import cross_validation, custom_metric_print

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

    # TODO: 1) Load your (grid-search) hyper-parameters
    classifier, config= load_hyperparameters(in_config_filename, "grid_search")
    print(f"Classifier: {classifier}")

    # TODO: 2) Load your data
    datasetX,datasetY=load_raw_dataset(in_raw_data_filename)
    # TODO: 3) generate a combination of parameters (check itertools.product)
    #          https://docs.python.org/3/library/itertools.html#itertools.product

    parameter_keys=list(config.keys())
    parameter_values=[config[key] for key in parameter_keys]

    parameter_combos=list(itertools.product(*parameter_values))

    # TODO: 4) Use the combinations of parameters to run a grid search
    #       For each combination of parameters
    #        3.1) create a custom config for this combination
    #        3.2) run full cross-validation for this combination of parameters (re-use function from part 01)
    #        3.3) collect results
    
    custom_configs=[]
    custom_config={}
    cross_validation_results=[]
    for combo in parameter_combos:
        for index in range(0,len(combo)):
            custom_config[parameter_keys[index]]=combo[index]
        custom_configs.append(custom_config.copy())
        print(f"Configuration: {custom_config.copy()}")
        print("Configuration Results:")
        cross_validation_results.append((custom_config.copy(), cross_validation(datasetX,datasetY,n_folds,classifier,custom_config.copy())))
    
    # TODO: 4) print the best parameters found (based on highest validation macro f-1 score)
    best_cross_validation=(None,None)
    for validation in cross_validation_results:
        if best_cross_validation[1] is None:
            best_cross_validation=validation
        elif validation[1]["validation"]["macro avg"]["f1-score"]>best_cross_validation[1]["validation"]["macro avg"]["f1-score"]:
            best_cross_validation=validation

    print("\n\nBest parameters found")
    print(f"\t-> Best configuration: {best_cross_validation[0]}")
    print(f"\t-> Best configuration Results (Training and Validation):")
    custom_metric_print(best_cross_validation[1])
    # FINISHED!


if __name__ == "__main__":
    main()
