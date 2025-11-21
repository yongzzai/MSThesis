
from utils.dataset import Dataset
from utils.eval import cal_best_PRF
from utils.fs import EVENTLOG_DIR, ROOT_DIR
from utils.util import get_model_args

import os
import time
import warnings
import argparse
import pandas as pd


if __name__ == '__main__':
    warnings.filterwarnings("ignore")

    dataset_names = os.listdir(EVENTLOG_DIR)
    dataset_names.sort()
    if 'cache' in dataset_names:
        dataset_names.remove('cache')
    
    dataset_names = [name for name in dataset_names]
    
    print('number of datasets:' + str(len(dataset_names)))
        
    os.makedirs(os.path.join(ROOT_DIR, 'results'), exist_ok=True)
    results_path = os.path.join(ROOT_DIR, 'results', f'result.csv')

    for d in dataset_names:
        try:
            dataset = Dataset(d)
            print(f"Dataset: {d}")

        except Exception as e:
            print(f"Error occurred while processing dataset {d}: {e}")
