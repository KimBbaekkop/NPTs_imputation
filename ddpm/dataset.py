import numpy as np
import pandas as pd
from torch.utils.data import Dataset
from sklearn.preprocessing import OrdinalEncoder, OneHotEncoder
import os
import json

# Single data location shared by every method (CSVs, Info, masks): <repository>/datasets.
DATA_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'datasets')


class Preprocessor:
    def __init__(
        self,
        dataname,
        load_val=True,
        load_test=True,
        fit_encoders_on_train=False,
        load_full=True,
    ):
        self.dataset = dataname
        self.OneHotEncoder = OneHotEncoder(sparse_output=False)
        self.OrdinalEncoder = OrdinalEncoder()
        self.df = (
            pd.read_csv(f'{DATA_DIR}/{dataname}/data.csv')
            if load_full else None
        )
        self.df_train = pd.read_csv(f'{DATA_DIR}/{dataname}/train.csv')
        self.df_val = (
            pd.read_csv(f'{DATA_DIR}/{dataname}/val.csv')
            if load_val else None
        )
        self.df_test = (
            pd.read_csv(f'{DATA_DIR}/{dataname}/test.csv')
            if load_test else None
        )
        infopath = f'{DATA_DIR}/Info/{dataname}.json'
        self.info = None
        with open(infopath, 'r') as f:
            self.info = json.load(f)

        if fit_encoders_on_train:
            encoder_fit_df = self.df_train
        else:
            if self.df is None:
                raise ValueError(
                    "load_full=False requires fit_encoders_on_train=True."
                )
            encoder_fit_df = self.df

        cat_idx = self.info['cat_col_idx']
        if len(cat_idx) > 0:
            self.OneHotEncoder.fit(encoder_fit_df.iloc[:, cat_idx])
            self.OrdinalEncoder.fit(encoder_fit_df.iloc[:, cat_idx])

        self.numerical_indices_np_end = None


    def encodeDf(self, scheme='Ordinal', df=None):

        nums = df.iloc[:, self.info['num_col_idx']]
        self.numerical_indices_np_end = nums.shape[1]
        cat_idx = self.info['cat_col_idx']

        if len(cat_idx) == 0:
            return nums.to_numpy(copy=True)

        if scheme == 'OHE':
            cats = self.OneHotEncoder.transform(df.iloc[:, cat_idx])
            return np.concatenate((nums, cats), axis=1)
        elif scheme == 'Ordinal':
            cats = self.OrdinalEncoder.transform(df.iloc[:, cat_idx])
            return np.concatenate((nums, cats), axis=1)
        else:
            print('invalid encoding scheme')
            exit()



    def encodeNp(self, scheme='Ordinal', arr=None):

        nums = arr[:, :self.numerical_indices_np_end]
        if len(self.info['cat_col_idx']) == 0:
            return nums.copy()
        
        if scheme == 'OHE':
            cats = self.OneHotEncoder.transform(arr[:, self.numerical_indices_np_end:])
            return np.concatenate((nums, cats), axis=1)
        elif scheme == 'Ordinal':
            cats = self.OrdinalEncoder.transform(arr[:, self.numerical_indices_np_end:])
            return np.concatenate((nums, cats), axis=1)
        else:
            print('invalid encoding scheme')
            exit()


    def decodeNp(self, scheme='Ordinal', arr=None):

        if scheme == 'OHE':
            if arr.shape[1] > self.numerical_indices_np_end:
                cats = self.OneHotEncoder.inverse_transform(arr[:, self.numerical_indices_np_end:])
                nums = arr[:, :self.numerical_indices_np_end]
                merged = np.concatenate((nums, cats), axis=1)
                return merged
            else:
                nums = arr[:, :self.numerical_indices_np_end]
                return nums.copy()
        elif scheme == 'Ordinal':
            if arr.shape[1] > self.numerical_indices_np_end:
                cats_mapped = np.zeros_like(arr[:, self.numerical_indices_np_end:])
                for col_idx, categories in enumerate(self.OrdinalEncoder.categories_):
                    cats_col = arr[:, self.numerical_indices_np_end+col_idx]
                    catarr = np.arange(len(categories))
                    absdiff = np.abs(np.vstack([catarr] * len(cats_col)) - cats_col[:, np.newaxis])
                    cats_mapped[:, col_idx] = np.argmin(absdiff, axis=1)
                cats = cats_mapped.astype(int)

                cats_decoded = self.OrdinalEncoder.inverse_transform(cats)
                nums = arr[:, :self.numerical_indices_np_end]
                merged = np.concatenate((nums, cats_decoded), axis=1)
                return merged
            else:
                nums = arr[:, :self.numerical_indices_np_end]
                return nums.copy()
        else:
            print('invalid encoding scheme')
            exit()


    def extend_mask(self, ori_mask, encoding='Ordinal'):

        if encoding == 'Ordinal' or self.numerical_indices_np_end == ori_mask.shape[2]:
            return ori_mask.copy()
        else:
            ori_cat_mask = ori_mask[:, :, self.numerical_indices_np_end:]
            expanded_cat_mask = [np.repeat(ori_cat_mask[:, :, i:i+1], len(c), axis=2)
                 for i, c in enumerate(self.OneHotEncoder.categories_)]
            expanded_mask = np.concatenate(expanded_cat_mask, axis=2)
            expanded_mask = np.concatenate((ori_mask[:, :, :self.numerical_indices_np_end], expanded_mask), axis=2)
            return expanded_mask


def load_dataset(dataname, idx=0, mask_type='MCAR', ratio='30'):
    data_dir = f'{DATA_DIR}/{dataname}'
    info_path = f'{DATA_DIR}/Info/{dataname}.json'

    with open(info_path, 'r') as f:
        info = json.load(f)

    num_col_idx = info['num_col_idx']
    cat_col_idx = info['cat_col_idx']
    target_col_idx = info['target_col_idx']

    data_path = f'{data_dir}/data.csv'
    train_path = f'{data_dir}/train.csv'
    test_path = f'{data_dir}/test.csv'

    train_mask_path = f'{data_dir}/masks/rate{ratio}/{mask_type}/train_mask_{idx}.npy'
    test_mask_path = f'{data_dir}/masks/rate{ratio}/{mask_type}/test_mask_{idx}.npy'

    data_df = pd.read_csv(data_path)
    train_df = pd.read_csv(train_path)
    test_df = pd.read_csv(test_path)

    train_mask = np.load(train_mask_path)
    test_mask = np.load(test_mask_path)

    cols = train_df.columns

    data_num = data_df[cols[num_col_idx]].values.astype(np.float32)
    data_cat = data_df[cols[cat_col_idx]].astype(str)
    data_y = data_df[cols[target_col_idx]]

    train_num = train_df[cols[num_col_idx]].values.astype(np.float32)
    train_cat = train_df[cols[cat_col_idx]].astype(str)
    train_y = train_df[cols[target_col_idx]]

    test_num = test_df[cols[num_col_idx]].values.astype(np.float32)
    test_cat = test_df[cols[cat_col_idx]].astype(str)
    test_y = test_df[cols[target_col_idx]]

    cat_columns = data_cat.columns

    train_cat_idx, test_cat_idx = None, None
    extend_train_mask = None
    extend_test_mask = None
    cat_bin_num = None

    if len(cat_col_idx) == 0:
        train_X = train_num
        test_X = test_num

        extend_train_mask = train_mask[:, num_col_idx]
        extend_test_mask = test_mask[:, num_col_idx]
    else:
        if not os.path.exists(f'{data_dir}/{cat_columns[0]}_map.json'):
            for column in cat_columns:
                map_path_bin = f'{data_dir}/{column}_map_bin.json'
                map_path_idx = f'{data_dir}/{column}_map_idx.json'
                categories = data_cat[column].unique()
                num_categories = len(categories)

                num_bits = (num_categories - 1).bit_length()

                category_to_binary = {category: format(index, '0' + str(num_bits) + 'b') for index, category in
                                      enumerate(categories)}
                category_to_idx = {category: index for index, category in enumerate(categories)}

                with open(map_path_bin, 'w') as f:
                    json.dump(category_to_binary, f)
                with open(map_path_idx, 'w') as f:
                    json.dump(category_to_idx, f)

        train_cat_bin = []
        test_cat_bin = []

        train_cat_idx = []
        test_cat_idx = []
        cat_bin_num = []

        for column in cat_columns:
            map_path_bin = f'{data_dir}/{column}_map_bin.json'
            map_path_idx = f'{data_dir}/{column}_map_idx.json'

            with open(map_path_bin, 'r') as f:
                category_to_binary = json.load(f)
            with open(map_path_idx, 'r') as f:
                category_to_idx = json.load(f)

            train_cat_enc_i = train_cat[column].map(category_to_binary).to_numpy()
            train_cat_idx_i = train_cat[column].map(category_to_idx).to_numpy().astype(np.int64)
            train_cat_bin_i = np.array([list(map(int, binary)) for binary in train_cat_enc_i])

            test_cat_enc_i = test_cat[column].map(category_to_binary).to_numpy()
            test_cat_idx_i = test_cat[column].map(category_to_idx).to_numpy().astype(np.int64)
            test_cat_bin_i = np.array([list(map(int, binary)) for binary in test_cat_enc_i])

            train_cat_bin.append(train_cat_bin_i)
            test_cat_bin.append(test_cat_bin_i)

            train_cat_idx.append(train_cat_idx_i)
            test_cat_idx.append(test_cat_idx_i)
            cat_bin_num.append(train_cat_bin_i.shape[1])

        train_cat_bin = np.concatenate(train_cat_bin, axis=1).astype(np.float32)
        test_cat_bin = np.concatenate(test_cat_bin, axis=1).astype(np.float32)

        train_cat_idx = np.stack(train_cat_idx, axis=1)
        test_cat_idx = np.stack(test_cat_idx, axis=1)

        cat_bin_num = np.array(cat_bin_num)

        train_X = np.concatenate([train_num, train_cat_bin], axis=1)
        test_X = np.concatenate([test_num, test_cat_bin], axis=1)

        train_num_mask = train_mask[:, num_col_idx]
        train_cat_mask = train_mask[:, cat_col_idx]
        test_num_mask = test_mask[:, num_col_idx]
        test_cat_mask = test_mask[:, cat_col_idx]

        def extend_mask(mask, bin_num):

            num_rows, num_cols = mask.shape
            cum_sum = bin_num.cumsum()
            cum_sum = np.insert(cum_sum, 0, 0)
            result = np.zeros((num_rows, bin_num.sum()), dtype=bool)

            for idx in range(num_cols):
                res = np.tile(mask[:, idx][:, np.newaxis], bin_num[idx])
                result[:, cum_sum[idx]:cum_sum[idx + 1]] = res

            return result

        train_cat_mask = extend_mask(train_cat_mask, cat_bin_num)
        test_cat_mask = extend_mask(test_cat_mask, cat_bin_num)

        extend_train_mask = np.concatenate([train_num_mask, train_cat_mask], axis=1)
        extend_test_mask = np.concatenate([test_num_mask, test_cat_mask], axis=1)

    return train_X, test_X, train_mask, test_mask, train_num, test_num, train_cat_idx, test_cat_idx, extend_train_mask, extend_test_mask, cat_bin_num


def mean_std(data, mask):
    mask = ~mask
    mask = mask.astype(np.float32)
    mask_sum = mask.sum(0)
    mask_sum[mask_sum == 0] = 1
    mean = (data * mask).sum(0) / mask_sum
    var = ((data - mean) ** 2 * mask).sum(0) / mask_sum
    std = np.sqrt(var)
    return mean, std

def get_eval(X_pred, X_true, mask, num_numeric, cat_edge_case=False):
    num_true = X_true[:, :num_numeric]
    cat_true = X_true[:, num_numeric:]
    num_pred = X_pred[:, :num_numeric]
    cat_pred = X_pred[:, num_numeric:]
    num_mask = mask[:, :num_numeric]
    cat_mask = mask[:, num_numeric:]
    num_diff = (num_true[num_mask] - num_pred[num_mask])**2
    mse = (num_diff.mean())

    if cat_edge_case:
        cat_true_converted = cat_true[cat_mask].astype(str)
        cat_diff = np.char.strip(cat_true_converted) == cat_pred[cat_mask]
    else:
        cat_diff = cat_pred[cat_mask] == cat_true[cat_mask]

    acc = np.sum(cat_diff) * 100.0/len(cat_diff)
    return mse, acc