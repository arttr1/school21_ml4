import pandas as pd
import numpy as np
from sklearn.linear_model import ElasticNet
from sklearn.base import BaseEstimator, ClassifierMixin, TransformerMixin
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error
from sklearn.metrics import roc_auc_score
from collections import Counter
from typing import Tuple, Iterable, List, Union, Any
import re 

def precision(y_true, y_pred):
    y_true = np.asarray(y_true, dtype=np.float32)
    y_pred = np.asarray(y_pred, dtype=np.float32)

    TP = np.sum((y_true == 1) & (y_pred == 1))
    FP = np.sum((y_true == 0) & (y_pred == 1))
    return TP / (TP + FP)

def recall(y_true, y_pred):
    y_true = np.asarray(y_true, dtype=np.float32)
    y_pred = np.asarray(y_pred, dtype=np.float32)

    TP = np.sum((y_true == 1) & (y_pred == 1))
    FN = np.sum((y_true == 1) & (y_pred == 0))
    return TP / (TP + FN)

def pr_auc(y_true, y_probas):
    y_true = np.asarray(y_true, dtype=np.float32)
    y_probas = np.asarray(y_probas, dtype=np.float32)

    P = np.sum(y_true == 1)

    y_sorted_inds = np.argsort(y_probas)[::-1]
    y_true_sorted = y_true[y_sorted_inds]
    y_probas_sorted = y_probas[y_sorted_inds]

    distinct_value_indices = np.where(np.diff(y_probas_sorted))[0]
    threshold_idxs = np.r_[distinct_value_indices, y_true_sorted.size - 1]

    TP_cumsum = np.cumsum(y_true_sorted)[threshold_idxs]
    FP_cumsum = np.cumsum(1 - y_true_sorted)[threshold_idxs]

    rec = TP_cumsum / P
    prec = TP_cumsum / (TP_cumsum + FP_cumsum)

    rec = np.r_[0.0, rec]
    prec = np.r_[0.0, prec]
    return np.trapezoid(prec, rec)

def f1_score(y_true, y_pred):
    prec = precision(y_true, y_pred)
    rec = recall(y_true, y_pred)

    return (2 * prec * rec) / (prec + rec)

# def roc_auc(y_true, y_probas):
#     y_true = np.asarray(y_true, dtype=np.float64)
#     y_probas = np.asarray(y_probas, dtype=np.float64)

#     P = np.sum(y_true == 1)
#     N = np.sum(y_true == 0)

#     y_sorted_inds = np.argsort(y_probas)[::-1]
#     y_true_sorted = y_true[y_sorted_inds]
#     y_probas_sorted = y_probas[y_sorted_inds]
#     distinct_value_indices = np.where(np.diff(y_probas_sorted))[0]
#     threshold_idxs = np.r_[distinct_value_indices, y_true_sorted.size - 1]

#     TP_cumsum = np.cumsum(y_true_sorted)[threshold_idxs]
#     FN_cumsum = np.cumsum(1 - y_true_sorted)[threshold_idxs]

#     tpr = TP_cumsum / TP_cumsum[-1]
#     fpr = FN_cumsum / FN_cumsum[-1]

#     tpr = np.r_[0.0, tpr]
#     fpr = np.r_[0.0, fpr]

#     return np.trapezoid(tpr, fpr)
def roc_auc(y_true, y_probas):
    """
    Вычисляет ROC AUC с защитой от деления на ноль и некорректных случаев.
    """
    y_true = np.asarray(y_true, dtype=np.float64)
    y_probas = np.asarray(y_probas, dtype=np.float64)

    # Если в y_true только один класс — возвращаем 0.5 (случайный уровень)
    if len(np.unique(y_true)) < 2:
        return 0.5

    P = np.sum(y_true == 1)
    N = np.sum(y_true == 0)

    # Если вдруг P или N == 0 (на всякий случай)
    if P == 0 or N == 0:
        return 0.5

    y_sorted_inds = np.argsort(y_probas)[::-1]
    y_true_sorted = y_true[y_sorted_inds]
    y_probas_sorted = y_probas[y_sorted_inds]

    distinct_value_indices = np.where(np.diff(y_probas_sorted))[0]
    threshold_idxs = np.r_[distinct_value_indices, y_true_sorted.size - 1]

    TP_cumsum = np.cumsum(y_true_sorted)[threshold_idxs]
    FN_cumsum = np.cumsum(1 - y_true_sorted)[threshold_idxs]

    # Защита от деления на ноль
    tpr = np.zeros_like(TP_cumsum, dtype=np.float64)
    fpr = np.zeros_like(FN_cumsum, dtype=np.float64)

    tpr[TP_cumsum > 0] = TP_cumsum[TP_cumsum > 0] / TP_cumsum[-1]
    fpr[FN_cumsum > 0] = FN_cumsum[FN_cumsum > 0] / FN_cumsum[-1]

    # Добавляем точку (0,0) в начало
    tpr = np.r_[0.0, tpr]
    fpr = np.r_[0.0, fpr]

    return np.trapezoid(tpr, fpr)

def gini(y_true, y_pred):
    return 2 * roc_auc(y_true, y_pred) - 1

def data_train_test_split(
    X,
    y,
    test_size: float = 0.2,
    val_size = None,
    date_col = None,
    ):
    """
    splits data into train/val/test sets

    if val_size == None returns two datasets
    """
    
    if val_size is None: val_size = 0.0  


    if not (0 <= test_size < 1):
        raise ValueError("test_size must be between 0 and 1")

    if not (0 <= val_size < 1):
        raise ValueError("val_size must be between 0 and 1")

    if not (0 <= test_size + val_size < 1):
        raise ValueError(
            "test_size + val_size must be less than 1"
        )
    
    if date_col is not None:
        X_sorted = X.sort_values(by=date_col)
        y_sorted = y.loc[X_sorted.index]
    else:
        X_sorted = X.sort_index()
        y_sorted = y.loc[X_sorted.index]

    n = len(X_sorted)

    test_n = int(n * test_size)
    val_n = int(n * val_size)

    train_end = n - test_n - val_n
    val_end = n - test_n


    X_train = X_sorted.iloc[:train_end].copy()
    X_val = X_sorted.iloc[train_end:val_end].copy()
    X_test = X_sorted.iloc[val_end:].copy()

    y_train = y_sorted.iloc[:train_end].copy()
    y_val = y_sorted.iloc[train_end:val_end].copy()
    y_test = y_sorted.iloc[val_end:].copy()


    if val_size == 0:
        return X_train, X_test, y_train, y_test

    return X_train, X_val, X_test, y_train, y_val, y_test

class KNN(BaseEstimator, ClassifierMixin):
    def __init__(self, k_neighbours: int = 5, random_state: int = None):
        self.k_neighbours = k_neighbours
        self.random_state = random_state
        if self.random_state is not None:
            np.random.seed(self.random_state)

    def fit(self, X_train, y_train):
        self.X_train_ = np.asarray(X_train, dtype=np.float32)
        self.y_train_ = np.asarray(y_train, dtype=np.int32)
        self.classes_ = np.unique(y_train)
        self.n_classes_ = len(self.classes_)

    def __get_kn(self, X, batch_size=1000):   
        X = np.asarray(X, dtype=np.float32)
        n_test = X.shape[0]
        
        X_train_sq = np.sum(self.X_train_ ** 2, axis=1, keepdims=True)  # shape: (n_train, 1)
        
        knn_labels = np.empty((n_test, self.k_neighbours), dtype=self.y_train_.dtype)

        for start in range(0, n_test, batch_size):
            end = min(start + batch_size, n_test)
            X_batch = X[start:end]

            X_batch_sq = np.sum(X_batch ** 2, axis=1, keepdims=True)       
            distances = X_batch_sq + X_train_sq.T - 2 * (X_batch @ self.X_train_.T)

            k_inds = np.argpartition(distances, self.k_neighbours, axis=1)[:, :self.k_neighbours]

            knn_labels[start:end] = self.y_train_[k_inds]

        return knn_labels

    def predict(self, X, batch_size=200):
        knn_labels = self.__get_kn(X, batch_size=batch_size)

        predicts = np.array([np.bincount(labels).argmax() for labels in knn_labels])
        return predicts

    def predict_proba(self, X, batch_size=200):
        knn_labels = self.__get_kn(X, batch_size=batch_size)
        n_samples = len(knn_labels)
        probas = np.zeros((n_samples, self.n_classes_))

        for i in range(self.n_classes_):
            probas[:, i] = (knn_labels == i).sum(axis=1) / self.k_neighbours

        return probas
    
    def get_params(self, deep=True):
        return {"k_neighbours": self.k_neighbours, "random_state": self.random_state}

    def set_params(self, **params):
        for key, value in params.items():
            setattr(self, key, value)
        return self
    
class LogReg(BaseEstimator, ClassifierMixin):
    def __init__(self, lr = 0.01, epochs = 100, random_state = None, reg=None, l1_ratio = 0.5):
        self.lr = lr
        self.epochs = epochs
        self.random_state = random_state
        self.reg = reg
        self.l1_ratio = l1_ratio


    def __init_weights(self, features_count):
        if self.random_state != None:
            self.random_generator = np.random.RandomState(self.random_state)
        else:
            self.random_generator = np.random
        self.weights_    = self.random_generator.normal(loc=0.0, scale=0.01, size=1 + features_count)
    
    def __pred(self, xi):
        xi = np.array(xi, dtype=float)
        return np.dot(xi, self.weights_[1:]) + self.weights_[0]
    
    def __ridge(self):
        return (1 - self.l1_ratio) * 2 * self.weights_[1:]
    def __lasso(self):
        return self.l1_ratio * np.sign(self.weights_[1:])
    def __elastic(self):
        return self.__ridge() + self.__lasso()
    def __reg_term(self):
        if self.reg == None: return 0
        elif self.reg == 'ridge': return self.__ridge()
        elif self.reg == 'lasso': return self.__lasso()
        elif self.reg == 'elastic': return self.__elastic()

    def __sigmoid(self, Z):
        return 1 / (1 + np.exp(-np.clip(Z, -250, 250)))
        
    def predict_proba(self, X):
        predicts = np.dot(X, self.weights_[1:]) + self.weights_[0]
        proba = self.__sigmoid(predicts)
        return np.vstack([1 - proba, proba]).T
    
    def predict(self, X):
        probas = self.predict_proba(X)
        return np.where(probas > 0.5, 1, 0)
    
    def fit(self, X_train, y_train):
        X_train = np.array(X_train, dtype=float)
        y_train = np.array(y_train, dtype=float)
        
        n_samples, n_features = X_train.shape
        self.__init_weights(n_features)

        for _ in range(self.epochs):
            z = np.dot(X_train, self.weights_[1:]) + self.weights_[0]
            probas = self.__sigmoid(z)
            
            error = probas - y_train
            
            dw = np.dot(X_train.T, error) / n_samples
            db = np.sum(error) / n_samples
            
            dw += self.__reg_term()
            
            self.weights_[1:] -= self.lr * dw
            self.weights_[0] -= self.lr * db

    def get_params(self, deep=True):
        return {
            "lr": self.lr,
            "epochs": self.epochs,
            "random_state": self.random_state,
            "reg": self.reg,
            "l1_ratio": self.l1_ratio,
        }

    def set_params(self, **params):
        for key, value in params.items():
            setattr(self, key, value)
        return self


class GausianNB(BaseEstimator, ClassifierMixin):

    def __init__(self, var_smoothing = 1e-9):
        self.var_smoothing = var_smoothing

    def fit(self, X_train, y_train):

        X_train = np.asarray(X_train, dtype=np.float64)
        y_train = np.asarray(y_train)
        n_samples, n_features = X_train.shape

        self.classes_ = np.unique(y_train)
        self.n_classes_ = len(self.classes_)

        #маски для каждого класса
        #в self.classes добавляется вторая размерность (метки классов преврящаются в столбец)
        #каждая метка сравнивается со всей строкой y_train
        #в строках получаем маску для каждого класса
        classes_mask = (y_train == self.classes_[:, np.newaxis])
        classes_counts = np.sum(classes_mask, axis=1)

        self.prior_probs = classes_counts / n_samples

        self.mean_ = np.zeros((self.n_classes_, n_features), dtype=np.float64)
        self.mean_ =np.dot(classes_mask, X_train) / classes_counts[:, np.newaxis]

        self.var_ = np.zeros((self.n_classes_, n_features), dtype=np.float64)
        self.var_ = np.dot(classes_mask, X_train**2) / classes_counts[:, np.newaxis] - self.mean_**2
        self.var_ = np.maximum(self.var_, self.var_smoothing)

    def predict(self, X):
        X = np.asarray(X, dtype=np.float64)
        return self.classes_[np.argmax(self.__log_likelihood(X), axis=1)]
    
    def predict_proba(self, X):
        X = np.asarray(X, dtype=np.float64)
        
        log_post = self.__log_likelihood(X)          
        log_max = np.max(log_post, axis=1, keepdims=True)
        exp = np.exp(log_post - log_max)
        proba = exp / np.sum(exp, axis=1, keepdims=True)
        
        return proba

    def __log_likelihood(self, X):
        n_samples, n_features = X.shape

        log_prior = np.log(self.prior_probs)[np.newaxis, :]

        log_pdf = self.__log_pdf(X)
        log_likelihood = np.sum(log_pdf, axis=2)
        return log_prior + log_likelihood


    def __log_pdf(self, X):
        X = X[:, np.newaxis, :]
        mean = self.mean_[np.newaxis, :, :]
        var = self.var_[np.newaxis, :, :]
        numerator = -0.5 * (X - mean)**2 / var
        deminator = 0.5 * np.log(2 * var * np.pi)

        return numerator - deminator
    
    def predict(self, X):
        return self.classes_[np.argmax(self.predict_proba(X), axis=1)]

    def get_params(self, deep=True):
        return {}

    def set_params(self, **params):
        return self


class FeatureEngineer(BaseEstimator, TransformerMixin):
    def __init__(self):
        self.mean_cost_dict = {}   
    
    def fit(self, X, y=None):
        X = X.copy()
        df = pd.DataFrame(X) if not isinstance(X, pd.DataFrame) else X.copy()
        
        critical_cols = ['MMRAcquisitionAuctionAveragePrice', 
                         'MMRCurrentAuctionAveragePrice', 
                         'VehBCost', 'VehOdo', 'VehicleAge']
        for col in critical_cols:
            if col in df.columns:
                df[col] = df[col].fillna(df[col].mean())
        
        for col in ['Model', 'Make', 'SubModel']:
            if col in df.columns:
                grp = df.groupby(col)['VehBCost'].mean()
                self.mean_cost_dict[col] = grp.to_dict()
        
        return self
    
    def transform(self, X):
        X = X.copy()
        df = pd.DataFrame(X) if not isinstance(X, pd.DataFrame) else X.copy()
        
        critical_cols = ['MMRAcquisitionAuctionAveragePrice', 
                         'MMRCurrentAuctionAveragePrice', 
                         'VehBCost', 'VehOdo', 'VehicleAge']
        for col in critical_cols:
            if col in df.columns:
                df[col] = df[col].fillna(df[col].mean())
        
        df['MMR_diff_acq_current'] = df['MMRAcquisitionAuctionAveragePrice'] - df['MMRCurrentAuctionAveragePrice']
        df['MMR_ratio_acq_current'] = df['MMRAcquisitionAuctionAveragePrice'] / \
                                      (df['MMRCurrentAuctionAveragePrice'] + 1)
        df['VehBCost_to_MMR'] = df['VehBCost'] / \
                                (df['MMRAcquisitionAuctionAveragePrice'] + 1)
        
        df['Odo_per_year'] = df['VehOdo'] / (df['VehicleAge'] + 1)
        df['Age_squared'] = df['VehicleAge'] ** 2
        df['Odo_log'] = np.log1p(df['VehOdo'])
        
        for col in ['Model', 'Make', 'SubModel']:
            if col in df.columns and col in self.mean_cost_dict:
                df[f'{col}_mean_cost'] = df[col].map(self.mean_cost_dict[col])
                # Заполняем NaN (для новых категорий в val/test)
                df[f'{col}_mean_cost'] = df[f'{col}_mean_cost'].fillna(df['VehBCost'].mean())
        
        df['Make_Model'] = df['Make'].astype(str) + '_' + df['Model'].astype(str)
        df['Auction_Make'] = df['Auction'].astype(str) + '_' + df['Make'].astype(str)
        
        for col in ['PRIMEUNIT', 'AUCGUART', 'WheelType', 'Trim']:
            if col in df.columns:
                df[f'{col}_isna'] = df[col].isna().astype(int)
        
        df['VehOdo_bin'] = pd.qcut(df['VehOdo'], q=10, labels=False, duplicates='drop')
        
        return df