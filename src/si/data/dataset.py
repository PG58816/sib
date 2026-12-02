from typing import Tuple, Sequence

import numpy as np
import pandas as pd


class Dataset:

    def __init__(self, 
                 X:         np.ndarray, 
                 y:         np.ndarray = None, 
                 features:  Sequence[str] = None, 
                 label:     str = None) -> None:

        """
        Dataset represents a dataset for classification or regression.

        Parameters
        ----------
        X: numpy.ndarray (n_samples, n_features)
            The feature matrix (4D image arrays (n_samples, height, width, channels) are also
            accepted, but the default feature names and summary() assume a 2D matrix)
        y: numpy.ndarray (n_samples, ) or (n_samples, n_classes)
            The label vector, or one-hot labels
        features: list of str (n_features)
            The feature names
        label: str (1)
            The label name
        """

        if X is None:
            raise ValueError("X cannot be None")
        if y is not None and len(X) != len(y):
            raise ValueError("X and y must have the same length")
        if features is not None and X.shape[1] != len(features):
            raise ValueError("Number of features must match the number of columns in X")
        if features is None:
            features = [f"feat_{str(i)}" for i in range(X.shape[1])]
        if y is not None and label is None:
            label = "y"

        self.X = X
        self.y = y

        self.features = features
        self.label    = label

    def shape(self) -> Tuple[int, int]:

        """
        Returns the shape of the dataset.

        Returns
        -------
        tuple (n_samples, n_features)
        """

        return self.X.shape

    def has_label(self) -> bool:

        """
        Returns True if the dataset has a label.

        Returns
        -------
        bool
        """

        return self.y is not None

    def get_classes(self) -> np.ndarray:

        """
        Returns the unique classes in the dataset.

        Returns
        -------
        numpy.ndarray (n_classes)
        """

        if self.has_label():
            return np.unique(self.y)
        else:
            raise ValueError("Dataset does not have a label")

    def get_mean(self) -> np.ndarray:

        """
        Returns the mean of each feature.

        Returns
        -------
        numpy.ndarray (n_features)
        """

        return np.nanmean(self.X, axis = 0)

    def get_variance(self) -> np.ndarray:

        """
        Returns the variance of each feature.

        Returns
        -------
        numpy.ndarray (n_features)
        """
        return np.nanvar(self.X, axis = 0)

    def get_median(self) -> np.ndarray:

        """
        Returns the median of each feature.

        Returns
        -------
        numpy.ndarray (n_features)
        """

        return np.nanmedian(self.X, axis = 0)

    def get_min(self) -> np.ndarray:

        """
        Returns the minimum of each feature.

        Returns
        -------
        numpy.ndarray (n_features)
        """

        return np.nanmin(self.X, axis = 0)

    def get_max(self) -> np.ndarray:

        """
        Returns the maximum of each feature.

        Returns
        -------
        numpy.ndarray (n_features)
        """

        return np.nanmax(self.X, axis = 0)

    def summary(self) -> pd.DataFrame:

        """
        Returns a summary of the dataset.

        Returns
        -------
        pandas.DataFrame (5, n_features)
            Rows are the metrics (mean, median, min, max, var),
            columns are the features
        """

        data = {
            "mean":   self.get_mean(),
            "median": self.get_median(),
            "min":    self.get_min(),
            "max":    self.get_max(),
            "var":    self.get_variance()
        }
        return pd.DataFrame.from_dict(data, orient = "index", columns = self.features)

    @classmethod
    def from_dataframe(cls, df: pd.DataFrame, label: str = None):

        """
        Creates a Dataset object from a pandas DataFrame.

        Parameters
        ----------
        df: pandas.DataFrame
            The DataFrame
        label: str
            The label name

        Returns
        -------
        Dataset
        """

        if label:
            X = df.drop(label, axis = 1).to_numpy()
            y = df[label].to_numpy()
            features = df.drop(label, axis = 1).columns.tolist()
        else:
            X = df.to_numpy()
            y = None
            features = df.columns.tolist()

        return cls(X, y, features = features, label = label)

    def to_dataframe(self) -> pd.DataFrame:

        """
        Converts the dataset to a pandas DataFrame.

        Returns
        -------
        pandas.DataFrame
        """

        if self.y is None:
            return pd.DataFrame(self.X, columns = self.features)
        else:
            df = pd.DataFrame(self.X, columns = self.features)
            df[self.label] = self.y
            return df

    @classmethod
    def from_random(cls,
                    n_samples: int,
                    n_features: int,
                    n_classes: int = 2,
                    features: Sequence[str] = None,
                    label: str = None):
        
        """
        Creates a Dataset object from random data

        Parameters
        ----------
        n_samples: int
            The number of samples
        n_features: int
            The number of features
        n_classes: int
            The number of classes
        features: list of str
            The feature names
        label: str
            The label name

        Returns
        -------
        Dataset
        """

        X = np.random.rand(n_samples, n_features)
        y = np.random.randint(0, n_classes, n_samples)
        return cls(X, y, features = features, label = label)

    def dropna(self) -> 'Dataset':

        """
        Removes all samples containing at least one null value (NaN).
        Updates y accordingly by removing the entries associated with the removed samples.

        Returns
        -------
        self: Dataset
            The modified Dataset object
        """

        mask = ~np.isnan(self.X).any(axis = 1)

        self.X = self.X[mask]
        if self.y is not None:
            self.y = self.y[mask]

        return self

    def fillna(self, value) -> 'Dataset':

        """
        Replaces all null values (NaN) in X with a given value, or with the
        mean or median of each feature.

        Parameters
        ----------
        value: float or str
            The value to fill NaNs with. Can be a float, or the strings
            "mean" or "median" to fill with the feature's mean/median.

        Returns
        -------
        self: Dataset
            The modified Dataset object
        """

        if value == 'mean':
            fill_values = np.nanmean(self.X, axis = 0)
        elif value == 'median':
            fill_values = np.nanmedian(self.X, axis = 0)
        else:
            fill_values = np.full(self.X.shape[1], value)

        nan_mask = np.isnan(self.X)
        col_idxs = np.where(nan_mask)[1]
        self.X[nan_mask] = fill_values[col_idxs]

        return self

    def remove_by_index(self, index: int) -> 'Dataset':

        """
        Removes a sample by its index. Updates y accordingly.

        Parameters
        ----------
        index: int
            The index of the sample to remove

        Returns
        -------
        self: Dataset
            The modified Dataset object
        """

        self.X = np.delete(self.X, index, axis = 0)
        if self.y is not None:
            self.y = np.delete(self.y, index, axis = 0)

        return self


if __name__ == '__main__':
    X = np.array([[1, 2, 3], [4, 5, 6]])
    y = np.array([1, 2])
    features = np.array(['a', 'b', 'c'])
    label = 'y'
    dataset = Dataset(X, y, features, label)
    print(dataset.shape())
    print(dataset.has_label())
    print(dataset.get_classes())
    print(dataset.get_mean())
    print(dataset.get_variance())
    print(dataset.get_median())
    print(dataset.get_min())
    print(dataset.get_max())
    print(dataset.summary())

    
