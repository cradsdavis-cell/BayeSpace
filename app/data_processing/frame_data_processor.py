import pandas as pd
from sklearn.model_selection import train_test_split as _split

from data_processing.data_processor import DataProcessor


class DataFrameProcessor(DataProcessor):
    """
    A data processor for a table that is already in memory. Use it when the data needs no cleaning by
    BayeSpace: it is split into training and testing sets and handed to the Sampler or GP unchanged.
    Extra columns are kept, so a column naming the experiment each row came from can be used to let a
    parameter vary by experiment (``Parameter.vary_by``).

    Args:
        - processed_data_name (str): A name for the data. Results are saved in a folder of this name.
        - data (pd.DataFrame): The data. Must contain the independent variables and the dependent variable.
        - independent_variables (list): The column names of the independent variables.
        - dependent_variable (str): The column name of the dependent variable.
        - train_test_split (float, optional): Ratio of training to test data. Defaults to 0.8. With 1.0 the
          whole table is used for both.
        - seed (int, optional): Seed for the split. Defaults to 42.
    """

    def __init__(self, processed_data_name: str, data: pd.DataFrame, independent_variables: list,
                 dependent_variable: str, train_test_split: float = 0.8, seed: int = 42):
        super().__init__(processed_data_name, None, float(train_test_split), 'data')
        if not isinstance(data, pd.DataFrame):
            raise TypeError('DataFrameProcessor - data must be a pandas DataFrame')
        missing = [c for c in [*independent_variables, dependent_variable] if c not in data.columns]
        if missing:
            raise ValueError(f'DataFrameProcessor - data has no column(s) {missing}')
        self.independent_variables = list(independent_variables)
        self.dependent_variable = dependent_variable
        self.seed = seed
        self.processed_data = data.reset_index(drop=True).copy()

    def process_data(self) -> tuple[pd.DataFrame, pd.DataFrame]:
        """Returns the training data and the testing data."""
        if self.train_test_split == 1:
            return self.processed_data, self.processed_data
        return _split(self.processed_data, test_size=1 - self.train_test_split, random_state=self.seed)

    def get_construction(self) -> dict:
        """
        The construction parameters: the name, the split, the columns, the shape of the table and a
        checksum of its contents, so a saved run is only reused for the same data.
        """
        checksum = int(pd.util.hash_pandas_object(self.processed_data, index=False).sum() % (2 ** 53))
        return {
            'processed_data_name': self.processed_data_name,
            'train_test_split': self.train_test_split,
            'seed': self.seed,
            'independent_variables': self.independent_variables,
            'dependent_variable': self.dependent_variable,
            'n_rows': int(len(self.processed_data)),
            'columns': [str(c) for c in self.processed_data.columns],
            'checksum': checksum,
        }
