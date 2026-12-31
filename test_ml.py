import pytest
import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier
import ml.model
import ml.data

@pytest.fixture
def sample_processed_data():
    """
    Simple function to generate some data for unit testing, 
    and process the data via ml.data.process_data().
    Returns X, and y as data and labels respectively.
    """

    data = pd.DataFrame(
        {
            "age": [29, 50],
            "workclass": ["Private", "Self-emp-not-inc"],
            "fnlgt": [226802, 80001],
            "education": ["Bachelors", "HS-grad"],
            "education-num": [13, 9],
            "marital-status": ["Married-civ-spouse", "Divorced"],
            "occupation": ["Tech-support", "Adm-clerical"],
            "relationship": ["Husband", "Unmarried"],
            "race": ["White", "Black"],
            "sex": ["Male", "Female"],
            "capital-gain": [0, 1000],
            "capital-loss": [500, 0],
            "hours-per-week": [40, 40],
            "native-country": ["United-States", "United-States"],
            "salary": ["<=50K", ">50K"]
        }
    )

    cat_features = [
        "workclass",
        "education",
        "marital-status",
        "occupation",
        "relationship",
        "race",
        "sex",
        "native-country"
    ]

    X, y, _, _ = ml.data.process_data(
        X=data,
        categorical_features=cat_features,
        label="salary",
    )

    return X, y

# TODO: implement the first test. Change the function name and input as needed
def test_process_data(sample_processed_data):
    """
    Test that process_data returns the expected shape.
    """
    X, y = sample_processed_data
    assert isinstance(X, np.ndarray) and isinstance(y, np.ndarray)
    assert len(X) == 2 and len(y) == 2


# TODO: implement the second test. Change the function name and input as needed
def test_compute_model_metrics():
    """
    Test that compute_model_metrics returns the expected
    precision, recall, and fbeta scores for known labels and predictions.
    """
    y = [1, 0, 1, 1]
    preds = [1, 0, 0, 1]

    p, r, fbeta = ml.model.compute_model_metrics(y, preds) 
    
    assert p == pytest.approx(1)
    assert r == pytest.approx(0.666666666666667)
    assert fbeta == pytest.approx(0.8)


# TODO: implement the third test. Change the function name and input as needed
def test_train_model(sample_processed_data):
    """
    Test that train_model returns a fitted random forest classifier model 
    """
    X, y = sample_processed_data
    model = ml.model.train_model(X, y)

    assert isinstance(model, RandomForestClassifier)
    assert hasattr(model, "estimators_") and model.estimators_
