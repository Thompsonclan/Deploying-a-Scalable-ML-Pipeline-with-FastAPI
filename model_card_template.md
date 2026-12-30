# Model Card

For additional information, see the Model Card paper: https://arxiv.org/pdf/1810.03993.pdf

## Model Details

Brandon Thompson created this model with starter code supplied by Udacity. It is a random forest classification model using default hyperparameters in `scikit-learn` 1.5.1. 

## Intended Use

This model should be used to predict whether an individual has a salary of 50,000 USD or less or greater than 50,000 USD based on 14 features. The users are students, instructors, or developers demonstrating an end-to-end ML deployment workflow, rather than organizations making real decisions about people.

## Training Data

The training data was split from the original `census.csv` dataset obtained by Udacity from the U.S. Census Bureau. The training data contains 75% of the original dataset's 32,561 rows. No stratification was done to the training set. To use the data, a One Hot Encoder was applied to categorical features, and a label binarizer was applied to the labels.

## Evaluation Data

The evaluation data was split from the same original `census.csv` dataset. The evaluation set contains 25% of the original dataset's 32,561 rows to test the model's inference performance on the metrics above. No stratification was done on this set. To use the data to test the model's performance, the same fitted One-Hot Encoder from training was applied to categorical features for inference. 

## Metrics

The model was evaluated using Precision, Recall, and F1 scores. The values are 0.7311, 0.6246, and 0.6737, respectively.

## Ethical Considerations

There is an imbalance in the dataset's protected groups, which can bias model behavior across groups. In particular, there appear to be more males than females, as well as more white individuals than those of other races. This could cause the model to perform better on overrepresented groups while worse for underrepresented groups, which could indicate a fairness risk.

## Caveats and Recommendations

Because of a limited dataset and a baseline model, it should not be used for real decision-making and should instead be used for education on a Machine Learning pipeline. Another caveat: the model could be improved with fairness checks and broader evaluation to reduce overall bias and make it fairer and more usable. I would recommend continuing to develop the model to reduce bias, as well as possibly increasing the amount of data by using larger census datasets that include the same features to better suit this model for decision-making. 