import pandas as pd
from sklearn.model_selection import train_test_split

kidney_disease_csv = pd.read_csv("kidney_disease.csv")

X = kidney_disease_csv.drop(columns=["classification"])
y = kidney_disease_csv["classification"]

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.30, random_state=42)

print("Training feature shape:", X_train.shape)
print("Testing feature shape:", X_test.shape)
print("Training label shape:", y_train.shape)
print("Testing label shape:", y_test.shape)

#Q&A
#Q1: Training and testing a model on the same data wouldn't be an accurate test long-term. The model we use could easily adapt and memorize data and instead of learning patterns solely relying on that becoming less stable to use on other data sets.
#Q2: The purpose of the testing set is to see how the model performs on new data, with this test we can sort of imagine the performance of the model with real data sets not in the testing phase/ real-world application.

