import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import confusion_matrix, accuracy_score, precision_score, recall_score, f1_score

kidney_disease_csv = pd.read_csv("kidney_disease.csv")

kidney_disease_csv = kidney_disease_csv.replace("?", pd.NA)

X = kidney_disease_csv.drop(columns=["classification"])
y = kidney_disease_csv["classification"]

X = pd.get_dummies(X, drop_first=True)
X = X.apply(pd.to_numeric, errors="coerce")
X = X.fillna(X.mean())

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.30, random_state=42)

knn = KNeighborsClassifier(n_neighbors=5)
knn.fit(X_train, y_train)

y_pred = knn.predict(X_test)

cm = confusion_matrix(y_test, y_pred)
accuracy = accuracy_score(y_test, y_pred)
precision = precision_score(y_test, y_pred, pos_label="ckd")
recall = recall_score(y_test, y_pred, pos_label="ckd")
f1 = f1_score(y_test, y_pred, pos_label="ckd")

print("Confusion Matrix:",cm)
print("Accuracy:", accuracy)
print("Precision:", precision)
print("Recall:", recall)
print("F1-score:", f1)

#Q&A
#Q1: In this context, true positive means the model accurately predicted kidney disease, which similarly true negative means the model accurately predicted when a patient doesn't have kidney disease. A false positive and negative are in a way contradictory of the positives where they signify a false prediction from the model, for example falsely determining kidney disease when it is actually not there.
#Q2: Accuracy alone may not be enough because it only provides us with a statistic. For more accurate evaluation we need more information on how the model failed and why it failed, in short we need more information than a simple yes or no.
#Q3: Recall would be the most important metric, due to the simple fact, a missed recall would lead to annoyance of accidentally flagging a healthy person, however missing a sick person leads to much more detrimental side effects, as the question proposes.
