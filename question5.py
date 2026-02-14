import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score

kidney_disease_csv = pd.read_csv("kidney_disease.csv")

kidney_disease_csv = kidney_disease_csv.replace("?", pd.NA)

X = kidney_disease_csv.drop(columns=["classification"])
y = kidney_disease_csv["classification"]

X = pd.get_dummies(X, drop_first=True)
X = X.apply(pd.to_numeric, errors="coerce")
X = X.fillna(X.mean())

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.30, random_state=42)

k_values = [1, 3, 5, 7, 9]
accuracies = []

for k in k_values:
    knn = KNeighborsClassifier(n_neighbors=k)
    knn.fit(X_train, y_train)
    y_pred = knn.predict(X_test)
    accuracies.append(accuracy_score(y_test, y_pred))

results_df = pd.DataFrame({"k": k_values, "accuracy": accuracies})

print(results_df)

best_k = results_df.loc[results_df["accuracy"].idxmax(), "k"]
print("\nBest k value:", best_k)

#Q&A
#Q1: In simple the k value changing affects how flexible or smooth the model is.
#Q2: Smaller k values make the model more sensitive to nearby data points in turn causing something called "overfitting" which is when the model learns details that don't matter in turn causing poor performance on other data sets.
#Q3: In large k values, details are smoothed over and is averaged. This causes "underfitting" where the model sometimes smooths out important patterns and ends up too simple and doesn't learn enough from its data.
