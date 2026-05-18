from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score
import joblib

# Load dataset
data = load_iris()
X = data.data
y = data.target

# Split data
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Logistic Regression
log_model = LogisticRegression()
log_model.fit(X_train, y_train)

# KNN
knn_model = KNeighborsClassifier(n_neighbors=5)
knn_model.fit(X_train, y_train)

# SVM
svm_model = SVC()
svm_model.fit(X_train, y_train)

# Accuracy
print("Logistic Accuracy:", accuracy_score(y_test, log_model.predict(X_test)))
print("KNN Accuracy:", accuracy_score(y_test, knn_model.predict(X_test)))
print("SVM Accuracy:", accuracy_score(y_test, svm_model.predict(X_test)))

# Save all models
joblib.dump(log_model, "logistic.pkl")
joblib.dump(knn_model, "knn.pkl")
joblib.dump(svm_model, "svm.pkl")