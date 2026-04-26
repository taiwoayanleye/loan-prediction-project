from src.data import load_data, filter_age
from src.preprocess import scale_numeric, encode_categorical
from src.model import train_model, predict
from src.evaluate import evaluate
from src.features import get_feature_importance

from sklearn.model_selection import train_test_split

# Load
df = load_data("data/loan_data.csv")

# Clean
df = filter_age(df)

# Process
df = scale_numeric(df)
df = encode_categorical(df)

# Split
X = df.drop("loan_status", axis=1)
y = df["loan_status"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# Train
model = train_model(X_train, y_train)

# Predict
y_pred = predict(model, X_test)

# Evaluate
metrics = evaluate(y_test, y_pred)
print(metrics)

# Feature importance
importance = get_feature_importance(model, X.columns)
print(importance.head(10))