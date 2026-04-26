from sklearn.preprocessing import StandardScaler
import pandas as pd

def scale_numeric(df, target_col='loan_status'):
    numeric_cols = df.select_dtypes(include=['number']).columns.tolist()
    if target_col in numeric_cols:
        numeric_cols.remove(target_col)

    scaler = StandardScaler()
    df[numeric_cols] = scaler.fit_transform(df[numeric_cols])
    return df

def encode_categorical(df):
    categorical_cols = df.select_dtypes(include=['object']).columns.tolist()
    return pd.get_dummies(df, columns=categorical_cols, drop_first=True)