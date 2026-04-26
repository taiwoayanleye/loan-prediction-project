import pandas as pd

def load_data(path):
    return pd.read_csv(path)

def filter_age(df):
    return df[(df['person_age'] >= 18) & (df['person_age'] <= 100)]