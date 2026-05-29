import os
import random
import numpy as np
import pandas as pd
from sklearn.preprocessing import LabelEncoder
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, root_mean_squared_error
from lightgbm import LGBMRegressor
from catboost import CatBoostRegressor
import joblib


def seed_everything(seed=42):
    random.seed(seed)
    os.environ['PYTHONHASHSEED'] = str(seed)
    np.random.seed(seed)


seed_everything(42)

experiments_table = pd.DataFrame(columns=[
    'Model Name', 'Data Stage', 'Hyperparameters',
    'Val MAE', 'Val RMSE', 'Test MAE', 'Test RMSE'
])


def log_experiment(model_name, stage, params,
                   y_val_true, y_val_pred, y_test_true, y_test_pred):
    global experiments_table
    new_row = pd.DataFrame([{
        'Model Name': model_name,
        'Data Stage': stage,
        'Hyperparameters': str(params),
        'Val MAE': mean_absolute_error(y_val_true, y_val_pred),
        'Val RMSE': root_mean_squared_error(y_val_true, y_val_pred),
        'Test MAE': mean_absolute_error(y_test_true, y_test_pred),
        'Test RMSE': root_mean_squared_error(y_test_true, y_test_pred)
    }])
    experiments_table = pd.concat([experiments_table, new_row],
                                  ignore_index=True)


def load_and_preprocess():
    current_dir = os.path.dirname(os.path.abspath(__file__))
    data_path = os.path.join(current_dir, '..', 'data',
                             'online_sales_dataset.csv')

    if not os.path.exists(data_path):
        raise FileNotFoundError(
            f"Dataset not found: {os.path.abspath(data_path)}"
        )

    df = pd.read_csv(data_path)

    # Полная очистка
    df = df.drop_duplicates()
    df = df[(df['Quantity'] > 0) & (df['UnitPrice'] > 0)]
    df['CustomerID'] = df['CustomerID'].fillna(-1).astype(int)
    df['WarehouseLocation'] = df['WarehouseLocation'].fillna('Unknown')
    df['ShippingCost'] = df.groupby('Country')['ShippingCost'].transform(
        lambda x: x.fillna(x.median())
    )
    df['ShippingCost'] = df['ShippingCost'].fillna(df['ShippingCost'].median())
    df['PaymentMethod'] = df['PaymentMethod'].replace('paypall', 'PayPal')
    df['InvoiceDate'] = pd.to_datetime(df['InvoiceDate'])

    # Feature Engineering (Новые фичи)
    df['Month'] = df['InvoiceDate'].dt.month
    df['DayOfWeek'] = df['InvoiceDate'].dt.dayofweek
    df['Hour'] = df['InvoiceDate'].dt.hour
    df['IsWeekend'] = df['DayOfWeek'].apply(lambda x: 1 if x >= 5 else 0)
    df['GrossRevenue'] = df['Quantity'] * df['UnitPrice']
    df['DescLength'] = df['Description'].str.len()
    df['Cat_Mean_Quantity'] = df.groupby('Category')['Quantity'].transform(
        'mean'
    )

    # Хронологический сплит (Защита от Data Leakage)
    df = df.sort_values('InvoiceDate').reset_index(drop=True)

    drop_cols = ['InvoiceNo', 'Description', 'InvoiceDate', 'Quantity',
                 'GrossRevenue']
    X = df.drop(columns=drop_cols)
    y = df['Quantity']

    # Кодирование категориальных признаков
    categorical_cols = X.select_dtypes(include=['object']).columns
    for col in categorical_cols:
        le = LabelEncoder()
        X[col] = le.fit_transform(X[col].astype(str))

    train_idx = int(len(df) * 0.7)
    val_idx = int(len(df) * 0.85)

    return (X.iloc[:train_idx], y.iloc[:train_idx],
            X.iloc[train_idx:val_idx], y.iloc[train_idx:val_idx],
            X.iloc[val_idx:], y.iloc[val_idx:])


def main():
    X_train, y_train, X_val, y_val, X_test, y_test = load_and_preprocess()
    print(f"Размер Train: {X_train.shape}")

    # Baseline Линейная Регрессия
    base_features = [col for col in X_train.columns if col not in [
        'Month', 'DayOfWeek', 'Hour', 'IsWeekend', 'DescLength',
        'Cat_Mean_Quantity'
    ]]
    lr_baseline = LinearRegression()
    lr_baseline.fit(X_train[base_features], y_train)
    log_experiment(
        'Linear Regression (Baseline)', 'Raw Data (No FE)', 'Default',
        y_val, lr_baseline.predict(X_val[base_features]),
        y_test, lr_baseline.predict(X_test[base_features])
    )

    # Ridge Регрессия
    ridge = Ridge(alpha=1.0, random_state=42)
    ridge.fit(X_train, y_train)
    log_experiment('Ridge Regression', 'With FE', 'alpha=1.0',
                   y_val, ridge.predict(X_val),
                   y_test, ridge.predict(X_test))

    # Random Forest
    rf = RandomForestRegressor(n_estimators=50, max_depth=10,
                               random_state=42, n_jobs=-1)
    rf.fit(X_train, y_train)
    log_experiment('Random Forest', 'With FE',
                   'n_estimators=50, max_depth=10',
                   y_val, rf.predict(X_val),
                   y_test, rf.predict(X_test))

    # LightGBM v1
    lgb1 = LGBMRegressor(n_estimators=100, learning_rate=0.05,
                         random_state=42, verbose=-1)
    lgb1.fit(X_train, y_train)
    log_experiment('LightGBM (Exp 1)', 'With FE', 'lr=0.05, n_est=100',
                   y_val, lgb1.predict(X_val),
                   y_test, lgb1.predict(X_test))

    # LightGBM - v2 Тюнинг
    lgb2 = LGBMRegressor(n_estimators=150, learning_rate=0.1, max_depth=6,
                         random_state=42, verbose=-1)
    lgb2.fit(X_train, y_train)
    log_experiment('LightGBM (Exp 2)', 'With FE',
                   'lr=0.1, n_est=150, max_depth=6',
                   y_val, lgb2.predict(X_val),
                   y_test, lgb2.predict(X_test))

    # CatBoost Regressor
    cb = CatBoostRegressor(iterations=150, learning_rate=0.1, depth=6,
                           random_seed=42, verbose=0)
    cb.fit(X_train, y_train)
    log_experiment('CatBoost', 'With FE', 'iterations=150, lr=0.1, depth=6',
                   y_val, cb.predict(X_val),
                   y_test, cb.predict(X_test))

    # Ансамбль
    ens_val = (lgb1.predict(X_val) + cb.predict(X_val)) / 2
    ens_test = (lgb1.predict(X_test) + cb.predict(X_test)) / 2
    log_experiment('Ensemble (LGBM + CatBoost)', 'With FE',
                   'Simple Average Blend', y_val, ens_val, y_test, ens_test)

    print("\nИтоговая таблица CP2:")
    sorted_table = experiments_table.sort_values(by='Val MAE').to_string(
        index=False
    )
    print(sorted_table)

    current_dir = os.path.dirname(os.path.abspath(__file__))
    models_dir = os.path.join(current_dir, '..', 'models')
    os.makedirs(models_dir, exist_ok=True)

    print("\nСохранение модели...")
    joblib.dump(ridge, os.path.join(models_dir, 'ridge_model.pkl'))
    print("Готово")


if __name__ == '__main__':
    main()
