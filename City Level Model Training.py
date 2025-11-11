import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_error
import lightgbm as lgb
import optuna
import warnings

warnings.filterwarnings('ignore')

optuna.logging.set_verbosity(optuna.logging.ERROR)

plt.style.use('seaborn-v0_8')
sns.set_palette("husl")

pd.set_option('display.float_format', '{:.2f}'.format)
np.set_printoptions(suppress=True, formatter={'float_kind': '{:,.2f}'.format})


def load_and_prepare_data(file_path):
    """Load and prepare the city consumption data"""
    city = pd.read_csv(file_path, parse_dates=['reading_date'])
    city = city.sort_values('reading_date').reset_index(drop=True)
    return city


def create_features(df):
    """Create all the engineered features"""
    df = df.copy()

    df_indexed = df.set_index('reading_date')

    df['cons_roll_mean_3d'] = df_indexed['city_consumption'].rolling('3D').mean().values
    df['cons_roll_mean_7d'] = df_indexed['city_consumption'].rolling('7D').mean().values
    df['cons_roll_mean_30d'] = df_indexed['city_consumption'].rolling('30D').mean().values

    df['cons_roll_std_7d'] = df_indexed['city_consumption'].rolling('7D').std().values
    df['cons_roll_std_30d'] = df_indexed['city_consumption'].rolling('30D').std().values

    for lag in [1, 3, 7, 30]:
        df[f'cons_lag_{lag}d'] = df['city_consumption'].shift(lag)

    for t in [1, 3, 7, 14, 30]:
        df[f'cons_target_{t}d'] = df['city_consumption'].shift(-t)

    for lag in [1, 3, 7, 14, 30]:
        df[f'temp_lag_{lag}d'] = df['avg_temp'].shift(lag)

    df['temp_roll_mean_3d'] = df_indexed['avg_temp'].rolling('3D').mean().values
    df['temp_roll_mean_7d'] = df_indexed['avg_temp'].rolling('7D').mean().values
    df['temp_roll_mean_30d'] = df_indexed['avg_temp'].rolling('30D').mean().values

    df['temp_roll_std_7d'] = df_indexed['avg_temp'].rolling('7D').std().values
    df['temp_roll_std_30d'] = df_indexed['avg_temp'].rolling('30D').std().values

    df['target_temp_1d'] = df['avg_temp'].shift(-1)
    df['target_temp_3d'] = df['avg_temp'].shift(-3)
    df['target_temp_7d'] = df['avg_temp'].shift(-7)
    df['target_temp_14d'] = df['avg_temp'].shift(-14)
    df['target_temp_30d'] = df['avg_temp'].shift(-30)

    df['year'] = df['reading_date'].dt.year
    df['month'] = df['reading_date'].dt.month
    df['day_of_year'] = df['reading_date'].dt.dayofyear
    df['day_of_week'] = df['reading_date'].dt.dayofweek
    df['is_weekend'] = (df['reading_date'].dt.dayofweek >= 5).astype(int)

    return df


def calculate_metrics(y_true, y_pred):
    """Calculate comprehensive evaluation metrics"""
    mse = mean_squared_error(y_true, y_pred)
    rmse = np.sqrt(mse)
    r2 = r2_score(y_true, y_pred)
    mae = mean_absolute_error(y_true, y_pred)

    mape = np.mean(np.abs((y_true - y_pred) / y_true)) * 100

    smape = np.mean(2 * np.abs(y_true - y_pred) / (np.abs(y_true) + np.abs(y_pred))) * 100

    naive_forecast = np.roll(y_true, 1)[1:]  # Previous day as forecast
    mae_naive = np.mean(np.abs(y_true[1:] - naive_forecast))
    mase = mae / mae_naive if mae_naive != 0 else np.inf

    return {
        'MSE': float(f'{mse:.2f}'),
        'RMSE': float(f'{rmse:.2f}'),
        'R²': float(f'{r2:.4f}'),
        'MAE': float(f'{mae:.2f}'),
        'MAPE': float(f'{mape:.2f}'),
        'sMAPE': float(f'{smape:.2f}'),
        'MASE': float(f'{mase:.4f}')
    }


def optimize_lgb_params(X_train, y_train, X_val, y_val, n_trials=100):
    """Optimize LightGBM hyperparameters using Optuna"""

    def objective(trial):
        params = {
            'objective': 'regression',
            'metric': 'rmse',
            'boosting_type': 'gbdt',
            'num_leaves': trial.suggest_int('num_leaves', 20, 100),
            'learning_rate': trial.suggest_float('learning_rate', 0.01, 0.3),
            'feature_fraction': trial.suggest_float('feature_fraction', 0.6, 1.0),
            'bagging_fraction': trial.suggest_float('bagging_fraction', 0.6, 1.0),
            'bagging_freq': trial.suggest_int('bagging_freq', 1, 10),
            'min_child_samples': trial.suggest_int('min_child_samples', 5, 100),
            'reg_alpha': trial.suggest_float('reg_alpha', 0, 1),
            'reg_lambda': trial.suggest_float('reg_lambda', 0, 1),
            'verbose': -1,
            'random_state': 42
        }

        train_data = lgb.Dataset(X_train, label=y_train)
        val_data = lgb.Dataset(X_val, label=y_val, reference=train_data)

        model = lgb.train(
            params,
            train_data,
            valid_sets=[val_data],
            num_boost_round=1000,
            callbacks=[lgb.early_stopping(50, verbose=False)]
        )

        y_pred = model.predict(X_val)
        rmse = np.sqrt(mean_squared_error(y_val, y_pred))
        return rmse

    study = optuna.create_study(direction='minimize', sampler=optuna.samplers.TPESampler(seed=42))
    study.optimize(objective, n_trials=n_trials)
    return study.best_params


def train_models(X_train, y_train, X_val, y_val, target_horizon, n_trials=100):
    """Train both LightGBM and Linear Regression models with hyperparameter tuning for LightGBM"""
    print(f"Optimizing LightGBM hyperparameters for {target_horizon}-day forecast...")
    best_params = optimize_lgb_params(X_train, y_train, X_val, y_val, n_trials)
    print(f"Best parameters for {target_horizon}-day forecast: {best_params}")

    lgb_params = {
        'objective': 'regression',
        'metric': 'rmse',
        'boosting_type': 'gbdt',
        'verbose': -1,
        'random_state': 42,
        **best_params
    }

    train_data = lgb.Dataset(X_train, label=y_train)
    val_data = lgb.Dataset(X_val, label=y_val, reference=train_data)

    lgb_model = lgb.train(
        lgb_params,
        train_data,
        valid_sets=[val_data],
        num_boost_round=1000,
        callbacks=[lgb.early_stopping(50, verbose=False)]
    )

    lr_model = LinearRegression()
    lr_model.fit(X_train, y_train)

    # Get predictions and clip negative values to zero
    lgb_pred = lgb_model.predict(X_val)
    lr_pred = lr_model.predict(X_val)

    # Clip negative predictions to zero
    lgb_pred = np.clip(lgb_pred, 0, None)
    lr_pred = np.clip(lr_pred, 0, None)

    lgb_metrics = calculate_metrics(y_val, lgb_pred)
    lr_metrics = calculate_metrics(y_val, lr_pred)

    return {
        'lgb_model': lgb_model,
        'lr_model': lr_model,
        'lgb_pred': lgb_pred,
        'lr_pred': lr_pred,
        'lgb_metrics': lgb_metrics,
        'lr_metrics': lr_metrics,
        'best_params': best_params
    }


def plot_predictions(y_val, lgb_pred, lr_pred, dates_val, target_horizon):
    """Plot actual vs predicted values for both models - each graph separately"""
    plt.figure(figsize=(15, 6))
    plt.plot(dates_val, y_val, label='Actual', linewidth=2.5, alpha=0.8, color='black')
    plt.plot(dates_val, lgb_pred, label='LightGBM', linewidth=2, alpha=0.8, color='blue')
    plt.plot(dates_val, lr_pred, label='Linear Regression', linewidth=2, alpha=0.8, color='red')
    plt.title(f'Time Series Comparison - {target_horizon} Day Forecast', fontsize=16,
              fontweight='bold')
    plt.xlabel('Date', fontsize=12)
    plt.ylabel('City Consumption', fontsize=12)
    plt.legend(fontsize=12)
    plt.grid(True, alpha=0.3)
    plt.xticks(rotation=45)
    plt.tight_layout()
    plt.show()

    plt.figure(figsize=(10, 8))
    plt.scatter(y_val, lgb_pred, alpha=0.6, s=40, color='blue', edgecolors='navy', linewidth=0.5)
    plt.plot([y_val.min(), y_val.max()], [y_val.min(), y_val.max()], 'r--', lw=3, alpha=0.8)
    plt.title(f'LightGBM: Actual vs Predicted ({target_horizon}-day forecast)', fontsize=16,
              fontweight='bold')
    plt.xlabel('Actual Consumption', fontsize=12)
    plt.ylabel('Predicted Consumption', fontsize=12)
    plt.grid(True, alpha=0.3)
    ax = plt.gca()
    ax.ticklabel_format(style='plain', axis='both')
    plt.tight_layout()
    plt.show()

    plt.figure(figsize=(10, 8))
    plt.scatter(y_val, lr_pred, alpha=0.6, s=40, color='red', edgecolors='darkred', linewidth=0.5)
    plt.plot([y_val.min(), y_val.max()], [y_val.min(), y_val.max()], 'b--', lw=3, alpha=0.8)
    plt.title(f'Linear Regression: Actual vs Predicted ({target_horizon}-day forecast)',
              fontsize=16, fontweight='bold')
    plt.xlabel('Actual Consumption', fontsize=12)
    plt.ylabel('Predicted Consumption', fontsize=12)
    plt.grid(True, alpha=0.3)
    ax = plt.gca()
    ax.ticklabel_format(style='plain', axis='both')
    plt.tight_layout()
    plt.show()

    lgb_residuals = y_val - lgb_pred
    lr_residuals = y_val - lr_pred

    plt.figure(figsize=(12, 8))
    plt.scatter(lgb_pred, lgb_residuals, alpha=0.6, s=40, label='LightGBM', color='blue',
                edgecolors='navy', linewidth=0.5)
    plt.scatter(lr_pred, lr_residuals, alpha=0.6, s=40, label='Linear Regression', color='red',
                edgecolors='darkred', linewidth=0.5)
    plt.axhline(y=0, color='green', linestyle='--', linewidth=3, alpha=0.8)
    plt.title(f'Residuals Plot ({target_horizon}-day forecast)', fontsize=16, fontweight='bold')
    plt.xlabel('Predicted Consumption', fontsize=12)
    plt.ylabel('Residuals (Actual - Predicted)', fontsize=12)
    plt.legend(fontsize=12)
    plt.grid(True, alpha=0.3)
    ax = plt.gca()
    ax.ticklabel_format(style='plain', axis='both')
    plt.tight_layout()
    plt.show()


def main():
    """Main function to run the complete forecasting pipeline"""
    city = load_and_prepare_data("./data/dev/processed/city.csv")

    train_data = city[city['reading_date'].dt.year.isin([2022, 2023])].copy()
    val_data = city[city['reading_date'].dt.year == 2024].copy()

    print(
        f"Training data: {len(train_data)} records ({train_data['reading_date'].min()} to {train_data['reading_date'].max()})")
    print(
        f"Validation data: {len(val_data)} records ({val_data['reading_date'].min()} to {val_data['reading_date'].max()})")

    print("\nCreating features...")
    train_features = create_features(train_data)
    val_features = create_features(val_data)

    target_horizons = [1, 3, 7, 14, 30]

    feature_cols = [col for col in train_features.columns
                    if col not in ['reading_date', 'city_consumption']
                    and not col.startswith('cons_target_')]

    print(f"Using {len(feature_cols)} features: {feature_cols}.")

    all_results = {}

    for horizon in target_horizons:
        print(f"\n{'=' * 60}")
        print(f"Training models for {horizon}-day forecast horizon")
        print(f"{'=' * 60}")

        target_col = f'cons_target_{horizon}d'

        train_clean = train_features.dropna(subset=feature_cols + [target_col])
        X_train = train_clean[feature_cols]
        y_train = train_clean[target_col]

        val_clean = val_features.dropna(subset=feature_cols + [target_col])
        X_val = val_clean[feature_cols]
        y_val = val_clean[target_col]
        dates_val = val_clean['reading_date']

        print(f"Training samples: {len(X_train)}, Validation samples: {len(X_val)}")

        if len(X_val) == 0:
            print(f"No validation samples available for {horizon}-day horizon. Skipping...")
            continue

        results = train_models(X_train, y_train, X_val, y_val, horizon, n_trials=100)
        all_results[horizon] = results

        print(f"\nMetrics for {horizon}-day forecast:")
        print("-" * 50)

        lgb_formatted = {}
        lr_formatted = {}

        for key, value in results['lgb_metrics'].items():
            if key in ['MSE', 'RMSE', 'MAE']:
                lgb_formatted[key] = f"{value:,.2f}"
            else:
                lgb_formatted[key] = f"{value:.2f}"

        for key, value in results['lr_metrics'].items():
            if key in ['MSE', 'RMSE', 'MAE']:
                lr_formatted[key] = f"{value:,.2f}"
            else:
                lr_formatted[key] = f"{value:.2f}"

        metrics_df = pd.DataFrame({
            'LightGBM': lgb_formatted,
            'Linear Regression': lr_formatted
        })

        print(metrics_df)

        plot_predictions(y_val, results['lgb_pred'], results['lr_pred'], dates_val, horizon)

    print(f"\n{'=' * 80}")
    print("SUMMARY: Model Performance Comparison Across All Horizons")
    print(f"{'=' * 80}")

    summary_data = []
    for horizon in target_horizons:
        if horizon in all_results:
            lgb_metrics = all_results[horizon]['lgb_metrics']
            lr_metrics = all_results[horizon]['lr_metrics']

            summary_data.append({
                'Horizon': f'{horizon}d',
                'LGB_RMSE': lgb_metrics['RMSE'],
                'LR_RMSE': lr_metrics['RMSE'],
                'LGB_R²': lgb_metrics['R²'],
                'LR_R²': lr_metrics['R²'],
                'LGB_MAPE': lgb_metrics['MAPE'],
                'LR_MAPE': lr_metrics['MAPE'],
                'LGB_sMAPE': lgb_metrics['sMAPE'],
                'LR_sMAPE': lr_metrics['sMAPE']
            })

    if summary_data:
        summary_df = pd.DataFrame(summary_data)

        for col in ['LGB_RMSE', 'LR_RMSE']:
            summary_df[col] = summary_df[col].apply(lambda x: f"{x:,.2f}")
        for col in ['LGB_R²', 'LR_R²']:
            summary_df[col] = summary_df[col].apply(lambda x: f"{x:.4f}")
        for col in ['LGB_MAPE', 'LR_MAPE', 'LGB_sMAPE', 'LR_sMAPE']:
            summary_df[col] = summary_df[col].apply(lambda x: f"{x:.2f}")

        print(summary_df)

        plot_df = pd.DataFrame(summary_data)  # Use original numeric data for plots
        horizons = plot_df['Horizon']

        plt.figure(figsize=(12, 6))
        plt.plot(horizons, plot_df['LGB_RMSE'], marker='o', label='LightGBM', linewidth=3,
                 markersize=8)
        plt.plot(horizons, plot_df['LR_RMSE'], marker='s', label='Linear Regression', linewidth=3,
                 markersize=8)
        plt.title('RMSE Comparison Across Forecast Horizons', fontsize=16, fontweight='bold')
        plt.xlabel('Forecast Horizon', fontsize=12)
        plt.ylabel('RMSE', fontsize=12)
        plt.legend(fontsize=12)
        plt.grid(True, alpha=0.3)
        plt.gca().ticklabel_format(style='plain', axis='y')
        plt.tight_layout()
        plt.show()

        plt.figure(figsize=(12, 6))
        plt.plot(horizons, plot_df['LGB_R²'], marker='o', label='LightGBM', linewidth=3,
                 markersize=8)
        plt.plot(horizons, plot_df['LR_R²'], marker='s', label='Linear Regression', linewidth=3,
                 markersize=8)
        plt.title('R² Score Comparison Across Forecast Horizons', fontsize=16, fontweight='bold')
        plt.xlabel('Forecast Horizon', fontsize=12)
        plt.ylabel('R² Score', fontsize=12)
        plt.legend(fontsize=12)
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.show()

        plt.figure(figsize=(12, 6))
        plt.plot(horizons, plot_df['LGB_MAPE'], marker='o', label='LightGBM', linewidth=3,
                 markersize=8)
        plt.plot(horizons, plot_df['LR_MAPE'], marker='s', label='Linear Regression', linewidth=3,
                 markersize=8)
        plt.title('MAPE Comparison Across Forecast Horizons', fontsize=16, fontweight='bold')
        plt.xlabel('Forecast Horizon', fontsize=12)
        plt.ylabel('MAPE (%)', fontsize=12)
        plt.legend(fontsize=12)
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.show()

        plt.figure(figsize=(12, 6))
        plt.plot(horizons, plot_df['LGB_sMAPE'], marker='o', label='LightGBM', linewidth=3,
                 markersize=8)
        plt.plot(horizons, plot_df['LR_sMAPE'], marker='s', label='Linear Regression', linewidth=3,
                 markersize=8)
        plt.title('sMAPE Comparison Across Forecast Horizons', fontsize=16, fontweight='bold')
        plt.xlabel('Forecast Horizon', fontsize=12)
        plt.ylabel('sMAPE (%)', fontsize=12)
        plt.legend(fontsize=12)
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.show()

        if 1 in all_results:
            lgb_model = all_results[1]['lgb_model']
            feature_importance = pd.DataFrame({
                'feature': feature_cols,
                'importance': lgb_model.feature_importance(importance_type='gain')
            }).sort_values('importance', ascending=False)

            plt.figure(figsize=(12, 8))
            top_features = feature_importance.head(15)
            plt.barh(range(len(top_features)), top_features['importance'])
            plt.yticks(range(len(top_features)), top_features['feature'])
            plt.xlabel('Feature Importance (Gain)')
            plt.title('Top 15 Feature Importance - LightGBM (1-day forecast)')
            plt.gca().invert_yaxis()
            plt.tight_layout()
            plt.show()

    print("\n" + "=" * 80)
    print("Analysis Complete!")
    print("=" * 80)

    return all_results


if __name__ == "__main__":
    results = main()