from datetime import datetime
import holidays
import pandas as pd
import numpy as np
import lightgbm as lgb
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, mean_absolute_percentage_error
from sklearn.preprocessing import LabelEncoder
import matplotlib.pyplot as plt
import seaborn as sns
import warnings
from meteostat import Daily, Point
pd.set_option('display.max_columns', None)

warnings.filterwarnings('ignore')


class MultiHorizonDailyUsagePredictionPipeline:
    def __init__(self):
        self.models = {}
        self.label_encoder = LabelEncoder()
        self.feature_columns = None
        self.results = {}
        self.horizons = [1, 3, 7, 14, 30]

    def load_data(self, file_path):
        """Load and prepare the dataset"""
        df = pd.read_csv(file_path, parse_dates=['reading_date'])
        print("Data is loaded.")
        return df

    def create_train_val_split(self, df):
        """Split data into train (2022-2023) and validation (2024) BEFORE feature engineering"""
        # Make sure dates are datetime here so the split is correct and stable
        df = df.copy()
        df['reading_date'] = pd.to_datetime(df['reading_date'])
        df['year'] = df['reading_date'].dt.year

        train_data = df[df['year'].isin([2022, 2023])].copy()
        val_data = df[df['year'] == 2024].copy()

        print("Initial split:")
        print(
            f"Train data shape: {train_data.shape} (Years: {sorted(train_data['year'].unique())})")
        print(
            f"Validation data shape: {val_data.shape} (Years: {sorted(val_data['year'].unique())})")

        return train_data, val_data

    def prepare_features_for_split(self, df, is_train=True):
        """
        Generate ALL features (moved from add_essential_features) for a specific split (train or validation).
        Everything is computed within this split only (post-split) to prevent leakage across years.
        """
        df = df.copy()

        # -------------------------------------------------------------------------
        # Core hygiene: datetime + sorting for correct groupby/rolling/shift order
        # -------------------------------------------------------------------------
        print(f"Preparing features for {'training' if is_train else 'validation'} data...")
        df['reading_date'] = pd.to_datetime(df['reading_date'])
        df = df.sort_values(['consumer_id', 'reading_date']).reset_index(drop=True)

        # -------------------------------------------------------------------------
        # Label encoding (fit on train, transform on val; unseen consumers -> -1)
        # -------------------------------------------------------------------------
        if is_train:
            df['consumer_enc'] = self.label_encoder.fit_transform(df['consumer_id'])
            print(f"Fitted label encoder on {len(self.label_encoder.classes_)} unique consumers")
        else:
            known = set(self.label_encoder.classes_)
            uniq = set(df['consumer_id'].unique())
            new_ids = uniq - known
            if new_ids:
                print(f"Warning: {len(new_ids)} consumers in validation not seen in training")
                df['consumer_enc'] = df['consumer_id'].apply(
                    lambda x: self.label_encoder.transform([x])[0] if x in known else -1
                )
            else:
                df['consumer_enc'] = self.label_encoder.transform(df['consumer_id'])

        # -------------------------------------------------------------------------
        # TIME-BASED FEATURES (from add_essential_features)
        # -------------------------------------------------------------------------
        df['dayofweek'] = df['reading_date'].dt.dayofweek
        df['month'] = df['reading_date'].dt.month
        df['quarter'] = df['reading_date'].dt.quarter
        df['day_of_month'] = df['reading_date'].dt.day

        df['is_weekend'] = (df['reading_date'].dt.dayofweek >= 5).astype(int)
        df['is_winter'] = df['reading_date'].dt.month.isin([12, 1, 2]).astype(int)
        df['is_summer'] = df['reading_date'].dt.month.isin([6, 7, 8]).astype(int)

        df['month_sin'] = np.sin(2 * np.pi * df['month'] / 12)
        df['month_cos'] = np.cos(2 * np.pi * df['month'] / 12)
        df['dayofweek_sin'] = np.sin(2 * np.pi * df['dayofweek'] / 7)
        df['dayofweek_cos'] = np.cos(2 * np.pi * df['dayofweek'] / 7)

        # -------------------------------------------------------------------------
        # CONSUMPTION LAGS (your existing design)
        # -------------------------------------------------------------------------
        for n in [1, 3, 7, 14, 30]:
            df[f'lag_{n}'] = df.groupby('consumer_id')['actual_consumption'].shift(n)

        # -------------------------------------------------------------------------
        # ROLLING STATISTICS (from add_essential_features)
        # Also keep your existing "roll_*" + z-score block for continuity.
        # -------------------------------------------------------------------------
        print("Adding rolling statistics...")
        # Exact names from add_essential_features
        for window in [1, 3, 7, 14, 30]:
            df[f'rolling_mean_{window}d'] = (
                df.groupby('consumer_id')['actual_consumption']
                .transform(lambda x: x.rolling(window=window, min_periods=1).mean())
            )
            df[f'rolling_std_{window}d'] = (
                df.groupby('consumer_id')['actual_consumption']
                .transform(lambda x: x.rolling(window=window, min_periods=1).std())
            )

        # Ratios versus week/month rolling means
        df['consumption_vs_week_avg'] = df['actual_consumption'] / (df['rolling_mean_7d'] + 1e-8)
        df['consumption_vs_month_avg'] = df['actual_consumption'] / (df['rolling_mean_30d'] + 1e-8)

        # Your original 30d shifted stats + z-score (kept as-is; these are leakage-safe)
        grp = df.groupby('consumer_id')['actual_consumption']
        df['roll_mean_30d'] = grp.transform(
            lambda x: x.rolling(window=30, min_periods=1).mean()).shift(1)
        df['roll_std_30d'] = grp.transform(
            lambda x: x.rolling(window=30, min_periods=1).std()).shift(1)
        df['roll_std_30d'].replace(0, np.nan, inplace=True)

        df['z_score_consumption'] = (
                (df['actual_consumption'] - df['roll_mean_30d']) / df['roll_std_30d']
        ).fillna(0)
        df['z_score_consumption'] = (
            df.groupby('consumer_id')['z_score_consumption'].shift(1).fillna(0)
        )

        # -------------------------------------------------------------------------
        # TEMPERATURE FEATURES (from add_essential_features)
        # -------------------------------------------------------------------------
        print("Adding temperature features...")
        df['temp_squared'] = df['avg_temp'] ** 2
        df['heating_degree_days'] = np.maximum(18 - df['avg_temp'], 0)  # base 18°C
        df['cooling_degree_days'] = np.maximum(df['avg_temp'] - 24, 0)  # base 24°C
        df['temp_consumption_interaction'] = df['actual_consumption'] * df['avg_temp']

        # Temp lags
        for lag in [1, 3, 7]:
            df[f'temp_lag_{lag}'] = df.groupby('consumer_id')['avg_temp'].shift(lag)

        # Temp rolling means
        for window in [3, 7, 14]:
            df[f'temp_rolling_mean_{window}d'] = (
                df.groupby('consumer_id')['avg_temp']
                .transform(lambda x: x.rolling(window=window, min_periods=1).mean())
            )

        # Temp changes
        df['temp_change_1d'] = df.groupby('consumer_id')['avg_temp'].diff(1)
        df['temp_change_3d'] = df.groupby('consumer_id')['avg_temp'].diff(3)

        # -------------------------------------------------------------------------
        # TARGETS (your forecasting targets)
        # -------------------------------------------------------------------------
        for h in [1, 3, 7, 14, 30]:
            df[f'target_{h}d'] = df.groupby('consumer_id')['actual_consumption'].shift(-h)

        # -------------------------------------------------------------------------
        # TYPE CLEANUP: make features numeric but DO NOT touch targets or core IDs/dates
        # -------------------------------------------------------------------------
        print("Converting all features to numeric format...")
        keep_as_is = {'reading_date', 'consumer_id', 'reading', 'consumer_enc'}
        # Keep all target columns NaN where appropriate (don’t fill with 0)
        keep_as_is.update({c for c in df.columns if c.startswith('target_')})

        for col in df.columns:
            if col not in keep_as_is:
                df[col] = pd.to_numeric(df[col], errors='coerce').fillna(0).astype(float)

        # Optional: try to coerce consumer_id to int (won’t error if it can’t)
        try:
            df['consumer_id'] = df['consumer_id'].astype(int)
        except Exception:
            print("Warning: consumer_id could not be converted to int, keeping as-is")

        split_type = "training" if is_train else "validation"
        print(f"Feature engineering completed for {split_type}. Shape: {df.shape}")
        # (Not printing "features added" count here because it can be misleading across splits)
        print(df.columns)
        return df

    def set_feature_columns(self, df):
        """Set feature columns based on available columns (exclude targets + identifiers)."""
        # Include both your original prefixes and the new ones moved over from add_essential_features
        prefixes = (
            'lag_', 'roll_', 'rolling_', 'is_', 'day', 'week', 'year', 'z_', 'month', 'quarter',
            'consumer_enc', 'temp', 'heating', 'cooling', 'avg', 'consumption_vs'
        )
        excluded_exact = {'reading_date', 'consumer_id', 'reading', 'actual_consumption', 'year'}
        feature_cols = [
            c for c in df.columns
            if c.startswith(prefixes)
               and not c.startswith('target_')
               and c not in excluded_exact
        ]
        self.feature_columns = feature_cols
        print(f"Feature columns identified: {len(self.feature_columns)} features")
        return self.feature_columns

    def clean_data_for_training(self, train_data, val_data):
        """Remove rows with missing targets or features"""
        target_cols = [f'target_{h}d' for h in self.horizons]

        print("Before cleaning:")
        print(f"Train: {train_data.shape}, Val: {val_data.shape}")

        train_clean = train_data.dropna(subset=target_cols).copy()
        val_clean = val_data.dropna(subset=target_cols).copy()

        print("After removing missing targets:")
        print(f"Train: {train_clean.shape}, Val: {val_clean.shape}")

        train_clean = train_clean.dropna(subset=self.feature_columns)
        val_clean = val_clean.dropna(subset=self.feature_columns)

        print("After removing missing features:")
        print(f"Train: {train_clean.shape}, Val: {val_clean.shape}")

        return train_clean, val_clean

    def clip_predictions(self, predictions, model_name, horizon):
        """
        Clip predictions to ensure no negative consumption.
        Also log how many predictions were clipped for transparency.
        """
        negative_count = np.sum(predictions < 0)
        total_count = len(predictions)

        if negative_count > 0:
            print(
                f"⚠️  WARNING: {model_name} for {horizon}-day horizon predicted {negative_count}/{total_count} "
                f"({negative_count / total_count * 100:.2f}%) NEGATIVE consumption values!")
            print(f"   Minimum prediction was: {predictions.min():.4f}")
            print(f"   These will be clipped to 0.0 (no negative energy consumption allowed! 😏)")

        # Clip all predictions to be >= 0
        clipped_predictions = np.maximum(predictions, 0.0)

        return clipped_predictions

    def train_models_for_horizon(self, train_data, horizon):
        """Train models for a specific horizon"""
        target_col = f'target_{horizon}d'
        X_train = train_data[self.feature_columns]
        y_train = train_data[target_col]

        print(f"\nTraining models for {horizon}-day horizon...")
        print(f"Training features shape: {X_train.shape}")
        print(f"Training target shape: {y_train.shape}")

        horizon_models = {}

        # 1. LightGBM
        print(f"Training LightGBM for {horizon}-day ahead...")
        lgb_train = lgb.Dataset(X_train, label=y_train)

        lgb_params = {
            'objective': 'regression',
            'metric': 'rmse',
            'boosting_type': 'gbdt',
            'num_leaves': 182,
            'learning_rate': 0.06808618728018409,
            'feature_fraction': 0.7487165724102811,
            'bagging_fraction': 0.7896762652560935,
            'bagging_freq': 5,
            'verbose': -1,
            'random_state': 42,
            'max_depth': 6,
            'min_child_samples': 6,
            'subsample': 0.6607022444591759,
            'reg_alpha': 9.912771961435997,
            'reg_lambda': 4.506821321789013,
            'colsample_bytree': 0.7110492120518128,
            'n_estimators': 1000
        }

        horizon_models['lightgbm'] = lgb.train(
            lgb_params,
            lgb_train,
            num_boost_round=750,
            valid_sets=[lgb_train],
            callbacks=[lgb.early_stopping(60), lgb.log_evaluation(0)]
        )

        # 2. Linear Regression
        print(f"Training Linear Regression for {horizon}-day ahead...")
        horizon_models['linear_regression'] = LinearRegression()
        horizon_models['linear_regression'].fit(X_train, y_train)

        return horizon_models

    def train_all_models(self, train_data):
        """Train models for all horizons"""
        print("Training models for all horizons...")
        print("=" * 50)

        for horizon in self.horizons:
            self.models[horizon] = self.train_models_for_horizon(train_data, horizon)

        print("\nAll models trained successfully!")

    def evaluate_models_for_horizon(self, train_data, val_data, horizon, seasonal_period=1):
        """Evaluate models for a specific horizon"""
        target_col = f'target_{horizon}d'
        X_val = val_data[self.feature_columns]
        y_val = val_data[target_col]

        y_train = train_data[target_col]
        naive_diff = np.abs(y_train.diff(seasonal_period)).dropna()
        mase_denominator = naive_diff.mean()

        print(f"\n--- Evaluating {horizon}-day horizon ---")
        print(f"Validation features shape: {X_val.shape}")
        print(f"Validation target shape: {y_val.shape}")

        horizon_results = {}
        horizon_predictions = {}

        def safe_mape(y_true, y_pred):
            mask = y_true != 0
            return np.mean(np.abs((y_true[mask] - y_pred[mask]) / y_true[mask])) * 100

        def smape(y_true, y_pred):
            denom = (np.abs(y_true) + np.abs(y_pred))
            mask = denom != 0
            return np.mean(2.0 * np.abs(y_pred[mask] - y_true[mask]) / denom[mask]) * 100

        for model_name, model in self.models[horizon].items():
            print(f"\nEvaluating {model_name} for {horizon}-day ahead...")

            if model_name == 'lightgbm':
                y_pred_raw = model.predict(X_val)
            else:
                y_pred_raw = model.predict(X_val)

            # 🚨 CLIP NEGATIVE PREDICTIONS TO ZERO! 🚨
            y_pred = self.clip_predictions(y_pred_raw, model_name, horizon)

            horizon_predictions[model_name] = y_pred

            mae = mean_absolute_error(y_val, y_pred)
            rmse = np.sqrt(mean_squared_error(y_val, y_pred))
            mape = safe_mape(y_val, y_pred)
            _smape = smape(y_val.values, y_pred)

            if mase_denominator > 0:
                mase = mae / mase_denominator
            else:
                mase = np.nan

            ss_res = np.sum((y_val - y_pred) ** 2)
            ss_tot = np.sum((y_val - np.mean(y_val)) ** 2)
            r2 = 1 - (ss_res / ss_tot)

            horizon_results[model_name] = {
                'MAE': mae,
                'RMSE': rmse,
                'MAPE': mape,
                'sMAPE': _smape,
                'MASE': mase,
                'R²': r2
            }

            print(f"MAE:  {mae:.4f}")
            print(f"RMSE: {rmse:.4f}")
            print(f"MAPE: {mape:.2f}%")
            print(f"sMAPE:{_smape:.2f}%")
            print(f"MASE: {mase:.4f}")
            print(f"R²:   {r2:.4f}")

        return horizon_results, horizon_predictions, y_val

    def evaluate_all_models(self, train_data, val_data):
        """Evaluate models for all horizons"""
        print("\nEvaluating models for all horizons...")
        print("=" * 60)

        all_predictions = {}
        all_actuals = {}

        for horizon in self.horizons:
            horizon_results, horizon_predictions, y_actual = self.evaluate_models_for_horizon(
                train_data, val_data, horizon
            )
            self.results[horizon] = horizon_results
            all_predictions[horizon] = horizon_predictions
            all_actuals[horizon] = y_actual

        return all_predictions, all_actuals

    def plot_horizon_comparison(self):
        """Plot performance comparison across horizons"""
        horizons_data = []
        for horizon in self.horizons:
            for model_name in self.models[horizon].keys():
                for metric in ['MAE', 'RMSE', 'MAPE', 'R²']:
                    horizons_data.append({
                        'Horizon': f'{horizon}d',
                        'Model': model_name,
                        'Metric': metric,
                        'Value': self.results[horizon][model_name][metric]
                    })

        df_plot = pd.DataFrame(horizons_data)

        fig, axes = plt.subplots(2, 2, figsize=(16, 12))
        axes = axes.ravel()

        metrics = ['MAE', 'RMSE', 'MAPE', 'R²']

        for i, metric in enumerate(metrics):
            metric_data = df_plot[df_plot['Metric'] == metric]

            pivot_data = metric_data.pivot(index='Horizon', columns='Model', values='Value')

            pivot_data.plot(kind='bar', ax=axes[i], rot=45)
            axes[i].set_title(f'{metric} by Horizon')
            axes[i].set_xlabel('Prediction Horizon')
            axes[i].set_ylabel(metric)
            axes[i].legend(title='Model')
            axes[i].grid(True, alpha=0.3)

        plt.tight_layout()
        plt.show()

    def plot_predictions_by_horizon(self, all_predictions, all_actuals, val_data):
        """Plot actual vs predicted for each horizon (best model only) - NO NEGATIVE VALUES!"""
        fig, axes = plt.subplots(2, 3, figsize=(18, 12))
        axes = axes.ravel()

        for i, horizon in enumerate(self.horizons):
            if i >= len(axes):
                break

            best_model = min(self.results[horizon].keys(),
                             key=lambda x: self.results[horizon][x]['RMSE'])

            y_actual = all_actuals[horizon]
            y_pred = all_predictions[horizon][best_model]

            # Ensure we only plot positive values (though predictions should already be clipped)
            mask = (y_actual >= 0) & (y_pred >= 0)
            y_actual_filtered = y_actual[mask]
            y_pred_filtered = y_pred[mask]

            axes[i].scatter(y_actual_filtered, y_pred_filtered, alpha=0.6)
            axes[i].plot([y_actual_filtered.min(), y_actual_filtered.max()],
                         [y_actual_filtered.min(), y_actual_filtered.max()], 'r--', lw=2)
            axes[i].set_xlabel('Actual Consumption (≥0)')
            axes[i].set_ylabel('Predicted Consumption (≥0)')
            axes[i].set_title(
                f'{horizon}-day Ahead: {best_model.title()}\nR² = {self.results[horizon][best_model]["R²"]:.4f}')
            axes[i].grid(True, alpha=0.3)

            # Set axis limits to start from 0
            axes[i].set_xlim(left=0)
            axes[i].set_ylim(bottom=0)

        if len(self.horizons) == 5:
            axes[5].set_visible(False)

        plt.tight_layout()
        plt.show()

    def plot_daily_actual_vs_predicted(self, predictions, y_actual, val_data, horizon):
        """
        Plot daily-averaged actual vs. predicted consumption as two lines on the same axes.
        Ensures all values are non-negative.
        """
        df = val_data.copy()
        df['predicted'] = predictions

        # Ensure no negative values in the plot
        df['predicted'] = np.maximum(df['predicted'], 0.0)
        df['actual_consumption'] = np.maximum(df['actual_consumption'], 0.0)

        daily = df.groupby('reading_date')[['actual_consumption', 'predicted']].mean()

        fig, ax = plt.subplots(figsize=(14, 6))
        ax.plot(daily.index, daily['actual_consumption'],
                label='Actual Consumption', linewidth=1.5, alpha=0.8)
        ax.plot(daily.index, daily['predicted'],
                label='Predicted Consumption', linewidth=1.5, alpha=0.8)

        ax.set_title(
            f'Daily Average: Actual vs. Predicted Consumption {horizon}-days ahead\n',
            fontsize=16, fontweight='bold')
        ax.set_xlabel('Date')
        ax.set_ylabel('Consumption (≥0)')
        ax.legend()
        ax.grid(True, alpha=0.3)
        ax.set_ylim(bottom=0)  # Force y-axis to start from 0
        plt.xticks(rotation=45)
        plt.tight_layout()
        plt.show()

    def print_comprehensive_summary(self):
        """Print comprehensive summary of all results"""
        print("\n" + "=" * 80)
        print("MULTI-HORIZON MODEL PERFORMANCE SUMMARY")
        print("🚨 ALL NEGATIVE PREDICTIONS HAVE BEEN CLIPPED TO ZERO! 🚨")
        print("=" * 80)

        for horizon in self.horizons:
            print(f"\n{horizon}-DAY AHEAD PREDICTIONS:")
            print("-" * 40)

            results_df = pd.DataFrame(self.results[horizon]).T
            results_df = results_df.round(4)
            print(results_df)

            print(f"\nBest Models for {horizon}-day horizon:")
            print(f"  Lowest MAE: {results_df['MAE'].idxmin()} ({results_df['MAE'].min():.4f})")
            print(f"  Lowest RMSE: {results_df['RMSE'].idxmin()} ({results_df['RMSE'].min():.4f})")
            print(f"  Lowest MAPE: {results_df['MAPE'].idxmin()} ({results_df['MAPE'].min():.2f}%)")
            print(f"  Highest R²: {results_df['R²'].idxmax()} ({results_df['R²'].max():.4f})")

    def get_feature_importance_by_horizon(self, top_n=10):
        """Get feature importance for each horizon (LightGBM only)"""
        print(f"\nFEATURE IMPORTANCE BY HORIZON (Top {top_n})")
        print("=" * 60)

        fig, axes = plt.subplots(2, 3, figsize=(20, 12))
        axes = axes.ravel()

        for i, horizon in enumerate(self.horizons):
            if i >= len(axes):
                break

            if 'lightgbm' in self.models[horizon]:
                importance = self.models[horizon]['lightgbm'].feature_importance()
                feature_imp = pd.DataFrame({
                    'feature': self.feature_columns,
                    'importance': importance
                }).sort_values('importance', ascending=False)

                print(f"\n{horizon}-day horizon - Top {top_n} Important Features:")
                print(feature_imp.head(top_n))

                top_features = feature_imp.head(top_n)
                axes[i].barh(range(len(top_features)), top_features['importance'])
                axes[i].set_yticks(range(len(top_features)))
                axes[i].set_yticklabels(top_features['feature'])
                axes[i].set_xlabel('Importance')
                axes[i].set_title(f'{horizon}-day Ahead')
                axes[i].invert_yaxis()

        if len(self.horizons) == 5:
            axes[5].set_visible(False)

        plt.tight_layout()
        plt.show()

    def run_complete_pipeline(self, file_path):
        """Run the complete multi-horizon pipeline - FIXED VERSION WITH NO NEGATIVE PREDICTIONS!"""
        print("Starting Multi-Horizon Daily Usage Prediction Pipeline...")
        print("=" * 70)

        df = self.load_data(file_path)
        if df is None:
            return

        train_data, val_data = self.create_train_val_split(df)

        print("\n🔧 Preparing features for training data...")
        train_data = self.prepare_features_for_split(train_data, is_train=True)

        print("\n🔧 Preparing features for validation data...")
        val_data = self.prepare_features_for_split(val_data, is_train=False)

        self.set_feature_columns(train_data)

        train_data, val_data = self.clean_data_for_training(train_data, val_data)

        if len(train_data) == 0 or len(val_data) == 0:
            print("Error: No data available for training or validation!")
            return

        self.train_all_models(train_data)

        all_predictions, all_actuals = self.evaluate_all_models(train_data, val_data)

        self.plot_horizon_comparison()
        self.plot_predictions_by_horizon(all_predictions, all_actuals, val_data)

        for horizon in [1, 3, 7, 14, 30]:
            best_model = min(
                self.results[horizon].keys(),
                key=lambda m: self.results[horizon][m]['sMAPE']
            )

            self.plot_daily_actual_vs_predicted(
                all_predictions[horizon][best_model],
                all_actuals[horizon],
                val_data,
                horizon
            )

        self.print_comprehensive_summary()
        self.get_feature_importance_by_horizon()

        print("\n🎉 Multi-horizon pipeline completed successfully")
        print("✅ All negative predictions have been properly punished and clipped to zero!")
        return self.results, all_predictions, all_actuals


if __name__ == "__main__":
    pipeline = MultiHorizonDailyUsagePredictionPipeline()
    results, predictions, actuals = pipeline.run_complete_pipeline(
        './data/dev/kmeans/high_consumers.csv')