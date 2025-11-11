import time

import holidays
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import pandas as pd
from sklearn.metrics import mean_squared_error, mean_absolute_error
from sklearn.preprocessing import StandardScaler, RobustScaler
import warnings
from typing import Dict, List, Tuple, Optional

warnings.filterwarnings('ignore')

# Import with proper Lightning version handling
try:
    import lightning as L
    from lightning.pytorch import Trainer
    from lightning.pytorch.callbacks import EarlyStopping, ModelCheckpoint

    LIGHTNING_V2 = True
except ImportError:
    import pytorch_lightning as pl
    from pytorch_lightning import Trainer
    from pytorch_lightning.callbacks import EarlyStopping, ModelCheckpoint

    LIGHTNING_V2 = False

from pytorch_forecasting import TemporalFusionTransformer, TimeSeriesDataSet
from pytorch_forecasting.data import GroupNormalizer, MultiNormalizer
from pytorch_forecasting.metrics import MAE, MAPE, RMSE, QuantileLoss


class ImprovedEnergyDataset:
    """Enhanced dataset preparation with better feature engineering for energy consumption"""

    def __init__(self, csv_file: str):
        print(f"Loading dataset from {csv_file}...")
        start_time = time.time()

        self.df = pd.read_csv(csv_file, parse_dates=['reading_date'])
        load_time = time.time() - start_time
        print(f"Dataset loaded in {load_time:.2f} seconds")

        print(f"Dataset shape: {self.df.shape}")
        print(f"Columns: {list(self.df.columns)}")

        # Verify required columns exist
        self._verify_required_columns()

        # Add any missing features if needed
        self._add_missing_features()

    def _verify_required_columns(self):
        """Verify that required columns exist in the dataset"""
        required_cols = ['reading_date', 'consumer_id', 'actual_consumption']
        missing_cols = [col for col in required_cols if col not in self.df.columns]

        if missing_cols:
            raise ValueError(f"Missing required columns: {missing_cols}")

        # Check if time_idx and consumer_id_str exist (they should from your data)
        if 'time_idx' not in self.df.columns:
            print("Warning: time_idx not found, will create it")
        if 'consumer_id_str' not in self.df.columns:
            print("Warning: consumer_id_str not found, will create it")

    def _add_missing_features(self):
        """Add any missing features that are expected by the model"""

        # Create consumer_id_str if missing OR fix existing one
        if 'consumer_id_str' not in self.df.columns:
            self.df['consumer_id_str'] = self.df['consumer_id'].astype(str)
        else:
            # Ensure it's properly formatted as string
            self.df['consumer_id_str'] = self.df['consumer_id_str'].astype(str)

        # Ensure consumer_id_str is categorical string (add prefix if needed)
        self.df['consumer_id_str'] = 'consumer_' + self.df['consumer_id_str'].astype(str)

        # Fix all categorical columns to be proper strings
        categorical_columns = [
            'month', 'dayofweek', 'quarter', 'day_of_month', 'week_of_year',
            'is_weekend', 'is_monday', 'is_friday', 'is_month_start', 'is_month_end',
            'is_winter', 'is_summer', 'is_spring', 'is_autumn'
        ]

        for col in categorical_columns:
            if col in self.df.columns:
                # Convert to string and add prefix to make it clearly categorical
                if col.startswith('is_'):
                    # For boolean flags, use meaningful labels
                    self.df[col] = self.df[col].astype(str).map({'0': 'no', '1': 'yes'})
                else:
                    # For other categories, add descriptive prefix
                    prefix_map = {
                        'month': 'month_',
                        'dayofweek': 'dow_',
                        'quarter': 'quarter_',
                        'day_of_month': 'day_',
                        'week_of_year': 'week_'
                    }
                    prefix = prefix_map.get(col, f'{col}_')
                    self.df[col] = prefix + self.df[col].astype(str)

        # Create time_idx if missing
        if 'time_idx' not in self.df.columns:
            print("Creating time_idx...")
            self.df = self.df.sort_values(['consumer_id', 'reading_date']).reset_index(drop=True)
            consumer_time_idx = []
            for consumer_id in self.df['consumer_id'].unique():
                consumer_data = self.df[self.df['consumer_id'] == consumer_id]
                consumer_time_idx.extend(range(len(consumer_data)))
            self.df['time_idx'] = consumer_time_idx


import pandas as pd
from typing import Tuple
from pytorch_forecasting import TimeSeriesDataSet, GroupNormalizer

import pandas as pd
from typing import Tuple
from pytorch_forecasting import TimeSeriesDataSet, GroupNormalizer

def create_enhanced_tft_dataset(
    df: pd.DataFrame,
    target: str,
    max_encoder_length: int = 7,
    max_prediction_length: int = 1,
    train_ratio: float = 0.8,
    max_samples: int = 100000
) -> Tuple[TimeSeriesDataSet, TimeSeriesDataSet]:
    """Create enhanced TFT dataset with NaN handling for categorical features."""

    print(f"Creating TFT dataset for {target}...")
    print(f"Encoder length: {max_encoder_length}, Prediction length: {max_prediction_length}")

    # Step 1: Drop rows with NaN or invalid values in critical columns
    critical_columns = [target, 'actual_consumption']
    valid_mask = (
        df[target].notna() &
        df['actual_consumption'].notna() &
        (df[target] > 0) &
        (df['actual_consumption'] > 0)
    )
    valid_df = df[valid_mask].copy()
    print(f"Valid samples after critical column filtering: {len(valid_df):,} ({len(valid_df) / len(df) * 100:.1f}%)")

    # Sort and prepare data
    valid_df = valid_df.sort_values(['consumer_id', 'reading_date']).reset_index(drop=True)
    valid_df['consumer_id_str'] = 'consumer_' + valid_df['consumer_id'].astype(str)

    # Step 2: Handle categorical columns with NaN filling
    categorical_columns = [
        'month', 'dayofweek', 'quarter', 'day_of_month', 'week_of_year',
        'is_weekend', 'is_monday', 'is_friday', 'is_month_start', 'is_month_end',
        'is_winter', 'is_summer', 'is_spring', 'is_autumn'
    ]
    for col in categorical_columns:
        if col in valid_df.columns:
            if col.startswith('is_'):
                # Fill NaN with 'unknown' for binary flags and map
                valid_df[col] = valid_df[col].fillna('unknown').astype(str)
                valid_df[col] = valid_df[col].map({'0': 'no', '1': 'yes', 'unknown': 'unknown'})
            else:
                # Fill NaN with 'missing' for other categoricals and add prefix
                valid_df[col] = valid_df[col].fillna('missing').astype(str)
                prefix_map = {
                    'month': 'month_', 'dayofweek': 'dow_', 'quarter': 'quarter_',
                    'day_of_month': 'day_', 'week_of_year': 'week_'
                }
                prefix = prefix_map.get(col, f'{col}_')
                valid_df[col] = prefix + valid_df[col]
    print(f"After handling categorical features: {len(valid_df):,} samples")

    # Create time_idx per consumer
    consumer_time_idx = []
    for consumer_id in valid_df['consumer_id'].unique():
        consumer_data = valid_df[valid_df['consumer_id'] == consumer_id]
        consumer_time_idx.extend(range(len(consumer_data)))
    valid_df['time_idx'] = consumer_time_idx

    # Define feature columns
    time_varying_known_categoricals = [f for f in categorical_columns if f in valid_df.columns]
    potential_reals = ['month_sin', 'month_cos', 'dayofweek_sin', 'dayofweek_cos']
    temp_features = ['avg_temp', 'temp_squared', 'heating_degree_days', 'cooling_degree_days']
    time_varying_known_reals = [f for f in potential_reals + temp_features if f in valid_df.columns]
    lag_features = [col for col in valid_df.columns if col.startswith('lag_')]
    rolling_features = [col for col in valid_df.columns if col.startswith('rolling_')]
    pattern_features = [col for col in valid_df.columns if col.startswith(('consumption_vs_', 'trend_', 'dow_'))]
    time_varying_unknown_reals = lag_features + rolling_features + pattern_features

    # Step 3: Impute NaN in numerical feature columns
    for col in time_varying_known_reals + time_varying_unknown_reals:
        if valid_df[col].isna().sum() > 0:
            valid_df[col] = valid_df[col].fillna(valid_df[col].median())
            print(f"Imputed NaN in {col} with median")

    # Step 4: Validate dataset size
    if len(valid_df) < 1000:
        raise ValueError(f"Insufficient data after processing: {len(valid_df)} samples")

    # Sample data if too large
    if len(valid_df) > max_samples:
        print(f"Sampling {max_samples:,} samples for memory efficiency...")
        consumers = valid_df['consumer_id'].unique()
        samples_per_consumer = max(1, max_samples // len(consumers))
        sampled_dfs = []
        for consumer_id in consumers:
            consumer_data = valid_df[valid_df['consumer_id'] == consumer_id]
            sampled_dfs.append(consumer_data.sample(
                n=min(samples_per_consumer, len(consumer_data)),
                random_state=42
            ) if len(consumer_data) > samples_per_consumer else consumer_data)
        valid_df = pd.concat(sampled_dfs, ignore_index=True)
        print(f"Sampled dataset size: {len(valid_df):,}")

    # Split into train and validation
    train_cutoff = int(len(valid_df) * train_ratio)
    train_df = valid_df[:train_cutoff].copy()
    valid_df = valid_df[train_cutoff:].copy()

    # Filter validation to include only consumers in training
    train_consumers = set(train_df['consumer_id_str'].unique())
    valid_df = valid_df[valid_df['consumer_id_str'].isin(train_consumers)]
    print(f"After filtering validation consumers: {len(valid_df):,} samples")

    if len(valid_df) == 0:
        raise ValueError("No validation data left after filtering")

    # Create TimeSeriesDataSet
    training = TimeSeriesDataSet(
        train_df,
        time_idx='time_idx',
        target=target,
        group_ids=['consumer_id_str'],
        max_encoder_length=max_encoder_length,
        max_prediction_length=max_prediction_length,
        static_categoricals=['consumer_id_str'],
        time_varying_known_categoricals=time_varying_known_categoricals,
        time_varying_known_reals=time_varying_known_reals,
        time_varying_unknown_reals=time_varying_unknown_reals,
        target_normalizer=GroupNormalizer(groups=['consumer_id_str'], transformation='softplus', center=True),
        add_relative_time_idx=True,
        add_target_scales=True,
        add_encoder_length=True,
        allow_missing_timesteps=True,
        predict_mode=True
    )

    validation = TimeSeriesDataSet.from_dataset(
        training,
        valid_df,
        predict=True,
        stop_randomization=True
    )

    print(f"Training dataset: {len(training)} samples")
    print(f"Validation dataset: {len(validation)} samples")

    return training, validation

def train_enhanced_tft_model(
        training_dataset: TimeSeriesDataSet,
        validation_dataset: TimeSeriesDataSet,
        target: str,
        max_epochs: int = 50,
        batch_size: int = 64,
        learning_rate: float = 0.01
) -> Tuple[TemporalFusionTransformer, object, object]:
    """Train enhanced TFT model with optimized parameters for energy consumption"""

    print(f"\n=== Training Enhanced TFT for {target} ===")

    # Create enhanced model with optimized parameters
    model = TemporalFusionTransformer.from_dataset(
        training_dataset,
        # Learning parameters
        learning_rate=learning_rate,
        weight_decay=1e-2,

        # Architecture parameters - optimized for energy consumption
        hidden_size=64,
        lstm_layers=2,
        attention_head_size=4,
        dropout=0.2,
        hidden_continuous_size=32,

        # Loss function - using multiple metrics
        loss=QuantileLoss(quantiles=[0.1, 0.5, 0.9]),

        # Reduce overfitting
        reduce_on_plateau_patience=3,

        # Logging
        log_interval=10,
        log_val_interval=1,
    )

    # Create data loaders with optimal batch size
    train_dataloader = training_dataset.to_dataloader(
        train=True,
        batch_size=batch_size,
        num_workers=0,
        drop_last=True
    )

    val_dataloader = validation_dataset.to_dataloader(
        train=False,
        batch_size=batch_size * 2,
        num_workers=0,
        drop_last=False
    )

    # Enhanced callbacks
    early_stop_callback = EarlyStopping(
        monitor="val_loss",
        min_delta=0.001,
        patience=7,
        verbose=True,
        mode="min"
    )

    checkpoint_callback = ModelCheckpoint(
        monitor="val_loss",
        mode="min",
        save_top_k=1,
        verbose=True
    )

    # Create trainer with optimal settings
    trainer = Trainer(
        max_epochs=max_epochs,
        accelerator="cpu",
        devices=1,
        gradient_clip_val=1.0,
        callbacks=[early_stop_callback, checkpoint_callback],
        enable_checkpointing=True,
        enable_progress_bar=True,
        log_every_n_steps=10,
    )

    print(f"Starting training with {len(train_dataloader)} training batches...")
    print(f"Validation batches: {len(val_dataloader)}")

    # Train the model
    start_time = time.time()
    trainer.fit(
        model,
        train_dataloaders=train_dataloader,
        val_dataloaders=val_dataloader
    )

    training_time = time.time() - start_time
    print(f"Training completed in {training_time:.2f} seconds ({training_time / 60:.2f} minutes)")

    return model, trainer, val_dataloader


def evaluate_enhanced_model(
        model: TemporalFusionTransformer,
        trainer: Trainer,
        val_dataloader: object,
        target: str
) -> Dict[str, float]:
    """Enhanced evaluation with comprehensive energy-specific metrics, including sMAPE and MASE"""

    print(f"Evaluating enhanced model for {target}...")

    try:
        # 1) Get predictions
        raw_preds = trainer.predict(model, val_dataloader)
        if not raw_preds:
            print("No predictions generated")
            return {m: float('inf') for m in (
                'MSE', 'RMSE', 'MAE', 'MAPE', 'sMAPE', 'MASE',
                'RMSE_pct_mean', 'Directional_Accuracy', 'Within_10pct', 'Within_20pct',
                'Mean_Actual', 'Valid_Samples'
            )}

        # 2) Extract actuals
        actuals_list = []
        for batch in val_dataloader:
            try:
                x, y = batch
                # if y is tuple/list, first element is the target series
                actuals_list.append(y[0] if isinstance(y, (tuple, list)) else y)
            except Exception:
                continue
        if not actuals_list:
            print("No actuals extracted")
            return {m: float('inf') for m in (
                'MSE', 'RMSE', 'MAE', 'MAPE', 'sMAPE', 'MASE',
                'RMSE_pct_mean', 'Directional_Accuracy', 'Within_10pct', 'Within_20pct',
                'Mean_Actual', 'Valid_Samples'
            )}

        # 3) Flatten to numpy
        actuals = torch.cat(actuals_list).detach().cpu().numpy().flatten()

        # 4) Handle TFT quantile output: pick median or average
        if isinstance(raw_preds[0], dict):
            # if dict with 'prediction' or quantile keys
            preds = np.concatenate([
                p.get('prediction',
                      p.get('0.5',
                            list(p.values())[0]))
                for p in raw_preds
            ])
        else:
            # tensor or array of shape [batch, pred_len]
            preds = torch.cat([
                p.detach().cpu() if hasattr(p, 'detach') else torch.tensor(p)
                for p in raw_preds
            ]).numpy()
        # if multi-dim, reduce along last axis
        if preds.ndim > 1:
            # if 3-quantiles
            if preds.shape[-1] == 3:
                preds = preds[..., 1]
            else:
                preds = preds.mean(axis=-1)
        preds = preds.flatten()

        # 5) Align lengths and filter finite & positive
        n = min(len(actuals), len(preds))
        actuals = actuals[:n]
        preds = preds[:n]
        mask = np.isfinite(actuals) & np.isfinite(preds) & (actuals > 0)
        actuals = actuals[mask]
        preds = preds[mask]

        if len(actuals) == 0:
            print("No valid data points")
            return {m: float('inf') for m in (
                'MSE', 'RMSE', 'MAE', 'MAPE', 'sMAPE', 'MASE',
                'RMSE_pct_mean', 'Directional_Accuracy', 'Within_10pct', 'Within_20pct',
                'Mean_Actual', 'Valid_Samples'
            )}

        # 6) Core errors
        mse = mean_squared_error(actuals, preds)
        rmse = np.sqrt(mse)
        mae = mean_absolute_error(actuals, preds)

        # 7) MAPE (with small‐value safeguard)
        epsilon = np.maximum(np.abs(actuals), np.median(actuals) * 0.01)
        mape = np.mean(np.abs((actuals - preds) / epsilon)) * 100

        # 8) sMAPE
        # avoid zero denominator
        denom = np.maximum(np.abs(actuals) + np.abs(preds), 1e-8)
        smape = (2.0 * np.abs(preds - actuals) / denom).mean() * 100

        # 9) MASE: mean(|e_t|) / mean(|y_t - y_{t-1}|)
        # naive one-step errors
        if len(actuals) > 1:
            naive_err = np.abs(np.diff(actuals))
            if naive_err.size > 0:
                mae_naive = naive_err.mean()
                mase = mae / mae_naive if mae_naive > 0 else np.nan
            else:
                mase = np.nan
        else:
            mase = np.nan

        # 10) Additional metrics
        mean_actual = actuals.mean()
        rmse_pct_mean = (rmse / mean_actual) * 100 if mean_actual != 0 else np.nan

        # directional accuracy
        if len(actuals) > 1:
            dir_acc = (np.sign(np.diff(actuals)) == np.sign(np.diff(preds))).mean() * 100
        else:
            dir_acc = 50.0

        within_10 = (np.abs(actuals - preds) <= 0.1 * actuals).mean() * 100
        within_20 = (np.abs(actuals - preds) <= 0.2 * actuals).mean() * 100

        # 11) Assemble
        metrics = {
            'MSE': mse,
            'RMSE': rmse,
            'MAE': mae,
            'MAPE': mape,
            'sMAPE': smape,
            'MASE': mase,
            'RMSE_pct_mean': rmse_pct_mean,
            'Directional_Accuracy': dir_acc,
            'Within_10pct': within_10,
            'Within_20pct': within_20,
            'Mean_Actual': mean_actual,
            'Valid_Samples': len(actuals)
        }
        return metrics

    except Exception as e:
        print(f"Evaluation error: {e}")
        import traceback
        traceback.print_exc()
        return {m: float('inf') for m in (
            'MSE', 'RMSE', 'MAE', 'MAPE', 'sMAPE', 'MASE',
            'RMSE_pct_mean', 'Directional_Accuracy', 'Within_10pct', 'Within_20pct',
            'Mean_Actual', 'Valid_Samples'
        )}


def main():
    """Main execution function"""
    print("=" * 80)
    print("ENHANCED TFT TRAINING FOR ENERGY CONSUMPTION FORECASTING")
    print("=" * 80)

    # Load and prepare data
    dataset = ImprovedEnergyDataset("./super_data.csv")
    df = dataset.df

    # Define targets - only use ones that exist in your data
    all_possible_targets = ['target_1d', 'target_3d', 'target_7d',
                            'target_30d']  # Removed target_2d, target_14d
    targets = [t for t in all_possible_targets if t in df.columns and not df[t].isna().all()]

    if not targets:
        print("❌ No target columns found in dataset!")
        print(f"Available columns: {list(df.columns)}")
        return

    print(f"Found {len(targets)} target columns: {targets}")

    results = {}
    models = {}

    # Training parameters - optimized for your hardware
    training_params = {
        'max_epochs': 20,
        'batch_size': 16,
        'learning_rate': 0.01,
        'max_encoder_length': 7,
        'max_prediction_length': 1
    }

    print(f"\nTraining Parameters:")
    for param, value in training_params.items():
        print(f"  {param}: {value}")

    print(f"\nTargets to train: {targets}")
    print("=" * 50)

    for target_idx, target in enumerate(targets):
        if target not in df.columns:
            print(f"❌ Skipping {target} - not found in dataset")
            continue

        print(f"\n🚀 Training {target_idx + 1}/{len(targets)}: {target}")
        print("-" * 40)

        try:
            # Create dataset
            print("Creating enhanced TFT dataset...")
            print(f"Dataset shape before processing: {df.shape}")
            print(f"Target {target} - null values: {df[target].isna().sum():,}")
            print(f"Unique consumers: {df['consumer_id'].nunique():,}")

            training_dataset, validation_dataset = create_enhanced_tft_dataset(
                df, target,
                max_encoder_length=training_params['max_encoder_length'],
                max_prediction_length=training_params['max_prediction_length']
            )

            # Train model
            print("Training enhanced TFT model...")
            model, trainer, val_dataloader = train_enhanced_tft_model(
                training_dataset, validation_dataset, target,
                max_epochs=training_params['max_epochs'],
                batch_size=training_params['batch_size'],
                learning_rate=training_params['learning_rate']
            )

            models[target] = model

            # Evaluate model
            print("Evaluating model performance...")
            metrics = evaluate_enhanced_model(model, trainer, val_dataloader, target)
            results[target] = metrics

            # Print results
            print(f"\n✅ {target.upper()} RESULTS:")
            print(
                f"  RMSE: {metrics['RMSE']:,.0f} Wh ({metrics.get('RMSE_pct_mean', 0):.1f}% of mean)")
            print(f"  MAE:  {metrics['MAE']:,.0f} Wh")
            print(f"  MAPE: {metrics['MAPE']:.1f}%")
            if 'sMAPE' in metrics and not np.isnan(metrics['sMAPE']):
                print(f"  sMAPE: {metrics['sMAPE']:.1f}%")
            if 'MASE' in metrics and not np.isnan(metrics['MASE']):
                print(f"  MASE: {metrics['MASE']:.2f}")
            if 'Directional_Accuracy' in metrics:
                print(f"  Directional Accuracy: {metrics['Directional_Accuracy']:.1f}%")
                print(f"  Within 10% tolerance: {metrics['Within_10pct']:.1f}%")
                print(f"  Within 20% tolerance: {metrics['Within_20pct']:.1f}%")
            print(f"  Valid samples: {metrics.get('Valid_Samples', 0):,}")

        except Exception as e:
            print(f"❌ Error with {target}: {str(e)}")
            import traceback
            traceback.print_exc()
            continue

    # Final summary
    print("\n" + "=" * 80)
    print("🎯 ENHANCED TFT RESULTS SUMMARY")
    print("=" * 80)

    if results:
        successful_models = {k: v for k, v in results.items() if v['MAPE'] < 500}

        if successful_models:
            print(f"\n✅ Successfully trained {len(successful_models)} enhanced TFT models:")

            for target, metrics in successful_models.items():
                print(f"\n{target.upper()}:")
                print(f"  RMSE: {metrics['RMSE']:,.0f} Wh")
                print(f"  MAE:  {metrics['MAE']:,.0f} Wh")
                print(f"  MAPE: {metrics['MAPE']:.1f}%")

            avg_mape = sum(m['MAPE'] for m in successful_models.values()) / len(successful_models)
            avg_rmse = sum(m['RMSE'] for m in successful_models.values()) / len(successful_models)

            print(f"\n📊 AVERAGE PERFORMANCE:")
            print(f"  Average MAPE: {avg_mape:.1f}%")
            print(f"  Average RMSE: {avg_rmse:,.0f} Wh")

            # Performance interpretation
            print(f"\n📈 PERFORMANCE INTERPRETATION:")
            if avg_mape <= 30:
                print("🎉 EXCELLENT: MAPE ≤ 30% - Outstanding for energy forecasting!")
            elif avg_mape <= 50:
                print("✅ GOOD: MAPE ≤ 50% - Good performance for energy forecasting")
            elif avg_mape <= 80:
                print("👍 ACCEPTABLE: MAPE ≤ 80% - Reasonable for complex energy patterns")
            else:
                print("⚠️  NEEDS IMPROVEMENT: MAPE > 80% - Consider more data/features")

        else:
            print("❌ No models trained successfully with reasonable MAPE")
    else:
        print("❌ No models trained successfully")

    print(f"\n🏁 Enhanced TFT training completed!")
    print("=" * 80)


if __name__ == "__main__":
    main()