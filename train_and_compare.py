"""
Train Neural ODE models on pre and post datasets and compare results
"""

import numpy as np
import torch
import pandas as pd
import matplotlib.pyplot as plt
from models.neural_ode import (
    ODEFunc, NeuralODE, load_data, prepare_training_data,
    train_neural_ode, forecast
)
import os
from datetime import datetime

def load_cas_data(csv_path):
    """Load CAS data with 'time' column instead of 'time-axis'"""
    df = pd.read_csv(csv_path, index_col=0)
    print(f"\nLoaded data from {csv_path}")
    print(f"Shape: {df.shape}")
    print(f"Time range: [{df['time'].min():.4f}, {df['time'].max():.4f}]")

    time_axis = df['time'].values
    data = df.drop('time', axis=1).values
    sample_columns = df.drop('time', axis=1).columns.tolist()

    print(f"Number of samples: {data.shape[1]}")
    print(f"Number of time points: {data.shape[0]}")

    return time_axis, data, sample_columns

def train_model(data_path, output_dir, model_name, n_epochs=1000, lr=0.0005):
    """Train a Neural ODE model on given dataset"""
    os.makedirs(output_dir, exist_ok=True)

    # Set random seeds
    np.random.seed(42)
    torch.manual_seed(42)

    device = torch.device('cpu')

    # Load data
    print(f"\n{'='*60}")
    print(f"Training {model_name}")
    print(f"{'='*60}")
    time_axis, data, sample_columns = load_cas_data(data_path)

    # Prepare training data
    train_time, train_data, val_time, val_data = prepare_training_data(
        time_axis, data, train_fraction=0.7
    )

    # Create model
    ode_func = ODEFunc(hidden_dim=128, num_layers=4).to(device)
    model = NeuralODE(ode_func).to(device)

    # Train
    print(f"\nTraining for {n_epochs} epochs...")
    losses, time_min, time_max, data_mean, data_std = train_neural_ode(
        model, train_time, train_data, n_epochs=n_epochs, lr=lr,
        batch_size=20, device=device
    )

    # Calculate MAE on validation set
    mae_values = []
    for i in range(val_data.shape[1]):
        y0 = train_data[-1:, i:i+1]
        pred = forecast(model, y0, val_time, time_min, time_max, data_mean, data_std, device)
        mae = np.mean(np.abs(pred.squeeze() - val_data[:, i]))
        mae_values.append(mae)

    avg_mae = np.mean(mae_values)
    print(f"\nValidation MAE: {avg_mae:.6f}")

    # Save model
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    model_path = os.path.join(output_dir, f'model_{timestamp}.pt')
    torch.save({
        'model_state_dict': model.state_dict(),
        'time_min': time_min,
        'time_max': time_max,
        'data_mean': data_mean,
        'data_std': data_std,
        'losses': losses,
        'mae': avg_mae,
    }, model_path)

    print(f"Model saved to: {model_path}")

    return {
        'model': model,
        'losses': losses,
        'time_min': time_min,
        'time_max': time_max,
        'data_mean': data_mean,
        'data_std': data_std,
        'mae': avg_mae,
        'train_time': train_time,
        'train_data': train_data,
        'val_time': val_time,
        'val_data': val_data,
        'model_path': model_path
    }

def compare_models(pre_results, post_results, output_path='model_comparison.png'):
    """Plot trajectories and compare MAE"""
    device = torch.device('cpu')

    fig, axes = plt.subplots(2, 5, figsize=(20, 8))
    fig.suptitle('Neural ODE Model Comparison: Pre vs Post', fontsize=16, fontweight='bold')

    # Plot pre model trajectories (top row)
    for i in range(5):
        ax = axes[0, i]
        # Training data
        ax.plot(pre_results['train_time'], pre_results['train_data'][:, i],
                'o', markersize=3, alpha=0.6, label='Train data')
        # Validation data
        ax.plot(pre_results['val_time'], pre_results['val_data'][:, i],
                's', markersize=3, alpha=0.6, label='Val data')
        # Prediction
        y0 = pre_results['train_data'][-1:, i:i+1]
        pred = forecast(pre_results['model'], y0, pre_results['val_time'],
                       pre_results['time_min'], pre_results['time_max'],
                       pre_results['data_mean'], pre_results['data_std'], device)
        ax.plot(pre_results['val_time'], pred.squeeze(), '-', linewidth=2, label='Prediction')

        ax.set_title(f'PRE - Sample {i+1}')
        ax.set_xlabel('Time')
        ax.set_ylabel('Value')
        ax.legend(fontsize=8)
        ax.grid(True, alpha=0.3)

    # Plot post model trajectories (bottom row)
    for i in range(5):
        ax = axes[1, i]
        # Training data
        ax.plot(post_results['train_time'], post_results['train_data'][:, i],
                'o', markersize=3, alpha=0.6, label='Train data')
        # Validation data
        ax.plot(post_results['val_time'], post_results['val_data'][:, i],
                's', markersize=3, alpha=0.6, label='Val data')
        # Prediction
        y0 = post_results['train_data'][-1:, i:i+1]
        pred = forecast(post_results['model'], y0, post_results['val_time'],
                       post_results['time_min'], post_results['time_max'],
                       post_results['data_mean'], post_results['data_std'], device)
        ax.plot(post_results['val_time'], pred.squeeze(), '-', linewidth=2, label='Prediction')

        ax.set_title(f'POST - Sample {i+1}')
        ax.set_xlabel('Time')
        ax.set_ylabel('Value')
        ax.legend(fontsize=8)
        ax.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    print(f"\nComparison plot saved to: {output_path}")
    plt.close()

    # Print MAE comparison
    print(f"\n{'='*60}")
    print("MAE COMPARISON")
    print(f"{'='*60}")
    print(f"PRE model MAE:  {pre_results['mae']:.6f}")
    print(f"POST model MAE: {post_results['mae']:.6f}")
    print(f"{'='*60}")

if __name__ == "__main__":
    # Train pre model
    pre_results = train_model(
        data_path='data/processed/pre_CAS.csv',
        output_dir='results/pre_model',
        model_name='PRE Model',
        n_epochs=500,
        lr=0.001
    )

    # Train post model
    post_results = train_model(
        data_path='data/processed/post_CAS.csv',
        output_dir='results/post_model',
        model_name='POST Model',
        n_epochs=500,
        lr=0.001
    )

    # Compare models
    compare_models(pre_results, post_results, output_path='results/model_comparison.png')

    print("\n✅ Training and comparison complete!")
