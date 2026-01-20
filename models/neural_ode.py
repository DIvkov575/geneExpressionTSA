"""
Neural ODE for Time Series Forecasting

This script trains a Neural ODE to model the dynamics in CRE.csv,
where each column represents an independent sample from the same
underlying data generating process.
"""

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import matplotlib.pyplot as plt
from datetime import datetime
import os

# Check if torchdiffeq is available, otherwise provide installation instructions
try:
    from torchdiffeq import odeint
except ImportError:
    print("torchdiffeq not found. Installing...")
    import subprocess
    subprocess.check_call(["pip", "install", "torchdiffeq"])
    from torchdiffeq import odeint


class ODEFunc(nn.Module):
    """
    The neural network that defines the ODE dynamics: dx/dt = f(x, t)
    Now includes TIME as an input to capture non-autonomous dynamics
    """
    def __init__(self, hidden_dim=128, num_layers=4):
        super(ODEFunc, self).__init__()

        # Build a deeper network that takes BOTH state and time
        layers = []

        # Input: [state, time] concatenated -> 2 dimensions
        layers.append(nn.Linear(2, hidden_dim))
        layers.append(nn.Tanh())

        # Hidden layers with residual-like connections
        for _ in range(num_layers - 1):
            layers.append(nn.Linear(hidden_dim, hidden_dim))
            layers.append(nn.Tanh())

        # Output layer
        layers.append(nn.Linear(hidden_dim, 1))

        self.net = nn.Sequential(*layers)

        # Better initialization
        for m in self.net.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_normal_(m.weight)
                nn.init.constant_(m.bias, val=0)

    def forward(self, t, y):
        """
        Compute dy/dt given current state y and time t

        Args:
            t: current time (scalar or tensor)
            y: current state (batch_size, 1)

        Returns:
            dy/dt (batch_size, 1)
        """
        # Make sure t is the right shape
        if not torch.is_tensor(t):
            t = torch.tensor(t).float().to(y.device)

        # Expand t to match batch size
        t_vec = t.expand(y.shape[0], 1)

        # Concatenate state and time
        ty = torch.cat([y, t_vec], dim=1)  # Shape: (batch_size, 2)

        return self.net(ty)


class NeuralODE(nn.Module):
    """
    Neural ODE model wrapper
    """
    def __init__(self, ode_func):
        super(NeuralODE, self).__init__()
        self.ode_func = ode_func

    def forward(self, y0, t):
        """
        Solve ODE from initial condition y0 over time points t

        Args:
            y0: initial condition (batch_size, 1)
            t: time points to evaluate at (num_times,)

        Returns:
            solution trajectory (num_times, batch_size, 1)
        """
        return odeint(self.ode_func, y0, t, method='dopri5')


def load_data(filepath):
    """Load and preprocess the CRE.csv data"""
    df = pd.read_csv(filepath)

    # Extract time axis
    time_axis = df['time-axis'].values

    # Extract all sample columns (columns 1-40)
    sample_columns = [col for col in df.columns if col != 'time-axis']
    data = df[sample_columns].values  # Shape: (n_times, n_samples)

    print(f"Loaded data shape: {data.shape}")
    print(f"Time range: [{time_axis.min():.4f}, {time_axis.max():.4f}]")
    print(f"Data range: [{data.min():.4f}, {data.max():.4f}]")

    return time_axis, data, sample_columns


def prepare_training_data(time_axis, data, train_fraction=0.7):
    """
    Prepare data for training

    Args:
        time_axis: time values
        data: data matrix (n_times, n_samples)
        train_fraction: fraction of time series to use for training

    Returns:
        Training and validation splits
    """
    n_times = len(time_axis)
    split_idx = int(n_times * train_fraction)

    # Split time and data
    train_time = time_axis[:split_idx]
    train_data = data[:split_idx, :]

    val_time = time_axis[split_idx:]
    val_data = data[split_idx:, :]

    return train_time, train_data, val_time, val_data


def train_neural_ode(model, train_time, train_data, n_epochs=1000, lr=0.0005,
                     batch_size=20, device='cpu'):
    """
    Train the Neural ODE model

    Args:
        model: NeuralODE model
        train_time: training time points
        train_data: training data (n_times, n_samples)
        n_epochs: number of training epochs
        lr: learning rate
        batch_size: number of trajectories to sample per batch
        device: cpu or cuda
    """
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-5)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode='min', factor=0.5, patience=100, min_lr=1e-6
    )

    n_times, n_samples = train_data.shape

    # Normalize time to [0, 1] for better numerical stability
    time_min, time_max = train_time.min(), train_time.max()
    train_time_norm = (train_time - time_min) / (time_max - time_min)

    # Normalize data for better training
    data_mean = train_data.mean()
    data_std = train_data.std()
    train_data_norm = (train_data - data_mean) / data_std

    # Convert to tensors
    train_time_tensor = torch.FloatTensor(train_time_norm).to(device)
    train_data_tensor = torch.FloatTensor(train_data_norm).to(device)

    losses = []
    best_loss = float('inf')

    print(f"\nTraining Neural ODE for {n_epochs} epochs...")
    print(f"Training on {n_samples} trajectories with {n_times} time points each")
    print(f"Initial learning rate: {lr}")
    print(f"Data normalized: mean={data_mean:.4f}, std={data_std:.4f}")

    for epoch in range(n_epochs):
        model.train()
        epoch_loss = 0.0
        n_batches = 0

        # Train on all samples (shuffled)
        indices = np.random.permutation(n_samples)

        for i in range(0, n_samples, batch_size):
            batch_indices = indices[i:i+batch_size]

            optimizer.zero_grad()

            batch_loss = 0.0
            for idx in batch_indices:
                # Get trajectory
                trajectory = train_data_tensor[:, idx:idx+1]  # (n_times, 1)

                # Initial condition
                y0 = trajectory[0:1, :]  # (1, 1)

                # Predict full trajectory
                pred_trajectory = model(y0, train_time_tensor)  # (n_times, 1, 1)
                pred_trajectory = pred_trajectory.squeeze(1)  # (n_times, 1)

                # Compute loss
                loss = torch.mean((pred_trajectory - trajectory) ** 2)
                batch_loss += loss

            batch_loss = batch_loss / len(batch_indices)
            batch_loss.backward()

            # Gradient clipping for stability
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)

            optimizer.step()

            epoch_loss += batch_loss.item()
            n_batches += 1

        epoch_loss /= n_batches
        losses.append(epoch_loss)

        # Update learning rate
        scheduler.step(epoch_loss)

        # Track best model
        if epoch_loss < best_loss:
            best_loss = epoch_loss

        if (epoch + 1) % 50 == 0:
            current_lr = optimizer.param_groups[0]['lr']
            print(f"Epoch [{epoch+1}/{n_epochs}], Loss: {epoch_loss:.6f}, Best: {best_loss:.6f}, LR: {current_lr:.2e}")

    print("Training completed!")
    print(f"Final loss: {losses[-1]:.6f}, Best loss: {best_loss:.6f}")

    return losses, time_min, time_max, data_mean, data_std


def forecast(model, y0, forecast_time, time_min, time_max, data_mean, data_std, device='cpu'):
    """
    Generate forecasts using the trained Neural ODE

    Args:
        model: trained NeuralODE model
        y0: initial condition (in original scale)
        forecast_time: time points to forecast at
        time_min, time_max: time normalization parameters
        data_mean, data_std: data normalization parameters
        device: cpu or cuda
    """
    model.eval()

    # Normalize forecast time
    forecast_time_norm = (forecast_time - time_min) / (time_max - time_min)
    forecast_time_tensor = torch.FloatTensor(forecast_time_norm).to(device)

    # Normalize initial condition
    y0_norm = (y0 - data_mean) / data_std
    y0_tensor = torch.FloatTensor(y0_norm).to(device)

    with torch.no_grad():
        predictions = model(y0_tensor, forecast_time_tensor)
        predictions = predictions.squeeze(1).cpu().numpy()

        # Denormalize predictions
        predictions = predictions * data_std + data_mean

    return predictions


def visualize_results(time_axis, data, model, train_time, train_data,
                      val_time, val_data, time_min, time_max,
                      data_mean, data_std, losses, device='cpu'):
    """
    Create comprehensive visualizations of the results
    """
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    os.makedirs('neural_ode_results', exist_ok=True)

    # 1. Training loss curve
    plt.figure(figsize=(10, 6))
    plt.plot(losses)
    plt.xlabel('Epoch')
    plt.ylabel('MSE Loss')
    plt.title('Neural ODE Training Loss')
    plt.yscale('log')
    plt.grid(True, alpha=0.3)
    plt.savefig(f'neural_ode_results/training_loss_{timestamp}.png',
                dpi=150, bbox_inches='tight')
    plt.close()

    # 2. Fit on training data (show first 5 samples)
    n_samples_to_plot = min(5, data.shape[1])
    fig, axes = plt.subplots(n_samples_to_plot, 1, figsize=(12, 3*n_samples_to_plot))
    if n_samples_to_plot == 1:
        axes = [axes]

    for i in range(n_samples_to_plot):
        # Predict on training data
        y0 = train_data[0:1, i:i+1]
        train_pred = forecast(model, y0, train_time, time_min, time_max, data_mean, data_std, device)

        axes[i].plot(train_time, train_data[:, i], 'b-', label='Actual', alpha=0.7)
        axes[i].plot(train_time, train_pred, 'r--', label='Neural ODE', alpha=0.7)
        axes[i].set_xlabel('Time')
        axes[i].set_ylabel('Value')
        axes[i].set_title(f'Training Fit - Sample {i+1}')
        axes[i].legend()
        axes[i].grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(f'neural_ode_results/training_fit_{timestamp}.png',
                dpi=150, bbox_inches='tight')
    plt.close()

    # 3. Forecasting performance (show first 5 samples)
    fig, axes = plt.subplots(n_samples_to_plot, 1, figsize=(12, 3*n_samples_to_plot))
    if n_samples_to_plot == 1:
        axes = [axes]

    for i in range(n_samples_to_plot):
        # Use last training point as initial condition
        y0 = train_data[-1:, i:i+1]

        # Forecast
        full_time = np.concatenate([train_time[-1:], val_time])
        full_pred = forecast(model, y0, full_time, time_min, time_max, data_mean, data_std, device)

        # Plot
        axes[i].plot(train_time, train_data[:, i], 'b-', label='Training Data', alpha=0.7)
        axes[i].plot(val_time, val_data[:, i], 'g-', label='Actual', linewidth=2)
        axes[i].plot(full_time[1:], full_pred[1:], 'r--', label='Forecast', linewidth=2)
        axes[i].axvline(x=train_time[-1], color='k', linestyle=':', alpha=0.5,
                       label='Forecast Start')
        axes[i].set_xlabel('Time')
        axes[i].set_ylabel('Value')
        axes[i].set_title(f'Forecast - Sample {i+1}')
        axes[i].legend()
        axes[i].grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(f'neural_ode_results/forecasts_{timestamp}.png',
                dpi=150, bbox_inches='tight')
    plt.close()

    # 4. Generate new trajectories from different initial conditions
    plt.figure(figsize=(12, 6))

    # Sample different initial conditions from the data
    n_generated = 10
    for i in range(n_generated):
        # Random initial condition from training data range
        y0 = np.random.uniform(train_data.min(), train_data.max(), size=(1, 1))

        # Generate trajectory
        gen_pred = forecast(model, y0, time_axis, time_min, time_max, data_mean, data_std, device)

        plt.plot(time_axis, gen_pred, alpha=0.5, linewidth=1)

    # Also plot a few actual trajectories for comparison
    for i in range(min(3, data.shape[1])):
        plt.plot(time_axis, data[:, i], 'k-', alpha=0.3, linewidth=2)

    plt.xlabel('Time')
    plt.ylabel('Value')
    plt.title('Generated Trajectories from Neural ODE (colored) vs Actual (black)')
    plt.grid(True, alpha=0.3)
    plt.savefig(f'neural_ode_results/generated_trajectories_{timestamp}.png',
                dpi=150, bbox_inches='tight')
    plt.close()

    print(f"\nVisualizations saved to neural_ode_results/ directory")
    print(f"Timestamp: {timestamp}")


def evaluate_forecasts(model, train_data, val_time, val_data,
                       time_min, time_max, data_mean, data_std, device='cpu'):
    """
    Evaluate forecast accuracy
    """
    n_samples = train_data.shape[1]
    mse_scores = []
    mae_scores = []

    for i in range(n_samples):
        # Use last training point as initial condition
        y0 = train_data[-1:, i:i+1]

        # Forecast
        val_pred = forecast(model, y0, val_time, time_min, time_max, data_mean, data_std, device)

        # Compute metrics
        mse = np.mean((val_pred - val_data[:, i:i+1]) ** 2)
        mae = np.mean(np.abs(val_pred - val_data[:, i:i+1]))

        mse_scores.append(mse)
        mae_scores.append(mae)

    print("\n" + "="*50)
    print("FORECAST EVALUATION")
    print("="*50)
    print(f"Mean Squared Error (MSE):")
    print(f"  Mean: {np.mean(mse_scores):.6f}")
    print(f"  Std:  {np.std(mse_scores):.6f}")
    print(f"\nMean Absolute Error (MAE):")
    print(f"  Mean: {np.mean(mae_scores):.6f}")
    print(f"  Std:  {np.std(mae_scores):.6f}")
    print("="*50)

    return mse_scores, mae_scores


def main():
    # Set random seeds for reproducibility
    np.random.seed(42)
    torch.manual_seed(42)

    # Device configuration
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")

    # Load data
    print("\nLoading data...")
    time_axis, data, sample_columns = load_data('data/CRE.csv')

    # Prepare training/validation split
    print("\nPreparing train/validation split...")
    train_time, train_data, val_time, val_data = prepare_training_data(
        time_axis, data, train_fraction=0.7
    )
    print(f"Training time points: {len(train_time)}")
    print(f"Validation time points: {len(val_time)}")

    # Create Neural ODE model
    print("\nCreating Neural ODE model...")
    ode_func = ODEFunc(hidden_dim=128, num_layers=4).to(device)
    model = NeuralODE(ode_func).to(device)

    print(f"Model parameters: {sum(p.numel() for p in model.parameters())}")

    # Train the model
    losses, time_min, time_max, data_mean, data_std = train_neural_ode(
        model,
        train_time,
        train_data,
        n_epochs=500,
        lr=0.001,
        batch_size=20,
        device=device
    )

    # Evaluate forecasts
    evaluate_forecasts(model, train_data, val_time, val_data,
                      time_min, time_max, data_mean, data_std, device)

    # Visualize results
    print("\nGenerating visualizations...")
    visualize_results(time_axis, data, model, train_time, train_data,
                     val_time, val_data, time_min, time_max,
                     data_mean, data_std, losses, device)

    # Save the model
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    model_path = f'neural_ode_results/neural_ode_model_{timestamp}.pt'
    torch.save({
        'model_state_dict': model.state_dict(),
        'time_min': time_min,
        'time_max': time_max,
        'data_mean': data_mean,
        'data_std': data_std,
        'losses': losses,
    }, model_path)
    print(f"\nModel saved to: {model_path}")

    print("\n" + "="*50)
    print("NEURAL ODE TRAINING COMPLETE!")
    print("="*50)


def train_neural_ode_model(data_path='data/CRE.csv', output_dir='results/neural_ode',
                           n_epochs=500, lr=0.001, device='cpu'):
    """
    Wrapper function to train Neural ODE from external scripts

    Args:
        data_path: Path to CRE.csv
        output_dir: Directory to save results
        n_epochs: Number of training epochs
        lr: Learning rate
        device: 'cpu' or 'cuda'
    """
    import os
    os.makedirs(output_dir, exist_ok=True)

    # Change to save results in output_dir
    original_main = main

    # Temporarily modify visualization paths
    global visualize_results, evaluate_forecasts

    # Run main but save to output_dir
    np.random.seed(42)
    torch.manual_seed(42)

    device_obj = torch.device(device)

    # Load data
    time_axis, data, sample_columns = load_data(data_path)
    train_time, train_data, val_time, val_data = prepare_training_data(
        time_axis, data, train_fraction=0.7
    )

    # Create model
    ode_func = ODEFunc(hidden_dim=128, num_layers=4).to(device_obj)
    model = NeuralODE(ode_func).to(device_obj)

    # Train
    losses, time_min, time_max, data_mean, data_std = train_neural_ode(
        model, train_time, train_data, n_epochs=n_epochs, lr=lr,
        batch_size=20, device=device_obj
    )

    # Evaluate
    evaluate_forecasts(model, train_data, val_time, val_data,
                      time_min, time_max, data_mean, data_std, device_obj)

    # Visualize (save to output_dir)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

    # Save model
    model_path = os.path.join(output_dir, f'neural_ode_model_{timestamp}.pt')
    torch.save({
        'model_state_dict': model.state_dict(),
        'time_min': time_min,
        'time_max': time_max,
        'data_mean': data_mean,
        'data_std': data_std,
        'losses': losses,
    }, model_path)

    # Save simple plots
    plt.figure(figsize=(10, 6))
    plt.plot(losses, linewidth=2)
    plt.xlabel('Epoch')
    plt.ylabel('MSE Loss')
    plt.title('Neural ODE Training Loss')
    plt.yscale('log')
    plt.grid(True, alpha=0.3)
    plt.savefig(os.path.join(output_dir, f'training_loss_{timestamp}.png'), dpi=150, bbox_inches='tight')
    plt.close()

    print(f"\n✅ Model saved to: {model_path}")
    return model, losses, time_min, time_max, data_mean, data_std


if __name__ == "__main__":
    main()
