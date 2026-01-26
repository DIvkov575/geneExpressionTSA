import torch
import torch.nn as nn
import torch.optim as optim
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader, TensorDataset

torch.manual_seed(42)
np.random.seed(42)


class WaveletNetwork(nn.Module):
    def __init__(self, input_dim, num_wavelets, X_train):
        super(WaveletNetwork, self).__init__()
        self.input_dim = input_dim
        self.num_wavelets = num_wavelets

        M_i = X_train.max(dim=0)[0]
        N_i = X_train.min(dim=0)[0]

        translation_init = 0.5 * (N_i + M_i)
        self.translation = nn.Parameter(translation_init.unsqueeze(1).repeat(1, num_wavelets))

        dilation_init = 0.2 * (M_i - N_i)
        dilation_init = torch.clamp(dilation_init, min=1e-3)
        self.dilation = nn.Parameter(dilation_init.unsqueeze(1).repeat(1, num_wavelets))

        self.hidden_weights = nn.Parameter(torch.randn(input_dim, num_wavelets) * 0.1)
        self.output_layer = nn.Linear(num_wavelets, 1)

    def mexican_hat_wavelet(self, x):
        x_squared = x ** 2
        return (1 - x_squared) * torch.exp(-x_squared / 2)

    def forward(self, x):
        x_expanded = x.unsqueeze(2)
        normalized = (x_expanded - self.translation.unsqueeze(0)) / (self.dilation.unsqueeze(0) + 1e-8)
        wavelet_activations = self.mexican_hat_wavelet(normalized)
        weighted_wavelets = wavelet_activations * self.hidden_weights.unsqueeze(0)
        hidden_output = weighted_wavelets.sum(dim=1)
        output = self.output_layer(hidden_output)
        return output


def create_sequences(data, window_size):
    X, y = [], []
    for col_idx in range(data.shape[1]):
        col_data = data[:, col_idx]
        for i in range(len(col_data) - window_size):
            X.append(col_data[i:i + window_size])
            y.append(col_data[i + window_size])
    return np.array(X), np.array(y).reshape(-1, 1)


def load_and_preprocess_data(file_path, window_size=10, train_ratio=0.7, val_ratio=0.15):
    df = pd.read_csv(file_path)
    data_columns = df.columns[1:]
    data = df[data_columns].values

    print(f"Loaded data shape: {data.shape}")
    print(f"Number of time steps: {data.shape[0]}")
    print(f"Number of columns: {data.shape[1]}")

    X, y = create_sequences(data, window_size)

    print(f"\nTotal sequences created: {len(X)}")
    print(f"Input shape: {X.shape}")
    print(f"Output shape: {y.shape}")

    sequences_per_column = data.shape[0] - window_size
    n_columns = data.shape[1]

    train_size_per_col = int(sequences_per_column * train_ratio)
    val_size_per_col = int(sequences_per_column * val_ratio)

    train_indices = []
    val_indices = []
    test_indices = []

    for col_idx in range(n_columns):
        col_start = col_idx * sequences_per_column
        train_end = col_start + train_size_per_col
        val_end = train_end + val_size_per_col
        col_end = col_start + sequences_per_column

        train_indices.extend(range(col_start, train_end))
        val_indices.extend(range(train_end, val_end))
        test_indices.extend(range(val_end, col_end))

    X_train, y_train = X[train_indices], y[train_indices]
    X_val, y_val = X[val_indices], y[val_indices]
    X_test, y_test = X[test_indices], y[test_indices]

    print(f"\nTrain set: {X_train.shape[0]} samples")
    print(f"Validation set: {X_val.shape[0]} samples")
    print(f"Test set: {X_test.shape[0]} samples")

    scaler_X = StandardScaler()
    scaler_y = StandardScaler()

    X_train_scaled = scaler_X.fit_transform(X_train)
    X_val_scaled = scaler_X.transform(X_val)
    X_test_scaled = scaler_X.transform(X_test)

    y_train_scaled = scaler_y.fit_transform(y_train)
    y_val_scaled = scaler_y.transform(y_val)
    y_test_scaled = scaler_y.transform(y_test)

    X_train_tensor = torch.FloatTensor(X_train_scaled)
    y_train_tensor = torch.FloatTensor(y_train_scaled)
    X_val_tensor = torch.FloatTensor(X_val_scaled)
    y_val_tensor = torch.FloatTensor(y_val_scaled)
    X_test_tensor = torch.FloatTensor(X_test_scaled)
    y_test_tensor = torch.FloatTensor(y_test_scaled)

    batch_size = 64
    train_dataset = TensorDataset(X_train_tensor, y_train_tensor)
    val_dataset = TensorDataset(X_val_tensor, y_val_tensor)
    test_dataset = TensorDataset(X_test_tensor, y_test_tensor)

    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)

    return train_loader, val_loader, test_loader, scaler_X, scaler_y, X_train_tensor, data, window_size


def train_model(model, train_loader, val_loader, num_epochs=100, learning_rate=0.001, patience=10):
    criterion = nn.MSELoss()
    optimizer = optim.Adam(model.parameters(), lr=learning_rate)

    train_losses = []
    val_losses = []
    best_val_loss = float('inf')
    patience_counter = 0

    print("\nStarting training...")

    for epoch in range(num_epochs):
        model.train()
        train_loss = 0.0

        for X_batch, y_batch in train_loader:
            optimizer.zero_grad()
            predictions = model(X_batch)
            loss = criterion(predictions, y_batch)
            loss.backward()
            optimizer.step()
            train_loss += loss.item() * X_batch.size(0)

        train_loss /= len(train_loader.dataset)
        train_losses.append(train_loss)

        model.eval()
        val_loss = 0.0

        with torch.no_grad():
            for X_batch, y_batch in val_loader:
                predictions = model(X_batch)
                loss = criterion(predictions, y_batch)
                val_loss += loss.item() * X_batch.size(0)

        val_loss /= len(val_loader.dataset)
        val_losses.append(val_loss)

        if (epoch + 1) % 10 == 0:
            print(f"Epoch [{epoch+1}/{num_epochs}] - Train Loss: {train_loss:.6f}, Val Loss: {val_loss:.6f}")

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            patience_counter = 0
            torch.save(model.state_dict(), 'best_wavelet_model.pth')
        else:
            patience_counter += 1
            if patience_counter >= patience:
                print(f"\nEarly stopping at epoch {epoch+1}")
                break

    model.load_state_dict(torch.load('best_wavelet_model.pth'))
    return train_losses, val_losses


def evaluate_model(model, test_loader, scaler_y):
    model.eval()
    all_predictions = []
    all_actuals = []

    with torch.no_grad():
        for X_batch, y_batch in test_loader:
            predictions = model(X_batch)
            all_predictions.append(predictions.numpy())
            all_actuals.append(y_batch.numpy())

    predictions = np.concatenate(all_predictions)
    actuals = np.concatenate(all_actuals)

    predictions_denorm = scaler_y.inverse_transform(predictions)
    actuals_denorm = scaler_y.inverse_transform(actuals)

    mse = np.mean((predictions_denorm - actuals_denorm) ** 2)
    rmse = np.sqrt(mse)
    mae = np.mean(np.abs(predictions_denorm - actuals_denorm))

    metrics = {'MSE': mse, 'RMSE': rmse, 'MAE': mae}

    print("\n" + "="*50)
    print("Test Set Evaluation Metrics:")
    print("="*50)
    for metric_name, metric_value in metrics.items():
        print(f"{metric_name}: {metric_value:.6f}")
    print("="*50)

    return metrics, predictions_denorm, actuals_denorm


def visualize_results(train_losses, val_losses, predictions, actuals, n_samples=500):
    fig, axes = plt.subplots(2, 2, figsize=(15, 10))

    axes[0, 0].plot(train_losses, label='Training Loss')
    axes[0, 0].plot(val_losses, label='Validation Loss')
    axes[0, 0].set_xlabel('Epoch')
    axes[0, 0].set_ylabel('Loss (MSE)')
    axes[0, 0].set_title('Training and Validation Loss')
    axes[0, 0].legend()
    axes[0, 0].grid(True)

    n_plot = min(n_samples, len(predictions))
    axes[0, 1].plot(actuals[:n_plot], label='Actual', alpha=0.7)
    axes[0, 1].plot(predictions[:n_plot], label='Predicted', alpha=0.7)
    axes[0, 1].set_xlabel('Sample Index')
    axes[0, 1].set_ylabel('Value')
    axes[0, 1].set_title(f'Predictions vs Actuals (first {n_plot} samples)')
    axes[0, 1].legend()
    axes[0, 1].grid(True)

    axes[1, 0].scatter(actuals, predictions, alpha=0.3)
    axes[1, 0].plot([actuals.min(), actuals.max()], [actuals.min(), actuals.max()], 'r--', lw=2)
    axes[1, 0].set_xlabel('Actual Values')
    axes[1, 0].set_ylabel('Predicted Values')
    axes[1, 0].set_title('Prediction Scatter Plot')
    axes[1, 0].grid(True)

    errors = predictions.flatten() - actuals.flatten()
    axes[1, 1].hist(errors, bins=50, edgecolor='black')
    axes[1, 1].set_xlabel('Prediction Error')
    axes[1, 1].set_ylabel('Frequency')
    axes[1, 1].set_title('Error Distribution')
    axes[1, 1].axvline(x=0, color='r', linestyle='--', linewidth=2)
    axes[1, 1].grid(True)

    plt.tight_layout()
    plt.savefig('wavelet_network_results.png', dpi=300, bbox_inches='tight')
    print("\nResults saved to 'wavelet_network_results.png'")
    plt.close()


def plot_individual_columns(model, data, window_size, scaler_X, scaler_y, train_ratio=0.7, val_ratio=0.15, columns_to_plot=[0, 5, 10]):
    n_timesteps = data.shape[0]
    sequences_per_column = n_timesteps - window_size
    train_size = int(sequences_per_column * train_ratio)
    val_size = int(sequences_per_column * val_ratio)
    test_start = train_size + val_size

    fig, axes = plt.subplots(len(columns_to_plot), 1, figsize=(14, 4 * len(columns_to_plot)))
    if len(columns_to_plot) == 1:
        axes = [axes]

    model.eval()

    for idx, col_idx in enumerate(columns_to_plot):
        col_data = data[:, col_idx]

        X_col = []
        y_col = []
        for i in range(len(col_data) - window_size):
            X_col.append(col_data[i:i + window_size])
            y_col.append(col_data[i + window_size])

        X_col = np.array(X_col)
        y_col = np.array(y_col)

        X_test = X_col[test_start:]
        y_test = y_col[test_start:]

        X_test_scaled = scaler_X.transform(X_test)
        X_test_tensor = torch.FloatTensor(X_test_scaled)

        with torch.no_grad():
            predictions_scaled = model(X_test_tensor).numpy()

        predictions = scaler_y.inverse_transform(predictions_scaled).flatten()

        timesteps = np.arange(test_start + window_size, n_timesteps)

        axes[idx].plot(timesteps, y_test, label='Actual', linewidth=2, alpha=0.8)
        axes[idx].plot(timesteps, predictions, label='Forecast', linewidth=2, alpha=0.8)
        axes[idx].set_xlabel('Time Step')
        axes[idx].set_ylabel('Value')
        axes[idx].set_title(f'Column {col_idx + 1} - Forecast vs Actual')
        axes[idx].legend()
        axes[idx].grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig('individual_column_forecasts.png', dpi=300, bbox_inches='tight')
    print("Individual column forecasts saved to 'individual_column_forecasts.png'")
    plt.close()


def main():
    print("="*60)
    print("Wavelet Network for Time Series Forecasting")
    print("="*60)

    WINDOW_SIZE = 10
    NUM_WAVELETS = 50
    LEARNING_RATE = 0.01
    NUM_EPOCHS = 200
    PATIENCE = 20

    print(f"\nHyperparameters:")
    print(f"  Window size: {WINDOW_SIZE}")
    print(f"  Number of wavelets: {NUM_WAVELETS}")
    print(f"  Learning rate: {LEARNING_RATE}")
    print(f"  Max epochs: {NUM_EPOCHS}")
    print(f"  Early stopping patience: {PATIENCE}")

    print("\n" + "-"*60)
    print("Loading and preprocessing data...")
    print("-"*60)

    train_loader, val_loader, test_loader, scaler_X, scaler_y, X_train, data, window_size = load_and_preprocess_data(
        'data/CRE.csv',
        window_size=WINDOW_SIZE
    )

    print("\n" + "-"*60)
    print("Initializing wavelet network...")
    print("-"*60)

    model = WaveletNetwork(
        input_dim=WINDOW_SIZE,
        num_wavelets=NUM_WAVELETS,
        X_train=X_train
    )

    print(f"Model architecture:")
    print(f"  Input dimension: {WINDOW_SIZE}")
    print(f"  Hidden layer: {NUM_WAVELETS} wavelet neurons")
    print(f"  Output: 1 neuron with linear activation")
    print(f"  Total parameters: {sum(p.numel() for p in model.parameters())}")

    print("\n" + "-"*60)
    print("Training model...")
    print("-"*60)

    train_losses, val_losses = train_model(
        model, train_loader, val_loader,
        num_epochs=NUM_EPOCHS,
        learning_rate=LEARNING_RATE,
        patience=PATIENCE
    )

    print("\n" + "-"*60)
    print("Evaluating model...")
    print("-"*60)

    metrics, predictions, actuals = evaluate_model(model, test_loader, scaler_y)

    print("\n" + "-"*60)
    print("Generating visualizations...")
    print("-"*60)

    visualize_results(train_losses, val_losses, predictions, actuals)
    plot_individual_columns(model, data, window_size, scaler_X, scaler_y, columns_to_plot=[0, 5, 10, 15])

    print("\n" + "="*60)
    print("Training and evaluation complete!")
    print("="*60)


if __name__ == "__main__":
    main()
