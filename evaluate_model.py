import torch
import numpy as np
import pickle
import sys
import os
sys.path.append(os.path.abspath(os.path.dirname(__file__)))
from src.data_engine import load_dataset, SCALER_PATH
from src.model import TransformerModel


def evaluate():
    device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
    print(f"Device: {device}")

    val_loader = load_dataset('val', batch_size=16)
    sample_data, sample_target, sample_leak = next(iter(val_loader))
    input_dim = sample_data.size(-1)
    print(f"Input features: {input_dim}, Lookback: {sample_data.size(1)}, Horizon: {sample_target.size(1)}")

    # Load model
    model = TransformerModel(input_dim=input_dim).to(device)
    model.load_state_dict(torch.load('logs/best_model.pth', map_location=device))
    model.eval()

    # Load scaler for inverse transform
    with open(SCALER_PATH, 'rb') as f:
        saved = pickle.load(f)
    scaler = saved['scaler']

    criterion = torch.nn.MSELoss()
    mae_fn = torch.nn.L1Loss()

    total_mse = 0
    total_mae = 0
    total_samples = 0
    all_preds = []
    all_targets = []

    with torch.no_grad():
        for data, target, leak_label in val_loader:
            data = data.to(device)
            target = target.to(device)
            leak_label = leak_label.to(device)

            output = model(data, target[:, :-1], leak_label)
            actual = target[:, 1:]

            total_mse += criterion(output, actual).item()
            total_mae += mae_fn(output, actual).item()
            total_samples += 1

            # Inverse transform for real-scale metrics
            out_np = output.cpu().numpy().reshape(-1, input_dim)
            act_np = actual.cpu().numpy().reshape(-1, input_dim)
            all_preds.append(scaler.inverse_transform(out_np))
            all_targets.append(scaler.inverse_transform(act_np))

    avg_mse = total_mse / total_samples
    avg_mae = total_mae / total_samples
    avg_rmse = np.sqrt(avg_mse)

    all_preds = np.concatenate(all_preds, axis=0)
    all_targets = np.concatenate(all_targets, axis=0)

    # R² (on original scale)
    r2_scores = []
    for f in range(all_targets.shape[-1]):
        t = all_targets[:, f]
        p = all_preds[:, f]
        ss_res = np.sum((t - p) ** 2)
        ss_tot = np.sum((t - t.mean()) ** 2)
        if ss_tot > 0:
            r2_scores.append(1 - ss_res / ss_tot)
    avg_r2 = np.mean(r2_scores)

    # MAPE (on original scale)
    mask = np.abs(all_targets) > 1e-6
    if mask.any():
        mape = np.mean(np.abs((all_targets[mask] - all_preds[mask]) / all_targets[mask])) * 100
    else:
        mape = float('nan')

    print("\n" + "=" * 50)
    print("Model Evaluation Results")
    print("=" * 50)
    print(f"  Normalized MSE:  {avg_mse:.6f}")
    print(f"  Normalized RMSE: {avg_rmse:.6f}")
    print(f"  Normalized MAE:  {avg_mae:.6f}")
    print(f"  MAPE (original): {mape:.2f}%")
    print(f"  R² (original):   {avg_r2:.4f}")
    print(f"  Batches: {total_samples}")
    print("=" * 50)


if __name__ == "__main__":
    evaluate()
