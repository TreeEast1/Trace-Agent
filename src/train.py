import torch
import torch.nn as nn
import torch.optim as optim
import sys
import os
import json
from datetime import datetime

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from src.data_engine import load_dataset
from src.model import TransformerModel


def get_warmup_scheduler(optimizer, warmup_steps, total_steps):
    """Linear warmup then cosine decay."""
    def lr_lambda(step):
        if step < warmup_steps:
            return step / max(1, warmup_steps)
        progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
        return 0.5 * (1.0 + __import__('math').cos(__import__('math').pi * progress))
    return optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)


def train_model(epochs=50, lr=1e-4, device='cuda:0', patience=10):
    """Train the transformer model with GPU support."""
    if torch.cuda.is_available():
        print(f"Using GPU: {torch.cuda.get_device_name(0)}")
        device = torch.device(device)
    else:
        print("GPU not available, using CPU")
        device = torch.device('cpu')

    # Load data (train first to fit scaler)
    train_loader = load_dataset('train', batch_size=64)
    val_loader = load_dataset('val', batch_size=64)

    # Get input dimension from data
    sample = next(iter(train_loader))
    input_dim = sample[0].size(-1)
    print(f"Input features: {input_dim}")

    # Initialize model
    model = TransformerModel(input_dim=input_dim).to(device)
    optimizer = optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-3)

    total_steps = epochs * len(train_loader)
    warmup_steps = len(train_loader) * 2  # 2 epochs warmup
    scheduler = get_warmup_scheduler(optimizer, warmup_steps, total_steps)

    criterion = nn.MSELoss()
    best_loss = float('inf')
    no_improve = 0
    history = []
    global_step = 0

    for epoch in range(epochs):
        model.train()
        train_loss = 0

        for batch_idx, (data, target, leak_label) in enumerate(train_loader):
            data = data.to(device)
            target = target.to(device)
            leak_label = leak_label.to(device)

            optimizer.zero_grad()
            output = model(data, target[:, :-1], leak_label)
            loss = criterion(output, target[:, 1:])
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            scheduler.step()
            global_step += 1

            train_loss += loss.item()

            if batch_idx % 50 == 0:
                lr_now = optimizer.param_groups[0]['lr']
                print(f'Epoch {epoch}, Batch {batch_idx}, Loss: {loss.item():.6f}, LR: {lr_now:.2e}')

        # Validation
        model.eval()
        val_loss = 0
        with torch.no_grad():
            for data, target, leak_label in val_loader:
                data = data.to(device)
                target = target.to(device)
                leak_label = leak_label.to(device)
                output = model(data, target[:, :-1], leak_label)
                val_loss += criterion(output, target[:, 1:]).item()

        avg_train = train_loss / len(train_loader)
        avg_val = val_loss / len(val_loader)
        print(f'Epoch {epoch}: Train Loss: {avg_train:.6f}, Val Loss: {avg_val:.6f}')

        history.append({'epoch': epoch, 'train_loss': avg_train, 'val_loss': avg_val})

        # Save checkpoint every epoch
        torch.save({
            'epoch': epoch,
            'model_state_dict': model.state_dict(),
            'optimizer_state_dict': optimizer.state_dict(),
            'train_loss': avg_train,
            'val_loss': avg_val,
        }, f'logs/checkpoint_epoch_{epoch}.pth')

        # Save best model
        if avg_val < best_loss:
            best_loss = avg_val
            no_improve = 0
            torch.save(model.state_dict(), 'logs/best_model.pth')
            print(f'  -> New best model saved (val_loss={avg_val:.6f})')
        else:
            no_improve += 1
            if no_improve >= patience:
                print(f'Early stopping at epoch {epoch} (no improvement for {patience} epochs)')
                break

    # Save training history
    with open('logs/train_history.json', 'w') as f:
        json.dump(history, f, indent=2)
    print(f'Training complete. Best val loss: {best_loss:.6f}')
    return model


if __name__ == "__main__":
    train_model()
