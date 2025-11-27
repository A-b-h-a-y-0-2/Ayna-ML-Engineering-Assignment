import argparse
import os
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from dataset import PolygonDataset
from model import UNet
import wandb
from tqdm import tqdm
import torchvision

def train(args):
    # Initialize wandb
    wandb.init(project=args.project_name, config=args)
    config = wandb.config

    # Device
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")

    # Dataset and DataLoader
    train_dataset = PolygonDataset(root_dir='dataset', split='training', transform=True)
    val_dataset = PolygonDataset(root_dir='dataset', split='validation', transform=False)

    train_loader = DataLoader(train_dataset, batch_size=config.batch_size, shuffle=True, num_workers=4)
    val_loader = DataLoader(val_dataset, batch_size=config.batch_size, shuffle=False, num_workers=4)

    # Model
    model = UNet(n_channels=4, n_classes=3).to(device)

    # Loss and Optimizer
    criterion = nn.MSELoss()
    optimizer = optim.Adam(model.parameters(), lr=config.lr)

    best_val_loss = float('inf')

    for epoch in range(config.epochs):
        model.train()
        train_loss = 0
        
        with tqdm(total=len(train_loader), desc=f'Epoch {epoch+1}/{config.epochs}', unit='batch') as pbar:
            for batch in train_loader:
                inputs = batch['input'].to(device)
                targets = batch['target'].to(device)

                optimizer.zero_grad()
                outputs = model(inputs)
                loss = criterion(outputs, targets)
                loss.backward()
                optimizer.step()

                train_loss += loss.item()
                pbar.set_postfix(**{'loss': loss.item()})
                pbar.update(1)

        avg_train_loss = train_loss / len(train_loader)
        
        # Validation
        model.eval()
        val_loss = 0
        with torch.no_grad():
            for batch in val_loader:
                inputs = batch['input'].to(device)
                targets = batch['target'].to(device)
                outputs = model(inputs)
                loss = criterion(outputs, targets)
                val_loss += loss.item()
        
        avg_val_loss = val_loss / len(val_loader)

        print(f"Epoch {epoch+1}, Train Loss: {avg_train_loss:.4f}, Val Loss: {avg_val_loss:.4f}")
        
        # Log to wandb
        wandb.log({
            "train_loss": avg_train_loss,
            "val_loss": avg_val_loss,
            "epoch": epoch
        })

        # Log images
        if (epoch + 1) % config.log_interval == 0:
            # Get a batch of validation images
            batch = next(iter(val_loader))
            inputs = batch['input'].to(device)
            targets = batch['target'].to(device)
            
            with torch.no_grad():
                outputs = model(inputs)
            
            # Prepare images for logging
            # Input has 4 channels, I only want to show the first channel (grayscale image)
            input_images = inputs[:, 0:1, :, :]
            
            # Create a grid
            n_images = min(8, inputs.shape[0])
            
            input_grid = torchvision.utils.make_grid(input_images[:n_images])
            target_grid = torchvision.utils.make_grid(targets[:n_images])
            output_grid = torchvision.utils.make_grid(outputs[:n_images])
            
            wandb.log({
                "examples": [
                    wandb.Image(input_grid, caption="Input (Grayscale)"),
                    wandb.Image(target_grid, caption="Ground Truth"),
                    wandb.Image(output_grid, caption="Prediction")
                ]
            })

        # Save best model
        if avg_val_loss < best_val_loss:
            best_val_loss = avg_val_loss
            torch.save(model.state_dict(), "best_model.pth")
            print("Saved best model")

    wandb.finish()

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--project_name', type=str, default='polygon-coloring')
    parser.add_argument('--epochs', type=int, default=50)
    parser.add_argument('--batch_size', type=int, default=16)
    parser.add_argument('--lr', type=float, default=1e-4)
    parser.add_argument('--log_interval', type=int, default=5)
    args = parser.parse_args()
    
    train(args)
