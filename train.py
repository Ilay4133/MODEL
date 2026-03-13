# train.py
import os
import argparse
import time
import numpy as np
from sklearn.model_selection import train_test_split
import torch
from torch.utils.data import DataLoader, Subset
import torch.nn as nn
import torch.optim as optim
from tqdm import tqdm
import joblib

from dataset import GTZANDataset, set_seed
from model import get_model

def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument('--data_dir', type=str, required=True, help='GTZAN root directory')
    parser.add_argument('--epochs', type=int, default=30)
    parser.add_argument('--batch_size', type=int, default=16)
    parser.add_argument('--lr', type=float, default=1e-3)
    parser.add_argument('--save_dir', type=str, default='./saved')
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--use_resnet', action='store_true', help='(optional) use pretrained resnet backbone')
    return parser.parse_args()

def train_one_epoch(model, device, loader, criterion, optimizer):
    model.train()
    running_loss = 0.0
    correct = 0
    total = 0
    for x, y in tqdm(loader, desc='train'):
        x = x.to(device)
        y = y.to(device)
        optimizer.zero_grad()
        logits = model(x)
        loss = criterion(logits, y)
        loss.backward()
        optimizer.step()
        running_loss += loss.item() * x.size(0)
        preds = torch.argmax(logits, dim=1)
        correct += (preds == y).sum().item()
        total += x.size(0)
    return running_loss / total, correct / total

def validate(model, device, loader, criterion):
    model.eval()
    running_loss = 0.0
    correct = 0
    total = 0
    with torch.no_grad():
        for x, y in tqdm(loader, desc='val'):
            x = x.to(device)
            y = y.to(device)
            logits = model(x)
            loss = criterion(logits, y)
            running_loss += loss.item() * x.size(0)
            preds = torch.argmax(logits, dim=1)
            correct += (preds == y).sum().item()
            total += x.size(0)
    return running_loss / total, correct / total

def main():
    args = parse_args()
    set_seed(args.seed)
    os.makedirs(args.save_dir, exist_ok=True)
    # full dataset (no transform) for splitting
    full = GTZANDataset(args.data_dir, transform=False)
    n = len(full)
    indices = list(range(n))
    # split deterministic: 70/15/15
    train_idx, temp_idx = train_test_split(indices, test_size=0.3, random_state=args.seed, stratify=full.labels)
    val_idx, test_idx = train_test_split(temp_idx, test_size=0.5, random_state=args.seed, stratify=[full.labels[i] for i in temp_idx])
    train_ds = Subset(GTZANDataset(args.data_dir, transform=True), train_idx)
    val_ds = Subset(GTZANDataset(args.data_dir, transform=False), val_idx)
    test_ds = Subset(GTZANDataset(args.data_dir, transform=False), test_idx)

    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, num_workers=0)
    test_loader = DataLoader(test_ds, batch_size=args.batch_size, shuffle=False, num_workers=0)

    genres = full.get_genres()
    n_classes = len(genres)
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    model = get_model(n_classes).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=args.lr)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode='max', factor=0.5, patience=3
    )

    best_val_acc = 0.0
    best_path = os.path.join(args.save_dir, 'best_model.pth')
    for epoch in range(1, args.epochs+1):
        print(f'Epoch {epoch}/{args.epochs}')
        train_loss, train_acc = train_one_epoch(model, device, train_loader, criterion, optimizer)
        val_loss, val_acc = validate(model, device, val_loader, criterion)
        scheduler.step(val_acc)
        print(f'Train loss {train_loss:.4f} acc {train_acc:.4f} | Val loss {val_loss:.4f} acc {val_acc:.4f}')
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            torch.save({
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'genres': genres
            }, best_path)
            print(f'Saved best model to {best_path} (val_acc={val_acc:.4f})')

    # final test eval with best model
    ck = torch.load(best_path, map_location=device)
    model.load_state_dict(ck['model_state_dict'])
    test_loss, test_acc = validate(model, device, test_loader, criterion)
    print(f'Test loss {test_loss:.4f} acc {test_acc:.4f}')

    # save label encoder (genres order)
    joblib.dump(genres, os.path.join(args.save_dir, 'genres.pkl'))
    print('Saved genres mapping.')

if __name__ == '__main__':
    main()
