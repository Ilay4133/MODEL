# infer.py
import argparse
import os
import torch
import joblib
import numpy as np
import librosa
from model import get_model
from dataset import audio_to_log_mel

def load_checkpoint(path, device='cpu'):
    ck = torch.load(path, map_location=device)
    genres = ck.get('genres')
    # create model and load weights
    model = get_model(n_classes=len(genres))
    model.load_state_dict(ck['model_state_dict'])
    model.to(device)
    model.eval()
    return model, genres

def preprocess_file(path, sr=22050, duration=30, n_mels=128):
    y, _ = librosa.load(path, sr=sr, mono=True, duration=duration)
    if len(y) < sr * duration:
        pad = sr * duration - len(y)
        y = np.pad(y, (0, pad), 'constant')
    log_mel = audio_to_log_mel(y, sr=sr, n_mels=n_mels)
    mean = np.mean(log_mel)
    std = np.std(log_mel) + 1e-9
    log_mel = (log_mel - mean) / std
    tensor = torch.tensor(log_mel, dtype=torch.float).unsqueeze(0).unsqueeze(0)  # (1,1, n_mels, time)
    return tensor

def predict(audio_path, checkpoint_path, device='cpu'):
    model, genres = load_checkpoint(checkpoint_path, device=device)
    x = preprocess_file(audio_path)
    x = x.to(device)
    with torch.no_grad():
        logits = model(x)
        probs = torch.softmax(logits, dim=1).cpu().numpy()[0]
        pred_idx = int(np.argmax(probs))
    return genres[pred_idx], float(probs[pred_idx]), probs, genres

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--audio', required=True)
    parser.add_argument('--ckpt', required=True, help='path to best_model.pth')
    parser.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    args = parser.parse_args()
    genre, conf, probs, genres = predict(args.audio, args.ckpt, device=args.device)
    print(f'Predicted genre: {genre} (confidence {conf:.3f})')
    print('Top-5:')
    top_idx = np.argsort(probs)[-5:][::-1]
    for i in top_idx:
        print(f'  {genres[i]}: {probs[i]:.3f}')
