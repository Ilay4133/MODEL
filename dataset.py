# dataset.py
import os
import random
import numpy as np
import librosa
import torch
from torch.utils.data import Dataset
import joblib

def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

set_seed()

def load_audio(path, sr=22050, duration=30):
    try:
        y, _ = librosa.load(path, sr=sr, mono=True, duration=duration)
    except Exception as e:
        # битый файл
        return None

    if len(y) < sr * duration:
        pad = sr * duration - len(y)
        y = np.pad(y, (0, pad), 'constant')

    return y


def audio_to_log_mel(y, sr=22050, n_fft=2048, hop_length=512, n_mels=128):
    mel = librosa.feature.melspectrogram(y=y, sr=sr, n_fft=n_fft,
                                         hop_length=hop_length, n_mels=n_mels)
    log_mel = librosa.power_to_db(mel, ref=np.max)
    return log_mel  # shape (n_mels, t)

def spec_augment(spec, time_masking=2, freq_masking=8):
    # spec: numpy array (n_mels, time)
    spec = spec.copy()
    # freq masking
    n_mels = spec.shape[0]
    for _ in range(1):
        f = np.random.randint(0, freq_masking)
        f0 = np.random.randint(0, max(1, n_mels - f))
        spec[f0:f0+f, :] = 0
    # time masking
    n_time = spec.shape[1]
    for _ in range(time_masking):
        t = np.random.randint(0, max(1, n_time // 5))
        t0 = np.random.randint(0, max(1, n_time - t))
        spec[:, t0:t0+t] = 0
    return spec

class GTZANDataset(Dataset):
    def __init__(self, root_dir, sr=22050, duration=30, n_mels=128, transform=None, mode='train', genres=None):
        """
        root_dir: path to GTZAN root (folders: blues, classical, country, ... each with wav files)
        mode: 'train'|'val'|'test' (user should split files or use provided splits)
        transform: whether to apply augmentations (True for train)
        """
        self.root_dir = root_dir
        self.sr = sr
        self.duration = duration
        self.n_mels = n_mels
        self.transform = transform
        self.files = []
        self.labels = []
        # read folders
        if genres is None:
            genres = sorted([d for d in os.listdir(root_dir) if os.path.isdir(os.path.join(root_dir, d))])
        self.genres = genres
        for idx, g in enumerate(self.genres):
            gdir = os.path.join(root_dir, g)
            for fname in os.listdir(gdir):
                if fname.lower().endswith('.wav') or fname.lower().endswith('.au') or fname.lower().endswith('.mp3'):
                    self.files.append(os.path.join(gdir, fname))
                    self.labels.append(idx)
        # deterministic shuffle for reproducible splits
        combined = list(zip(self.files, self.labels))
        combined.sort()  # keep order stable
        self.files, self.labels = zip(*combined)

    def __len__(self):
        return len(self.files)

    def __getitem__(self, idx):
        tries = 0
        while True:
            path = self.files[idx]
            label = self.labels[idx]

            y = load_audio(path, sr=self.sr, duration=self.duration)
            if y is not None:
                break

            # если файл битый — берём случайный другой
            idx = random.randint(0, len(self.files) - 1)
            tries += 1
            if tries > 10:
                raise RuntimeError("Too many broken audio files encountered")

        log_mel = audio_to_log_mel(y, sr=self.sr, n_mels=self.n_mels)

        if self.transform:
            log_mel = spec_augment(log_mel)

        mean = np.mean(log_mel)
        std = np.std(log_mel) + 1e-9
        log_mel = (log_mel - mean) / std

        tensor = torch.tensor(log_mel, dtype=torch.float).unsqueeze(0)
        return tensor, label

    def get_genres(self):
        return self.genres
