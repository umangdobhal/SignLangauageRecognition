import time
import numpy as np
import torch
import torch.nn as nn
import optuna
from sklearn.model_selection import LeaveOneGroupOut
from sklearn.metrics import accuracy_score

torch.set_num_threads(6)
optuna.logging.set_verbosity(optuna.logging.WARNING)
np.random.seed(0); torch.manual_seed(0)

SIGNS = ["Hello", "ThankYou", "Yes", "No", "Help", "Rest"]
d = np.load("processed.npz", allow_pickle=True)
X, y, groups = d["X"], d["y"], d["groups"]
y_idx = np.array([SIGNS.index(v) for v in y])
S = X.transpose(0, 2, 1)                       # (N, 162, T) raw sequence
logo = LeaveOneGroupOut()


class ExpandedCNN(nn.Module):
    def __init__(self, c_in, n_layers, base_ch, kernel, dropout, fc_hidden, n=6):
        super().__init__()
        layers = []; c = c_in; ch = base_ch
        for _ in range(n_layers):
            layers += [nn.Conv1d(c, ch, kernel, padding=kernel // 2),
                       nn.BatchNorm1d(ch), nn.ReLU(), nn.MaxPool1d(2)]
            c = ch; ch = min(ch * 2, 256)
        self.conv = nn.Sequential(*layers)
        self.pool = nn.AdaptiveAvgPool1d(1)
        self.head = nn.Sequential(nn.Flatten(), nn.Dropout(dropout),
                                  nn.Linear(c, fc_hidden), nn.ReLU(),
                                  nn.Dropout(dropout), nn.Linear(fc_hidden, n))
    def forward(self, x):
        return self.head(self.pool(self.conv(x)))


def eval_params(p, seed=0):
    torch.manual_seed(seed)
    true, pred = [], []
    for tr, te in logo.split(S, y_idx, groups):
        Xtr, Xte = S[tr], S[te]
        mu = Xtr.mean((0, 2), keepdims=True); sd = Xtr.std((0, 2), keepdims=True) + 1e-6
        Xtr = torch.tensor((Xtr - mu) / sd, dtype=torch.float32)
        Xte = torch.tensor((Xte - mu) / sd, dtype=torch.float32)
        yt = torch.tensor(y_idx[tr])
        m = ExpandedCNN(S.shape[1], p["n_layers"], p["base_ch"], p["kernel"],
                        p["dropout"], p["fc_hidden"])
        opt = torch.optim.Adam(m.parameters(), lr=p["lr"], weight_decay=p["weight_decay"])
        lf = nn.CrossEntropyLoss(); m.train()
        for _ in range(p["epochs"]):
            opt.zero_grad(); lf(m(Xtr), yt).backward(); opt.step()
        m.eval()
        with torch.no_grad():
            pr = m(Xte).argmax(1).numpy()
        true += list(y_idx[te]); pred += list(pr)
    return accuracy_score(true, pred)


def objective(trial):
    p = dict(
        n_layers=trial.suggest_int("n_layers", 2, 3),
        base_ch=trial.suggest_categorical("base_ch", [32, 64, 128]),
        kernel=trial.suggest_categorical("kernel", [3, 5]),
        dropout=trial.suggest_float("dropout", 0.0, 0.5),
        fc_hidden=trial.suggest_categorical("fc_hidden", [64, 128]),
        lr=trial.suggest_float("lr", 1e-4, 3e-3, log=True),
        weight_decay=trial.suggest_float("weight_decay", 1e-6, 1e-3, log=True),
        epochs=trial.suggest_categorical("epochs", [20, 40]),
    )
    return eval_params(p)


def cb(study, trial):
    print(f"[trial {trial.number:02d}] acc={trial.value:.3f}  best={study.best_value:.3f}  "
          f"({time.strftime('%H:%M:%S')})", flush=True)


study = optuna.create_study(direction="maximize",
                            sampler=optuna.samplers.TPESampler(seed=0),
                            storage="sqlite:///optuna_cnn.db",
                            study_name="cnn_raw", load_if_exists=True)
N_TRIALS = 20
print(f"starting search: {N_TRIALS} trials, {len(study.trials)} already in DB", flush=True)
study.optimize(objective, n_trials=N_TRIALS, callbacks=[cb])
print("DONE best:", round(study.best_value, 3), study.best_params, flush=True)
