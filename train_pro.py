import argparse
import os
import random

import DeepDT_util
import DTU
from DeepDT_data import *
from DeepDT_Parallel import *
import R_GCN_model
import DeepDT_dataloader
import numpy as np
import matplotlib
matplotlib.use('Agg')  # Non-interactive backend for saving figures
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D

# ──────────────────────────────────────────────
# Argument parsing & config
# ──────────────────────────────────────────────
parser = argparse.ArgumentParser()
parser.add_argument('--config', type=str, default='config_denoise.yaml', help='Path to config file')
args = parser.parse_args()

cfg = DeepDT_util.load_config(args.config)
cfg = DeepDT_util.augment_config(cfg)
cfg = DeepDT_util.check_config(cfg)
print(cfg)

# ──────────────────────────────────────────────
# Model setup
# ──────────────────────────────────────────────
geo_in = 7 if cfg['use_normal'] else 1
train_model = R_GCN_model.R_GCN(geo_in)

use_cuda = cfg.get("cuda", False) and torch.cuda.is_available()

if use_cuda:
    train_model = DeepDTParallel(train_model, device_ids=cfg["device_ids"])
    device = torch.device("cuda:{}".format(cfg["device_ids"][0]))
    train_model = train_model.to(device)
    print(f"Using CUDA device(s): {cfg['device_ids']}")
else:
    device = torch.device("cpu")
    print("Using CPU")

model_path = cfg["model_path"]
output_dir = os.path.dirname(model_path) or cfg["experiment_dir"]
os.makedirs(output_dir, exist_ok=True)

# Load pretrained if requested
if cfg.get("pretrained", False):
    if os.path.exists(model_path):
        train_model.load_state_dict(torch.load(model_path, map_location="cpu"))
        print("Pretrained model loaded")
    else:
        print("No pretrained model found - training from scratch")

# ──────────────────────────────────────────────
# Data loaders
# ──────────────────────────────────────────────
train_data = DTU.DTUDelDataset(cfg, "train")
train_loader = DeepDT_dataloader.DataListLoader(
    train_data, cfg["batch_size"], shuffle=True, num_workers=cfg["num_workers"]
)

val_data = DTU.DTUDelDataset(cfg, "test")
val_loader = DeepDT_dataloader.DataListLoader(
    val_data, cfg["batch_size"], shuffle=False, num_workers=cfg["num_workers"]
)

# ──────────────────────────────────────────────
# Optimizer & loss weights
# ──────────────────────────────────────────────
optimizer = torch.optim.Adam(train_model.parameters(), lr=cfg.get("learning_rate", 0.001))
scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=cfg['epochs'], eta_min=1e-6)
weight_disp = cfg.get("weight_displacement", 0.4)
weight_pos = cfg.get("weight_position", 0.6)
print(f"Loss weights -> displacement: {weight_disp}, position(EMD): {weight_pos}")

# ──────────────────────────────────────────────
# Resume from checkpoint
# ──────────────────────────────────────────────
init_epoch = 0
best_loss = float('inf')
epoch_file = os.path.join(output_dir, "epoch.txt")
loss_file = os.path.join(output_dir, "best_loss.txt")

if os.path.exists(epoch_file):
    with open(epoch_file) as f:
        init_epoch = int(f.read().strip()) + 1
    print(f"Resuming from epoch {init_epoch}")
if os.path.exists(loss_file):
    with open(loss_file) as f:
        best_loss = float(f.read().strip())
    print(f"Best loss so far: {best_loss:.6f}")

# ──────────────────────────────────────────────
# History for graphs
# ──────────────────────────────────────────────
history = {
    'epoch': [],
    'train_loss': [],
    'train_disp_loss': [],
    'train_pos_loss': [],
    'val_loss': [],
    'val_disp_loss': [],
    'val_pos_loss': [],
}

graphs_dir = os.path.join(output_dir, "graphs")
models_dir = os.path.join(output_dir, "models")
viz_dir = os.path.join(output_dir, "visualizations")
os.makedirs(graphs_dir, exist_ok=True)
os.makedirs(models_dir, exist_ok=True)
os.makedirs(viz_dir, exist_ok=True)


# ──────────────────────────────────────────────
# Helper: empty CUDA cache safely
# ──────────────────────────────────────────────
def safe_empty_cache():
    if use_cuda:
        torch.cuda.empty_cache()


# ──────────────────────────────────────────────
# Helper: forward pass for a single data_list
# ──────────────────────────────────────────────
def forward_step(data_list):
    """Run forward pass. Handles batches by processing each sample and averaging losses."""
    all_denoised = []
    all_loss_d = []
    all_loss_p = []
    for data in data_list:
        data_dev = data.to(device)
        den, ld, lp = train_model.module(data_dev) if hasattr(train_model, 'module') else train_model(data_dev)
        all_denoised.append(den)
        all_loss_d.append(ld)
        all_loss_p.append(lp)
    # Average losses across the batch
    loss_d = torch.stack(all_loss_d).mean()
    loss_p = torch.stack(all_loss_p).mean()
    return all_denoised[-1], loss_d, loss_p


# ──────────────────────────────────────────────
# Helper: save loss graphs
# ──────────────────────────────────────────────
def save_graphs(epoch):
    epochs = history['epoch']

    fig, axes = plt.subplots(1, 3, figsize=(18, 5))

    # Total loss
    axes[0].plot(epochs, history['train_loss'], 'b-', label='Train')
    if history['val_loss']:
        axes[0].plot(epochs, history['val_loss'], 'r-', label='Val')
    axes[0].set_title('Total Loss')
    axes[0].set_xlabel('Epoch')
    axes[0].set_ylabel('Loss')
    axes[0].legend()
    axes[0].grid(True)

    # Displacement loss
    axes[1].plot(epochs, history['train_disp_loss'], 'b-', label='Train')
    if history['val_disp_loss']:
        axes[1].plot(epochs, history['val_disp_loss'], 'r-', label='Val')
    axes[1].set_title('Displacement Loss (L1)')
    axes[1].set_xlabel('Epoch')
    axes[1].set_ylabel('Loss')
    axes[1].legend()
    axes[1].grid(True)

    # Position loss
    axes[2].plot(epochs, history['train_pos_loss'], 'b-', label='Train')
    if history['val_pos_loss']:
        axes[2].plot(epochs, history['val_pos_loss'], 'r-', label='Val')
    axes[2].set_title('Position Loss (EMD)')
    axes[2].set_xlabel('Epoch')
    axes[2].set_ylabel('Loss')
    axes[2].legend()
    axes[2].grid(True)

    plt.tight_layout()
    plt.savefig(os.path.join(graphs_dir, f"loss_epoch_{epoch}.png"), dpi=120)
    # Also overwrite a "latest" graph for convenience
    plt.savefig(os.path.join(graphs_dir, "loss_latest.png"), dpi=120)
    plt.close(fig)


# ──────────────────────────────────────────────
# Helper: visualize a validation sample (clean / noisy / denoised)
# ──────────────────────────────────────────────
def visualize_val_sample(epoch):
    """Pick a random validation sample, denoise it, and save a 3-panel image."""
    if len(val_data) == 0:
        return

    train_model.eval()
    idx = random.randint(0, len(val_data) - 1)
    data = val_data[idx]

    with torch.no_grad():
        data_dev = data.to(device)
        model_fn = train_model.module if hasattr(train_model, 'module') else train_model
        denoised, _, _ = model_fn(data_dev)

    noisy_np = data.noisy_points.cpu().numpy() if torch.is_tensor(data.noisy_points) else data.noisy_points
    clean_np = data.clean_points.cpu().numpy() if torch.is_tensor(data.clean_points) else data.clean_points
    denoised_np = denoised.detach().cpu().numpy()

    # Subsample for faster rendering if too many points
    max_pts = 2048
    if len(noisy_np) > max_pts:
        sel = np.random.choice(len(noisy_np), max_pts, replace=False)
        noisy_np = noisy_np[sel]
        clean_np = clean_np[sel]
        denoised_np = denoised_np[sel]

    fig = plt.figure(figsize=(18, 6))

    titles = ['Clean', 'Noisy', 'Denoised']
    clouds = [clean_np, noisy_np, denoised_np]

    for i, (title, pts) in enumerate(zip(titles, clouds)):
        ax = fig.add_subplot(1, 3, i + 1, projection='3d')
        ax.scatter(pts[:, 0], pts[:, 1], pts[:, 2], s=1, alpha=0.6)
        ax.set_title(f'{title} (epoch {epoch})')
        ax.set_xlabel('X')
        ax.set_ylabel('Y')
        ax.set_zlabel('Z')
        # Uniform axis limits
        mid = pts.mean(axis=0)
        span = max(pts.max(axis=0) - pts.min(axis=0)) / 2 * 1.1
        ax.set_xlim(mid[0] - span, mid[0] + span)
        ax.set_ylim(mid[1] - span, mid[1] + span)
        ax.set_zlim(mid[2] - span, mid[2] + span)

    sample_name = data.data_name if data.data_name else f"sample_{idx}"
    plt.suptitle(f"Validation: {sample_name}", fontsize=14)
    plt.tight_layout()
    plt.savefig(os.path.join(viz_dir, f"val_epoch_{epoch}.png"), dpi=120)
    plt.savefig(os.path.join(viz_dir, "val_latest.png"), dpi=120)
    plt.close(fig)
    print(f"  Saved validation visualization for '{sample_name}'")


# ══════════════════════════════════════════════
# TRAINING LOOP
# ══════════════════════════════════════════════
print(f"\n{'='*60}")
print(f"Starting training from epoch {init_epoch} to {cfg['epochs'] - 1}")
print(f"Train samples: {len(train_data)}  |  Val samples: {len(val_data)}")
print(f"{'='*60}\n")

for epoch in range(init_epoch, cfg['epochs']):
    # -- TRAIN --
    train_model.train()
    epoch_disp = 0.0
    epoch_pos = 0.0
    epoch_total = 0.0
    n_batches = 0

    for batch_i, data_list in enumerate(train_loader):
        safe_empty_cache()
        optimizer.zero_grad()

        try:
            denoised, loss_d, loss_p = forward_step(data_list)
        except Exception as e:
            print(f"  [WARNING] Skipping batch {batch_i}: {e}")
            safe_empty_cache()
            continue

        loss = weight_disp * loss_d + weight_pos * loss_p
        loss.backward()
        torch.nn.utils.clip_grad_norm_(train_model.parameters(), max_norm=1.0)
        optimizer.step()

        ld = loss_d.detach().item()
        lp = loss_p.detach().item()
        lt = loss.detach().item()
        epoch_disp += ld
        epoch_pos += lp
        epoch_total += lt
        n_batches += 1

        if batch_i % max(1, len(train_loader) // 5) == 0:
            print(f"  Epoch {epoch} [{batch_i}/{len(train_loader)}]  "
                  f"loss={lt:.6f}  disp={ld:.6f}  pos={lp:.6f}")

        safe_empty_cache()

    if n_batches == 0:
        print(f"Epoch {epoch}: no batches completed - skipping")
        continue

    epoch_disp /= n_batches
    epoch_pos /= n_batches
    epoch_total /= n_batches

    # -- VALIDATION --
    train_model.eval()
    val_disp = 0.0
    val_pos = 0.0
    val_total = 0.0
    val_batches = 0

    with torch.no_grad():
        for data_list in val_loader:
            safe_empty_cache()
            try:
                _, loss_d, loss_p = forward_step(data_list)
            except Exception as e:
                print(f"  [WARNING] Val batch skip: {e}")
                safe_empty_cache()
                continue
            lt = (weight_disp * loss_d + weight_pos * loss_p).item()
            val_disp += loss_d.item()
            val_pos += loss_p.item()
            val_total += lt
            val_batches += 1
            safe_empty_cache()

    if val_batches > 0:
        val_disp /= val_batches
        val_pos /= val_batches
        val_total /= val_batches

    # -- Epoch summary --
    print(f"Epoch {epoch} | Train loss={epoch_total:.6f} (disp={epoch_disp:.6f}, pos={epoch_pos:.6f})"
          f" | Val loss={val_total:.6f} (disp={val_disp:.6f}, pos={val_pos:.6f})")

    # -- Record history --
    history['epoch'].append(epoch)
    history['train_loss'].append(epoch_total)
    history['train_disp_loss'].append(epoch_disp)
    history['train_pos_loss'].append(epoch_pos)
    history['val_loss'].append(val_total)
    history['val_disp_loss'].append(val_disp)
    history['val_pos_loss'].append(val_pos)

    # -- Save loss graph for this epoch --
    save_graphs(epoch)
    print(f"  Graph saved -> {graphs_dir}/loss_epoch_{epoch}.png")

    # -- Save model as model_<epoch>.pth --
    epoch_model_path = os.path.join(models_dir, f"model_{epoch}.pth")
    torch.save(train_model.state_dict(), epoch_model_path)
    print(f"  Model saved -> {epoch_model_path}")

    # -- Save best model --
    if epoch_total < best_loss:
        best_loss = epoch_total
        best_path = os.path.join(output_dir, "model_best.pth")
        torch.save(train_model.state_dict(), best_path)
        with open(loss_file, 'w') as f:
            f.write(str(best_loss))
        print(f"  * New best loss: {best_loss:.6f}")

    # -- Save latest checkpoint --
    torch.save(train_model.state_dict(), model_path)
    with open(epoch_file, 'w') as f:
        f.write(str(epoch))

    # -- Validation visualization --
    visualize_val_sample(epoch)

    # -- Step LR scheduler --
    scheduler.step()
    print(f"  LR: {scheduler.get_last_lr()[0]:.6f}")

    print()

# Save final history to CSV
history_path = os.path.join(output_dir, "training_history.csv")
with open(history_path, 'w') as f:
    f.write("epoch,train_loss,train_disp,train_pos,val_loss,val_disp,val_pos\n")
    for i in range(len(history['epoch'])):
        f.write(f"{history['epoch'][i]},{history['train_loss'][i]:.6f},"
                f"{history['train_disp_loss'][i]:.6f},{history['train_pos_loss'][i]:.6f},"
                f"{history['val_loss'][i]:.6f},{history['val_disp_loss'][i]:.6f},"
                f"{history['val_pos_loss'][i]:.6f}\n")
print(f"Training history saved -> {history_path}")
print("Training complete!")
