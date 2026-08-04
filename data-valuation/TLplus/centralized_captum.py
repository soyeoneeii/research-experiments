# ---- Basic Imports ----
import glob
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import ConcatDataset

from captum.influence import TracInCPFast

# ---- Custom Imports ----
from centralized import CNN
from core.data import NodeDataLoader, OrchestratorDataLoader
from tracin_pytorch.tracincp_fast_distributed import _load_flexible_state_dict

# ---- CONSTANT ----
CHECKPOINT_DIR = "checkpoints/TL++_base_20260804_111844"
NUM_CLASSES = 3
BATCH_SIZE = 256


device = torch.device("cpu")
model = CNN(num_classes=NUM_CLASSES).to(device)
model.eval()


# Train Data
node_datasets = [
    NodeDataLoader(class_id=1, augment=False),
    NodeDataLoader(class_id=2, augment=False),
    NodeDataLoader(class_id=3, augment=False),
]
train_dataset = ConcatDataset(node_datasets)
node_sizes = [len(ds) for ds in node_datasets] # 노드별 경계값을 비교하고 싶을 때 TL이랑 비교하려고


# Test Data
test_dataset = OrchestratorDataLoader(num_classes=NUM_CLASSES)
test_images = []
test_labels = []
for batch_imgs, batch_labels in test_dataset:
    test_images.append(batch_imgs)
    test_labels.append(batch_labels)
test_images = torch.cat(test_images, dim=0).to(device)   # [3000, 3, 32, 32]
test_labels = torch.cat(test_labels, dim=0).to(device)   # [3000]

print(f"test_dataset size: {len(test_dataset)}")
print(f"test_images: {test_images.shape}, test_labels: {test_labels.shape}")


# Checkpoint
checkpoints = sorted(glob.glob(f"{CHECKPOINT_DIR}/epoch_*.pt"))
assert checkpoints, f"No checkpoints found in {CHECKPOINT_DIR}"
print(f"checkpoints: {len(checkpoints)}")


# ---- captum.influence TracInCPFast library ----

# TracInCPFast 객체 생성
tracin = TracInCPFast(
    model=model,
    final_fc_layer=model.fc2,
    train_dataset=train_dataset,
    checkpoints=checkpoints,
    checkpoints_load_func=_load_flexible_state_dict,
    loss_fn=nn.CrossEntropyLoss(reduction="sum"),
    batch_size=BATCH_SIZE,
    vectorize=False,
)

# Computing TracIn influence
print("Computing TracIn influence using Captum library")

# score matrix
score_matrix = tracin.influence((test_images, test_labels), show_progress=True)    # [N_test, N_train]
print(f"score_matrix_shape: {tuple(score_matrix.shape)}")

# score per sample
sample_scores = score_matrix.sum(dim=0)
print(f"sample_scores shape: {tuple(sample_scores.shape)}")

# score per node
offset = 0
for i, n in enumerate(node_sizes):
    node_score = sample_scores[offset:offset + n].sum().item()
    print(f"  Node {i+1}: {node_score:.6f}")
    offset += n


# save
save_path = f"{CHECKPOINT_DIR}/captum_sample_scores.csv"
np.savetxt(save_path, sample_scores.cpu().numpy(), fmt='%.10e')
print(f"✓ captum sample_scores saved: {save_path}")