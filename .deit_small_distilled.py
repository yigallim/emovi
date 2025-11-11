import os
from tqdm import tqdm
from torch.utils.data import ConcatDataset
from torch.utils.data import DataLoader

from utils.dataset import build_dataset_splits
from utils.constant import AFFECTNET_ROOT, ELDER_REACT_ROOT, FERPLUS_ROOT, RAFDB_ROOT
import output.dataset as od

def main():
    # !! DEBUG_MODE INFO: THIS IS VERY USEFUL, DONT SET FALSE, ITS USED FOR LIMITING DATASET SIZE, WITH DEBUG_LIMIT
    DEBUG_MODE = True
    # !! DEBUG_LIMIT INFO: FOR DEBUGGING PURPOSE, JUST SET < 100, 
    # !! DEBUG_LIMIT INFO: FOR ACTUAL TRAINING SET THIS TO 2000 - 3000 (Recommend 2000 to save time, and more balanced class)
    DEBUG_LIMIT = (2000, 2000, 1000)
    DEBUG_EPOCHS = 150
    BATCH_SIZE = 128
    NUM_WORKERS = 4
    MODEL_NAME = "deit_small_distilled_patch16_224"

    affectnet_train, affectnet_valid, affectnet_test = build_dataset_splits(
        root_dir=AFFECTNET_ROOT, debug=DEBUG_MODE, debug_limit=DEBUG_LIMIT
    )
    ferplus_train,   ferplus_valid,   ferplus_test   = build_dataset_splits(
        root_dir=FERPLUS_ROOT, debug=DEBUG_MODE, debug_limit=DEBUG_LIMIT
    )
    rafdb_train,     rafdb_valid,     rafdb_test     = build_dataset_splits(
        root_dir=RAFDB_ROOT, debug=DEBUG_MODE, debug_limit=DEBUG_LIMIT
    )
    elder_react_train, elder_react_valid, elder_react_test = build_dataset_splits(
        root_dir=ELDER_REACT_ROOT, debug=DEBUG_MODE, debug_limit=DEBUG_LIMIT
    )
    full_train = ConcatDataset([affectnet_train, ferplus_train, rafdb_train, elder_react_train])
    full_valid = ConcatDataset([affectnet_valid, ferplus_valid, rafdb_valid, elder_react_valid])
    full_test  = ConcatDataset([affectnet_test,  ferplus_test,  rafdb_test,  elder_react_test])

    dataset_splits = {
        "AffectNet": (affectnet_train, affectnet_valid, affectnet_test),
        "FERPlus": (ferplus_train, ferplus_valid, ferplus_test),
        "RAF-DB": (rafdb_train, rafdb_valid, rafdb_test),
        "Elder-React": (elder_react_train, elder_react_valid, elder_react_test)
    }

    summary_df, class_dfs = od.summarize_datasets(dataset_splits)
    paper_table = od.build_breakdowns_table(dataset_splits, include_combined=True)

    print("\n=== Summary of Datasets ===")
    print(summary_df)

    print("\n=== Class Distribution: FULL (Combined) ===")
    print(class_dfs["FULL (Combined)"])

    print("\n=== Breakdowns ===")
    print(paper_table)
    
    train_loader = DataLoader(full_train, batch_size=BATCH_SIZE, shuffle=True, num_workers=NUM_WORKERS)
    valid_loader = DataLoader(full_valid, batch_size=BATCH_SIZE, shuffle=False, num_workers=NUM_WORKERS)
    test_loader  = DataLoader(full_test,  batch_size=BATCH_SIZE, shuffle=False, num_workers=NUM_WORKERS)

    train_image, train_label = next(iter(train_loader))
    print(f"\nTrain batch: Image shape {train_image.shape}, Label shape {train_label.shape}")
    val_image, val_label = next(iter(valid_loader))
    print(f"Validation batch: Image shape {val_image.shape}, Label shape {val_label.shape}")
    test_image, test_label = next(iter(test_loader))
    print(f"Test batch: Image shape {test_image.shape}, Label shape {test_label.shape}")

    import timm
    import torch
    import torch.nn as nn
    import torch.optim as optim
    import torch.optim.lr_scheduler as lr_scheduler
    from torchsummary import summary
    from utils.constant import IMG_SIZE, SAVED_MODELS_PATH

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")
    device_str = str(device)

    model_path = os.path.join(SAVED_MODELS_PATH, MODEL_NAME, MODEL_NAME + ".pth")
    os.makedirs(os.path.dirname(model_path), exist_ok=True)

    # Load model
    if os.path.exists(model_path):
        print("Loading model from local path:", model_path)
        model = timm.create_model(MODEL_NAME, pretrained=False, num_classes=7, img_size=112)
        model.load_state_dict(torch.load(model_path))
    else:
        print("Downloading model from timm and saving to:", model_path)
        model = timm.create_model(MODEL_NAME, pretrained=True, num_classes=7, img_size=112)
        torch.save(model.state_dict(), model_path)

    model.to(device)
    summary(model, (3, IMG_SIZE, IMG_SIZE), device=device_str)
    model.eval()

    base_training_dir = os.path.join(os.getcwd(), "training", MODEL_NAME)
    os.makedirs(base_training_dir, exist_ok=True)
    checkpoint_path   = os.path.join(base_training_dir, "checkpoints.pth")
    best_model_path   = os.path.join(base_training_dir, "best_model.pth")

    criterion = nn.CrossEntropyLoss()
    optimizer = optim.AdamW(model.parameters(), lr=1e-4, weight_decay=1e-4)
    scheduler = lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=0.1, patience=5)
    scaler = torch.amp.GradScaler('cuda')

    start_epoch = 0
    best_acc = 0.0

    train_losses, val_losses = [], []
    train_accs, val_accs = [], []

    if os.path.exists(checkpoint_path):
        checkpoint = torch.load(checkpoint_path, map_location=device)
        model.load_state_dict(checkpoint['model_state_dict'])
        optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        start_epoch = checkpoint['epoch'] + 1
        best_acc = checkpoint['best_acc']
        train_losses = checkpoint.get('train_losses', [])
        val_losses = checkpoint.get('val_losses', [])
        train_accs = checkpoint.get('train_accs', [])
        val_accs = checkpoint.get('val_accs', [])

        print(f"Resumed training from epoch {start_epoch} with best accuracy {best_acc:.2f}%")

    patience = 15
    epochs_no_improve = 0
    DEFAULT_EPOCHS = 150
    num_epochs = DEBUG_EPOCHS if DEBUG_MODE else DEFAULT_EPOCHS

    last_checkpoint_path = checkpoint_path

    for epoch in range(start_epoch, num_epochs):
        # Training Phase
        model.train()
        running_loss = 0.0
        correct = 0
        total = 0
        
        train_progress = tqdm(train_loader, desc=f"Epoch {epoch+1}/{num_epochs} [Training]")
        for imgs, labels in train_progress:
            imgs, labels = imgs.to(device), labels.to(device)
            optimizer.zero_grad()
            with torch.amp.autocast('cuda'):
                outputs = model(imgs)
                loss = criterion(outputs, labels)
            if torch.isnan(loss):
                print(f"NaN loss detected at epoch {epoch+1}. Skipping batch.")
                continue
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            running_loss += loss.item()
            _, predicted = torch.max(outputs, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()
            train_progress.set_postfix({'loss': running_loss / (len(train_progress) + 1)})

        train_loss = running_loss / len(train_loader)
        train_acc = 100 * correct / total
        train_losses.append(train_loss)
        train_accs.append(train_acc)

        # Validation Phase
        model.eval()
        val_running_loss = 0.0
        val_correct = 0
        val_total = 0
        
        val_progress = tqdm(valid_loader, desc=f"Epoch {epoch+1}/{num_epochs} [Validation]")
        with torch.no_grad():
            for images, labels in val_progress:
                images, labels = images.to(device), labels.to(device)
                outputs = model(images)
                loss = criterion(outputs, labels)
                val_running_loss += loss.item()
                _, predicted = torch.max(outputs, 1)
                val_total += labels.size(0)
                val_correct += (predicted == labels).sum().item()
                val_progress.set_postfix({'loss': val_running_loss / (len(val_progress) + 1)})

        val_loss = val_running_loss / len(valid_loader)
        val_acc = 100 * val_correct / val_total
        val_losses.append(val_loss)
        val_accs.append(val_acc)

        print(f"Epoch [{epoch+1}/{num_epochs}]")
        print(f"  Train Loss: {train_loss:.4f}, Train Acc: {train_acc:.2f}%")
        print(f"  Val   Loss: {val_loss:.4f}, Val   Acc: {val_acc:.2f}%")

        checkpoint = {
            'epoch': epoch,
            'model_state_dict': model.state_dict(),
            'optimizer_state_dict': optimizer.state_dict(),
            'best_acc': best_acc,
            'train_losses': train_losses,
            'val_losses': val_losses,
            'train_accs': train_accs,
            'val_accs': val_accs
        }
        torch.save(checkpoint, last_checkpoint_path)

        # Save best model
        if val_acc > best_acc:
            best_acc = val_acc
            epochs_no_improve = 0
            torch.save(model.state_dict(), best_model_path)
            print(f"New best model saved with Val Acc: {best_acc:.2f}%")
        else:
            epochs_no_improve += 1
            print(f"No improvement for {epochs_no_improve} epoch(s).")
            if epochs_no_improve >= patience:
                print("Early stopping triggered.")
                break

        scheduler.step(val_loss)

if __name__ == "__main__":
    main()