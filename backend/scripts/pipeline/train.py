import os
import torch
from torch.optim import AdamW
from transformers import DistilBertTokenizer, get_linear_schedule_with_warmup
from scripts.data_processing import load_data, create_data_loaders
from scripts.transformers import SentimentClassifier, train_epoch, eval_model, save_model
from scripts.evaluation import plot_metrics_history

def run_train(use_huggingface=True, sample_size=None, output_dir="backend/models/sentiment", epochs=10, batch_size=16, max_length=128, learning_rate=2e-5):
    os.makedirs(output_dir, exist_ok=True)
    os.makedirs(os.path.join(output_dir, "results"), exist_ok=True)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    tokenizer = DistilBertTokenizer.from_pretrained('distilbert-base-uncased')
    train_df, test_df = load_data(use_huggingface=use_huggingface, sample_size=sample_size)
    train_loader, val_loader, _ = create_data_loaders(train_df, test_df, tokenizer, batch_size=batch_size, max_length=max_length)
    model = SentimentClassifier(n_classes=3).to(device)
    optimizer = AdamW(model.parameters(), lr=learning_rate)
    total_steps = len(train_loader) * epochs
    scheduler = get_linear_schedule_with_warmup(optimizer, num_warmup_steps=0, num_training_steps=total_steps)
    best_accuracy = 0
    history = {'train_loss': [], 'train_acc': [], 'val_loss': [], 'val_acc': []}
    for _ in range(epochs):
        print(f"\nEpoch {_+1}/{epochs}:")
        train_loss, train_acc = train_epoch(model, train_loader, optimizer, device, scheduler)
        val_loss, val_acc, _, _ = eval_model(model, val_loader, device)
        history['train_loss'].append(train_loss); history['train_acc'].append(train_acc)
        history['val_loss'].append(val_loss); history['val_acc'].append(val_acc)
        if val_acc > best_accuracy:
            best_accuracy = val_acc
            torch.save(model.state_dict(), os.path.join(output_dir, "best_model.pt"))
    save_model(model, tokenizer, output_dir)
    fig = plot_metrics_history(history); fig.savefig(os.path.join(output_dir, "results", "training_history.png"))
    return {"best_val_acc": float(best_accuracy)}