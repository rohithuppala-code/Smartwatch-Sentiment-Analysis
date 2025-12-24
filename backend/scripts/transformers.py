import torch
import torch.nn as nn
from transformers import DistilBertModel
import numpy as np
from tqdm import tqdm

class SentimentClassifier(nn.Module):
    def __init__(self, n_classes=3):
        super(SentimentClassifier, self).__init__()
        self.distilbert = DistilBertModel.from_pretrained('distilbert-base-uncased')
        self.drop = nn.Dropout(p=0.3)
        self.out = nn.Linear(self.distilbert.config.hidden_size, n_classes)
    def forward(self, input_ids, attention_mask):
        outputs = self.distilbert(input_ids=input_ids, attention_mask=attention_mask)
        pooled_output = outputs.last_hidden_state[:, 0]
        output = self.drop(pooled_output)
        return self.out(output)

def train_epoch(model, data_loader, optimizer, device, scheduler=None):
    model.train()
    losses = []
    correct_predictions = 0
    total_predictions = 0
    pbar = tqdm(data_loader, desc="Training", leave=True)
    for batch in pbar:
        input_ids = batch['input_ids'].to(device)
        attention_mask = batch['attention_mask'].to(device)
        targets = batch['targets'].to(device)
        optimizer.zero_grad()
        outputs = model(input_ids=input_ids, attention_mask=attention_mask)
        loss_fn = nn.CrossEntropyLoss()
        loss = loss_fn(outputs, targets)
        _, preds = torch.max(outputs, dim=1)
        correct_predictions += torch.sum(preds == targets)
        total_predictions += targets.shape[0]
        losses.append(loss.item())
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()
        if scheduler:
            scheduler.step()
        train_acc = (preds == targets).float().mean().item()
        pbar.set_postfix(loss=loss.item(), train_acc=train_acc)
    epoch_acc = correct_predictions.item() / total_predictions
    return np.mean(losses), epoch_acc

def eval_model(model, data_loader, device):
    model.eval()
    losses = []
    correct_predictions = 0
    total_predictions = 0
    all_predictions = []
    all_targets = []

    pbar = tqdm(data_loader, desc="Evaluating", leave=True)
    with torch.no_grad():
        for batch in pbar:
            input_ids = batch['input_ids'].to(device)
            attention_mask = batch['attention_mask'].to(device)
            targets = batch['targets'].to(device)

            outputs = model(input_ids=input_ids, attention_mask=attention_mask)
            loss_fn = nn.CrossEntropyLoss()
            loss = loss_fn(outputs, targets)

            _, preds = torch.max(outputs, dim=1)
            correct_predictions += torch.sum(preds == targets)
            total_predictions += targets.shape[0]
            losses.append(loss.item())

            all_predictions.extend(preds.cpu().numpy())
            all_targets.extend(targets.cpu().numpy())

            train_acc = (preds == targets).float().mean().item()
            pbar.set_postfix(loss=loss.item(), train_acc=train_acc)

    epoch_acc = correct_predictions.item() / total_predictions
    return np.mean(losses), epoch_acc, all_predictions, all_targets

def save_model(model, tokenizer, output_dir):
    import os
    os.makedirs(output_dir, exist_ok=True)
    torch.save(model.state_dict(), f"{output_dir}/pytorch_model.bin")
    tokenizer.save_pretrained(output_dir)

