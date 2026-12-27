import os
import torch
from torch.utils.data import DataLoader
from torch.optim import AdamW
from dataset import create_recgpt_samples, RecGPTDataset
from model import get_recgpt_model
from evaluate import evaluate_generation

def main():
    device = torch.device("cpu")
    data_path = os.path.join("data", "u.data")
    item_path = os.path.join("data", "u.item")
    
    print("Loading MovieLens 100K samples and formatting RecGPT generative prompts...")
    all_samples = create_recgpt_samples(data_path, item_path, max_history=5, max_samples=400)
    
    split_idx = int(0.8 * len(all_samples))
    train_samples = all_samples[:split_idx]
    test_samples = all_samples[split_idx:]
    print(f"Total samples: {len(all_samples)} (Train: {len(train_samples)}, Test: {len(test_samples)})")
    
    print("Initializing DistilGPT-2 with LoRA adaptation...")
    model, tokenizer = get_recgpt_model("distilgpt2")
    model.to(device)
    model.print_trainable_parameters()
    
    train_dataset = RecGPTDataset(train_samples, tokenizer)
    train_loader = DataLoader(train_dataset, batch_size=8, shuffle=True)
    
    optimizer = AdamW(model.parameters(), lr=1e-3)
    epochs = 3
    
    print("\nStarting LoRA Fine-Tuning...")
    for epoch in range(1, epochs + 1):
        model.train()
        total_loss = 0.0
        for batch in train_loader:
            optimizer.zero_grad()
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            labels = batch["labels"].to(device)
            
            outputs = model(input_ids=input_ids, attention_mask=attention_mask, labels=labels)
            loss = outputs.loss
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
            
        avg_loss = total_loss / len(train_loader)
        print(f"Epoch {epoch}/{epochs} - Loss: {avg_loss:.4f}")
        
    os.makedirs("checkpoints/recgpt_lora", exist_ok=True)
    model.save_pretrained("checkpoints/recgpt_lora")
    tokenizer.save_pretrained("checkpoints/recgpt_lora")
    print("LoRA weights saved successfully to checkpoints/recgpt_lora")
    
    eval_subset = test_samples[:20]
    evaluate_generation(model, tokenizer, eval_subset, device)

if __name__ == '__main__':
    main()
