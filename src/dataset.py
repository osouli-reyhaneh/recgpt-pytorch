import pandas as pd
import torch
from torch.utils.data import Dataset

def load_movie_titles(item_path):
    titles = {}
    with open(item_path, 'r', encoding='ISO-8859-1') as f:
        for line in f:
            parts = line.strip().split('|')
            if len(parts) >= 2:
                movie_id = int(parts[0])
                title = parts[1]
                titles[movie_id] = title
    return titles

def create_recgpt_samples(data_path, item_path, max_history=5, max_samples=400):
    titles = load_movie_titles(item_path)
    df = pd.read_csv(data_path, sep='\t', names=['user_id', 'item_id', 'rating', 'timestamp'])
    df = df[df['rating'] >= 4].sort_values(by=['user_id', 'timestamp'])
    
    samples = []
    for user_id, group in df.groupby('user_id'):
        movie_ids = group['item_id'].tolist()
        if len(movie_ids) < 3:
            continue
        for i in range(1, len(movie_ids)):
            start_idx = max(0, i - max_history)
            history = [titles.get(mid, f"Movie_{mid}") for mid in movie_ids[start_idx:i]]
            target = titles.get(movie_ids[i], f"Movie_{movie_ids[i]}")
            
            history_str = " -> ".join(history)
            prompt = f"User watch history: {history_str} -> Next movie to watch: "
            full_text = prompt + target + "<|endoftext|>"
            
            samples.append({
                "prompt": prompt,
                "target": target,
                "full_text": full_text
            })
            if len(samples) >= max_samples:
                break
        if len(samples) >= max_samples:
            break
            
    return samples

class RecGPTDataset(Dataset):
    def __init__(self, samples, tokenizer, max_length=128):
        self.samples = samples
        self.tokenizer = tokenizer
        self.max_length = max_length

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        item = self.samples[idx]
        full_enc = self.tokenizer(
            item["full_text"],
            max_length=self.max_length,
            truncation=True,
            padding="max_length",
            return_tensors="pt"
        )
        
        prompt_enc = self.tokenizer(
            item["prompt"],
            max_length=self.max_length,
            truncation=True,
            return_tensors="pt"
        )
        
        input_ids = full_enc["input_ids"].squeeze(0)
        attention_mask = full_enc["attention_mask"].squeeze(0)
        labels = input_ids.clone()
        
        # „«”ò ò—œ‰ »Œ‘ Å—«„Å  œ— „Õ«”»Â Loss ›ﬁÿ »—«Ì Ì«œêÌ—Ì »Œ‘ Œ—ÊÃÌ
        prompt_len = min(prompt_enc["input_ids"].size(1), self.max_length)
        labels[:prompt_len] = -100
        labels[attention_mask == 0] = -100
        
        return {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "labels": labels
        }
