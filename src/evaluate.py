import torch
from tqdm import tqdm

def evaluate_generation(model, tokenizer, test_samples, device, max_new_tokens=15):
    model.eval()
    correct = 0
    total = len(test_samples)
    
    print(f"\nEvaluating {total} generative recommendation samples...")
    with torch.no_grad():
        for sample in tqdm(test_samples, desc="Evaluating"):
            prompt = sample["prompt"]
            target = sample["target"].strip().lower()
            
            inputs = tokenizer(prompt, return_tensors="pt", truncation=True, max_length=128).to(device)
            output_tokens = model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                pad_token_id=tokenizer.eos_token_id,
                do_sample=False
            )
            
            generated_text = tokenizer.decode(output_tokens[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True).strip().lower()
            
            if target in generated_text or generated_text in target:
                correct += 1
                
    accuracy = correct / total if total > 0 else 0.0
    print(f"\nGenerative Match Accuracy: {accuracy:.4f} ({correct}/{total})")
    return accuracy
