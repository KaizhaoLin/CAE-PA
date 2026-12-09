"""Prepare MELD features from MM-Align PKLs and official utterance CSVs."""

import pickle
import pandas as pd
import numpy as np
import torch
import argparse
from pathlib import Path
from transformers import RobertaTokenizer, RobertaModel
from tqdm import tqdm

def extract_roberta_features(text_list, model, tokenizer, device):
    model.eval()
    features = []
    batch_size = 32
    pbar = tqdm(total=len(text_list), desc="Extracting RoBERTa features", leave=False)
    for i in range(0, len(text_list), batch_size):
        batch_text = text_list[i:i+batch_size]
        inputs = tokenizer(batch_text, return_tensors="pt", padding=True, truncation=True, max_length=128).to(device)
        with torch.no_grad():
            outputs = model(**inputs)
            # Use mean pooling of the last hidden state
            attention_mask = inputs['attention_mask']
            last_hidden_state = outputs.last_hidden_state
            mask = attention_mask.unsqueeze(-1).expand(last_hidden_state.size()).float()
            sum_embeddings = torch.sum(last_hidden_state * mask, 1)
            sum_mask = torch.clamp(mask.sum(1), min=1e-9)
            mean_pooled = sum_embeddings / sum_mask
            features.append(mean_pooled.cpu().numpy())
        pbar.update(len(batch_text))
    pbar.close()
    return np.concatenate(features, axis=0)

def process_split(split, model, tokenizer, device, input_dir, metadata_dir, output_dir):
    print(f"\n--- Processing {split} split ---")
    csv_path = metadata_dir / f"{split}_sent_emo.csv"
    pkl_path = input_dir / f"{split}.pkl"
    output_path = output_dir / f"{split}.pkl"
    
    # Load text from CSV
    df = pd.read_csv(csv_path)
    # Map from normalized key to text
    text_dict = {}
    for _, row in df.iterrows():
        # CSV format is Dialogue_ID, Utterance_ID
        key = f"{row['Dialogue_ID']}_{row['Utterance_ID']}"
        text_dict[key] = str(row['Utterance'])
    
    # Load original features to get keys and audio/video
    with open(pkl_path, 'rb') as f:
        original_data = pickle.load(f)
    
    pkl_keys = list(original_data.keys())
    print(f"Original PKL sample key: {pkl_keys[0]}")
    
    # Text extraction list (must match PKL keys order)
    text_list = []
    for k in pkl_keys:
        # Normalize PKL key to match CSV format (remove 'dia'/'utt' prefixes if present)
        norm_key = str(k).replace('dia', '').replace('utt', '').replace('__', '_')
        if norm_key.startswith('_'): norm_key = norm_key[1:]
        
        if norm_key in text_dict:
            text_list.append(text_dict[norm_key])
        else:
            # Fallback for keys like '0_0' which already match
            if str(k) in text_dict:
                text_list.append(text_dict[str(k)])
            else:
                print(f"Warning: Could not find text for PKL key '{k}' (normalized: '{norm_key}')")
                text_list.append("") 

    # Extract all RoBERTa features
    text_features = extract_roberta_features(text_list, model, tokenizer, device)
    
    new_data = {}
    for i, key in enumerate(tqdm(pkl_keys, desc=f"Merging {split}")):
        sample = original_data[key]
        
        # Roberta text feature (768,)
        t_feat = text_features[i]
        
        # Robust Audio/Video feature handling
        a_raw = np.array(sample['audio_features'])
        v_raw = np.array(sample['video_features'])
        
        a_feat = a_raw.mean(axis=0) if a_raw.ndim > 1 else a_raw
        v_feat = v_raw.mean(axis=0) if v_raw.ndim > 1 else v_raw
        
        # Final concat: 768 + 32 + 2048 = 2848
        combined_feat = np.concatenate([t_feat, a_feat, v_feat], axis=-1)
        
        new_data[key] = {
            'text_features': t_feat,
            'audio_features': a_feat,
            'video_features': v_feat,
            'combined_features': combined_feat,
            'label': sample['label']
        }
        
    with open(output_path, 'xb') as f:
        pickle.dump(new_data, f)
    print(f"Saved to {output_path} (Final Dim: {combined_feat.shape[0]})")

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input-dir', type=Path, default=Path('data/MELD_original'),
                        help='Directory containing the original train/dev/test.pkl files from MM-Align')
    parser.add_argument('--metadata-dir', type=Path, default=Path('data/MELD_metadata'),
                        help='Directory containing official train/dev/test_sent_emo.csv files')
    parser.add_argument('--output-dir', type=Path, default=Path('data/MELD_features'),
                        help='Destination for the processed train/dev/test.pkl files')
    parser.add_argument('--model', default='roberta-base',
                        help='Hugging Face model name or local RoBERTa-base model directory')
    parser.add_argument('--device', choices=['cpu', 'cuda'],
                        default='cuda' if torch.cuda.is_available() else 'cpu')
    args = parser.parse_args()
    args.input_dir = args.input_dir.resolve()
    args.metadata_dir = args.metadata_dir.resolve()
    args.output_dir = args.output_dir.resolve()
    if args.input_dir == args.output_dir:
        parser.error('--output-dir must differ from --input-dir.')
    for split in ['train', 'dev', 'test']:
        for path in [args.input_dir / f'{split}.pkl',
                     args.metadata_dir / f'{split}_sent_emo.csv']:
            if not path.is_file():
                parser.error(f'Missing input file: {path}')
        output = args.output_dir / f'{split}.pkl'
        if output.exists():
            parser.error(f'Output already exists: {output}. Choose a different output directory.')
    if args.device == 'cuda' and not torch.cuda.is_available():
        parser.error('CUDA is unavailable; use --device cpu.')

    device = torch.device(args.device)
    print(f"Using device: {device}")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    print("Loading RoBERTa model and tokenizer...")
    tokenizer = RobertaTokenizer.from_pretrained(args.model)
    model = RobertaModel.from_pretrained(args.model).to(device)
    for split in ['train', 'dev', 'test']:
        process_split(split, model, tokenizer, device,
                      args.input_dir, args.metadata_dir, args.output_dir)


if __name__ == "__main__":
    main()
