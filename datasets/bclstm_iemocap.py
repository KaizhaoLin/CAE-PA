import pickle
import torch
import numpy as np
from torch.utils.data import Dataset
from torch.nn.utils.rnn import pad_sequence
import random

class IEMOCAPDataset(Dataset):
    def __init__(self, path='IEMOCAP_features/IEMOCAP_features_raw.pkl', split='train', valid_ratio=0.1):
        print(f"Loading IEMOCAP {split} data from {path}...")
        
        try:
            with open(path, 'rb') as f:
                # 0:videoIDs, 1:videoSpeakers, 2:videoLabels, 3:videoText, 
                # 4:videoAudio, 5:videoVisual, 6:videoSentence, 7:trainVid, 8:testVid
                data = pickle.load(f, encoding='latin1')
        except Exception as e:
            print(f"Error loading file: {e}")
            raise e

        self.videoIDs = data[0]
        self.videoLabels = data[2]
        self.videoText = data[3]
        self.videoAudio = data[4]
        self.videoVisual = data[5]
        self.trainVid = sorted(list(data[7]))
        self.testVid = sorted(list(data[8]))
        
        # Split Train/Valid
        # Fix seed for consistent split
        random.seed(42)
        random.shuffle(self.trainVid)
        val_size = int(len(self.trainVid) * valid_ratio)
        
        if split == 'test':
            self.target_vids = self.testVid
        elif split == 'valid':
            self.target_vids = self.trainVid[:val_size]
        else: # train
            self.target_vids = self.trainVid[val_size:]
            
        self.features = []
        self.labels = []
        self.vid_indices = [] # Keep track of which dialogue each sample belongs to
        
        self.process_data()

    def process_data(self):
        # Define Mapping
        # Source: {'hap':0, 'sad':1, 'neu':2, 'ang':3, 'exc':4, 'fru':5}
        # Target: 0:Neutral, 1:Sad, 2:Angry, 3:Happy (Merge 0 & 4)
        # Drop: 5 (Fru)
        
        label_map = {
            0: 3, # Hap -> Happy
            1: 1, # Sad -> Sad
            2: 0, # Neu -> Neutral
            3: 2, # Ang -> Angry
            4: 3, # Exc -> Happy
            5: None # Fru -> Drop
        }

        # Iterate over allowed Dialogues
        for vid in self.target_vids:
            if vid not in self.videoLabels: continue
            
            raw_labs = self.videoLabels[vid]
            feat_t = self.videoText[vid]   
            feat_a = self.videoAudio[vid]  
            feat_v = self.videoVisual[vid] 
            
            seq_len = len(raw_labs)
            
            d_features = []
            d_labels = []
            
            for i in range(seq_len):
                l_raw = raw_labs[i]
                target_l = label_map.get(l_raw, None)
                
                if target_l is None:
                    target_l = -1
                
                # Features
                ft = torch.tensor(feat_t[i], dtype=torch.float)
                fa = torch.tensor(feat_a[i], dtype=torch.float)
                fv = torch.tensor(feat_v[i], dtype=torch.float)
                
                # Safety checks
                if ft.dim() == 0: ft = torch.zeros(100)
                if fa.dim() == 0: fa = torch.zeros(100)
                if fv.dim() == 0: fv = torch.zeros(512)
                
                # Concatenate: 100 + 100 + 512 = 712
                f_cat = torch.cat([ft, fa, fv], dim=-1)
                d_features.append(f_cat)
                
                # Append Mapped Label
                d_labels.append(target_l)
            
            if len(d_features) > 0:
                # Add Dialogue as a single sample
                self.features.append(torch.stack(d_features)) # (Seq, 712)
                self.labels.append(torch.tensor(d_labels, dtype=torch.long)) # (Seq,)
                self.vid_indices.append(vid)
        
        # Initialize sample_mask to all True (default)
        self.sample_masks = [torch.ones(len(l), dtype=torch.bool) for l in self.labels]

    def apply_sampling_mask(self, imbalance_ratio):
        """
        Generates a mask to simulate long-tail distribution without breaking dialogue context.
        """
        if imbalance_ratio <= 1.0:
            print(f"IR={imbalance_ratio}: Using full dataset.")
            self.sample_masks = [torch.ones(len(l), dtype=torch.bool) for l in self.labels]
            return

        print(f"Applying Sampling Mask for IR={imbalance_ratio}...")
        
        # 1. Collect all labels and addresses
        all_labels = []
        address_book = [] # (diag_idx, utt_idx)
        
        for d_idx, label_seq in enumerate(self.labels):
            for u_idx, lbl in enumerate(label_seq):
                # Only consider valid labels for sampling stats (ignore -1)
                if lbl.item() != -1:
                    all_labels.append(lbl.item())
                    address_book.append((d_idx, u_idx))
        
        # 2. Decide who to keep (Flattened Logic)
        indices_by_label = {}
        for flat_idx, label in enumerate(all_labels):
            if label not in indices_by_label: indices_by_label[label] = []
            indices_by_label[label].append(flat_idx)
            
        sorted_classes = sorted(indices_by_label.keys(), key=lambda k: len(indices_by_label[k]), reverse=True)
        max_count = len(indices_by_label[sorted_classes[0]])
        num_classes = len(sorted_classes)
        
        kept_flat_indices = set()
        
        for i, label in enumerate(sorted_classes):
            if num_classes > 1:
                ratio_pow = i / (num_classes - 1)
                target_count = int(max_count * (1.0 / imbalance_ratio) ** ratio_pow)
            else:
                target_count = max_count
            
            curr_indices = indices_by_label[label]
            random.shuffle(curr_indices)
            keep_count = max(1, min(len(curr_indices), target_count))
            
            kept_flat_indices.update(curr_indices[:keep_count])
            print(f"  Class {label}: Original {len(curr_indices)} -> Kept {keep_count}")
            
        # 3. Build Mask Table
        # Reset masks to False (assume dropped unless kept)
        # Note: We must handle -1 labels. Should they be masked? 
        # Usually -1 is already masked by padding mask logic, but let's be consistent.
        # Initialize with False for valid labels, True/False for -1? 
        # Let's Init False.
        
        new_masks = [torch.zeros(len(l), dtype=torch.bool) for l in self.labels]
        
        for flat_idx in kept_flat_indices:
            d_idx, u_idx = address_book[flat_idx]
            new_masks[d_idx][u_idx] = True
            
        self.sample_masks = new_masks
        print("Sampling mask applied.")

    def __getitem__(self, index):
        # Return: Features (Seq, D), Labels (Seq,), SeqLen, SampleMask (Seq,)
        feat = self.features[index]
        label = self.labels[index]
        mask = self.sample_masks[index]
        seq_len = feat.size(0)
        return feat, label, seq_len, mask

    def __len__(self):
        return len(self.features)

    def collate_fn(self, batch):
        features = [x[0] for x in batch]
        labels = [x[1] for x in batch]
        seq_lens = [x[2] for x in batch]
        masks = [x[3] for x in batch]
        
        # Pad features: (MaxSeq, Batch, D)
        features_padded = pad_sequence(features) 
        
        # Pad Labels: (Batch, MaxSeq)
        labels_padded = pad_sequence(labels, batch_first=True, padding_value=-1)
        
        # Pad Masks: (Batch, MaxSeq) - Pad with False (ignore padding)
        masks_padded = pad_sequence(masks, batch_first=True, padding_value=False)
        
        # Create Padding umask (Batch, MaxSeq)
        batch_size = len(batch)
        max_len = features_padded.size(0)
        padding_umask = torch.zeros(batch_size, max_len)
        
        for i, sl in enumerate(seq_lens):
            padding_umask[i, :sl] = 1
            
        # Final Umask = PaddingMask * ValidLabelMask * SamplingMask
        # ValidLabelMask: Ignore -1 labels (Frustrated)
        valid_label_mask = (labels_padded != -1).float()
        
        # SamplingMask: Ignore dropped head samples
        sampling_mask = masks_padded.float()
        
        # Combine
        final_umask = padding_umask * valid_label_mask * sampling_mask
        
        # Replace -1 with 0 in labels to avoid indexing errors
        labels_padded[labels_padded == -1] = 0
            
        return features_padded, labels_padded, final_umask
