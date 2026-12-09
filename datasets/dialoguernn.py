# Portions adapted from https://github.com/declare-lab/conv-emotion.
# Copyright (c) 2019 MLURG. Upstream portions are licensed under the MIT License.
# Modified for CAE-PA; see THIRD_PARTY_NOTICES.md for the full upstream notice.

import torch
from torch.utils.data import Dataset
from torch.nn.utils.rnn import pad_sequence
import pickle
import pandas as pd
import random

class MELDDataset(Dataset):

    def __init__(self, path, classify, train=True):
        (self.videoIDs, self.videoSpeakers, self.emotion_labels, self.videoText, 
         self.videoAudio, self.videoSentence, self.trainVid, 
         self.testVid, self.sentiment_labels) = pickle.load(open(path, 'rb'))
        
        if classify == 'emotion':
            self.videoLabels = self.emotion_labels
        else:
            self.videoLabels = self.sentiment_labels
        '''
        emotion_label_mapping = {'neutral': 0, 'surprise': 1, 'fear': 2, 'sadness': 3, 'joy': 4, 'disgust': 5, 'anger':6}
        setiment_label_mapping = {'neutral': 0, 'positive': 1, 'negative': 2}
        '''
        self.keys = [x for x in (self.trainVid if train else self.testVid)]

        self.len = len(self.keys)

    def __getitem__(self, index):
        vid = self.keys[index]
        return (torch.FloatTensor(self.videoText[vid]), 
                torch.FloatTensor(self.videoAudio[vid]), 
                torch.FloatTensor(self.videoSpeakers[vid]), 
                torch.FloatTensor([1]*len(self.videoLabels[vid])), 
                torch.LongTensor(self.videoLabels[vid]), 
                vid)

    def __len__(self):
        return self.len

    def collate_fn(self, data):
        dat = pd.DataFrame(data)
        return [pad_sequence(dat[i]) if i<3 else pad_sequence(dat[i], True) if i<5 else dat[i].tolist() for i in dat]

class AlignedMELDDataset(Dataset):

    def __init__(self, data_path, embed_path=None, split='train'):
        print(f"Loading MELD {split} data from {data_path}...")
        
        self.embedding_matrix = None
        if embed_path is not None:
            if isinstance(embed_path, torch.Tensor):
                self.embedding_matrix = embed_path
            else:
                with open(embed_path, 'rb') as f:
                    self.embedding_matrix = torch.FloatTensor(pickle.load(f))
        
        file_path = f"{data_path}/{split}.pkl"
        with open(file_path, 'rb') as f:
            self.data_dict = pickle.load(f)
            
        self.keys = list(self.data_dict.keys())
        self.len = len(self.keys)

    def apply_sampling_mask(self, imbalance_ratio):
        """
        Filters self.keys to simulate long-tail distribution.
        """
        if imbalance_ratio <= 1.0:
            print(f"IR={imbalance_ratio}: Using full dataset.")
            return

        print(f"Applying Sampling Mask for IR={imbalance_ratio}...")
        
        # 1. Collect all labels
        keys_by_label = {}
        for key in self.keys:
            label = self.data_dict[key]['label']
            if label not in keys_by_label: keys_by_label[label] = []
            keys_by_label[label].append(key)
            
        # 2. Sort classes by count (Head -> Tail)
        sorted_classes = sorted(keys_by_label.keys(), key=lambda k: len(keys_by_label[k]), reverse=True)
        max_count = len(keys_by_label[sorted_classes[0]])
        num_classes = len(sorted_classes)
        
        kept_keys = []
        
        for i, label in enumerate(sorted_classes):
            if num_classes > 1:
                ratio_pow = i / (num_classes - 1)
                target_count = int(max_count * (1.0 / imbalance_ratio) ** ratio_pow)
            else:
                target_count = max_count
            
            curr_keys = keys_by_label[label]
            random.shuffle(curr_keys)
            keep_count = max(1, min(len(curr_keys), target_count))
            
            kept_keys.extend(curr_keys[:keep_count])
            print(f"  Class {label}: Original {len(curr_keys)} -> Kept {keep_count}")
            
        # 3. Update Dataset
        self.keys = kept_keys
        self.len = len(self.keys)
        print(f"Sampling mask applied. New Size: {self.len}")

    def __getitem__(self, index):
        key = self.keys[index]
        sample = self.data_dict[key]
        
        # Check if it's the new RoBERTa format or old token_ids format
        if 'combined_features' in sample:
            # RoBERTa format: (2848,)
            feature = torch.FloatTensor(sample['combined_features'])
            # Add sequence dimension: (1, 2848)
            feature = feature.unsqueeze(0)
        else:
            # Fallback to old format if necessary
            token_ids = torch.LongTensor(sample['token_ids'])
            audio_feat = torch.FloatTensor(sample['audio_features'])
            video_feat = torch.FloatTensor(sample['video_features'])
            text_feat = self.embedding_matrix[token_ids]
            feature = torch.cat([text_feat, audio_feat, video_feat], dim=-1)
            
        label = sample['label']
        return feature, torch.LongTensor([label]), feature.size(0), key

    def __len__(self):
        return self.len

    def collate_fn(self, batch):
        features = [x[0] for x in batch]
        labels = [x[1] for x in batch]
        seq_lens = [x[2] for x in batch]
        keys = [x[3] for x in batch]
        
        features_padded = pad_sequence(features) 
        labels = torch.cat(labels, dim=0)
        
        batch_size = len(batch)
        max_len = features_padded.size(0)
        umask = torch.zeros(batch_size, max_len)
        for i, sl in enumerate(seq_lens):
            umask[i, :sl] = 1
        
        return features_padded, labels, umask, keys

class DialogueMELDDataset(Dataset):
    def __init__(self, data_path, embed_path=None, split='train'):
        print(f"Loading MELD {split} data (Dialogue Level) from {data_path}...")
        
        self.embedding_matrix = None
        if embed_path is not None:
            if isinstance(embed_path, torch.Tensor):
                self.embedding_matrix = embed_path
            else:
                with open(embed_path, 'rb') as f:
                    self.embedding_matrix = torch.FloatTensor(pickle.load(f))
        
        file_path = f"{data_path}/{split}.pkl"
        with open(file_path, 'rb') as f:
            self.data_dict = pickle.load(f)
            
        # Group keys by Dialogue ID
        self.dialogues = {}
        for key in self.data_dict.keys():
            # Key format: DiaID_UttID
            parts = key.split('_')
            dia_id = parts[0]
            utt_id = int(parts[1])
            
            if dia_id not in self.dialogues:
                self.dialogues[dia_id] = []
            self.dialogues[dia_id].append((utt_id, key))
            
        # Sort utterances within dialogues
        self.dialogue_ids = sorted(list(self.dialogues.keys()))
        for dia_id in self.dialogues:
            self.dialogues[dia_id].sort(key=lambda x: x[0])
            
        self.len = len(self.dialogue_ids)
        
        # Initialize sampling masks (all True)
        self.sample_masks = []
        for dia_id in self.dialogue_ids:
            num_utt = len(self.dialogues[dia_id])
            self.sample_masks.append(torch.ones(num_utt, dtype=torch.bool))

    def apply_sampling_mask(self, imbalance_ratio):
        """
        Simulate long-tail by masking out specific utterances within dialogues.
        """
        if imbalance_ratio <= 1.0:
            print(f"IR={imbalance_ratio}: Using full dataset.")
            self.sample_masks = []
            for dia_id in self.dialogue_ids:
                num_utt = len(self.dialogues[dia_id])
                self.sample_masks.append(torch.ones(num_utt, dtype=torch.bool))
            return

        print(f"Applying Sampling Mask for IR={imbalance_ratio}...")
        
        # 1. Collect all labels (Flattened)
        all_labels = []
        address_book = [] # (dia_idx, utt_idx)
        
        for d_idx, dia_id in enumerate(self.dialogue_ids):
            utts = self.dialogues[dia_id]
            for u_idx, (_, key) in enumerate(utts):
                label = self.data_dict[key]['label']
                all_labels.append(label)
                address_book.append((d_idx, u_idx))
                
        # 2. Sort classes by count
        keys_by_label = {}
        for flat_idx, label in enumerate(all_labels):
            if label not in keys_by_label: keys_by_label[label] = []
            keys_by_label[label].append(flat_idx)
            
        sorted_classes = sorted(keys_by_label.keys(), key=lambda k: len(keys_by_label[k]), reverse=True)
        max_count = len(keys_by_label[sorted_classes[0]])
        num_classes = len(sorted_classes)
        
        kept_flat_indices = set()
        
        for i, label in enumerate(sorted_classes):
            if num_classes > 1:
                ratio_pow = i / (num_classes - 1)
                target_count = int(max_count * (1.0 / imbalance_ratio) ** ratio_pow)
            else:
                target_count = max_count
            
            curr_indices = keys_by_label[label]
            random.shuffle(curr_indices)
            keep_count = max(1, min(len(curr_indices), target_count))
            
            kept_flat_indices.update(curr_indices[:keep_count])
            print(f"  Class {label}: Original {len(curr_indices)} -> Kept {keep_count}")
            
        # 3. Update Masks
        new_masks = []
        for dia_id in self.dialogue_ids:
            num_utt = len(self.dialogues[dia_id])
            new_masks.append(torch.zeros(num_utt, dtype=torch.bool))
            
        for flat_idx in kept_flat_indices:
            d_idx, u_idx = address_book[flat_idx]
            new_masks[d_idx][u_idx] = True
            
        self.sample_masks = new_masks
        print("Sampling mask applied.")

    def __getitem__(self, index):
        dia_id = self.dialogue_ids[index]
        utts = self.dialogues[dia_id]
        mask = self.sample_masks[index]
        
        d_features = []
        d_labels = []
        d_qmasks = []
        
        for turn_idx, (_, key) in enumerate(utts):
            sample = self.data_dict[key]
            
            if 'combined_features' in sample:
                # RoBERTa format: already pooled at sentence level
                feat_pooled = torch.FloatTensor(sample['combined_features'])
            else:
                # Fallback to old token-level format
                token_ids = torch.LongTensor(sample['token_ids'])
                audio_feat = torch.FloatTensor(sample['audio_features'])
                video_feat = torch.FloatTensor(sample['video_features'])
                text_feat = self.embedding_matrix[token_ids]
                feature = torch.cat([text_feat, audio_feat, video_feat], dim=-1)
                feat_pooled = torch.mean(feature, dim=0) 
            
            d_labels.append(sample['label'])
            d_features.append(feat_pooled)
            
            # Speaker info for qmask
            # MELD speakers are missing in the current data.
            # Use an alternating dummy speaker ID (0 and 1) to provide some dialogue context.
            spk_id = turn_idx % 2
            q = [0] * 9
            q[spk_id] = 1
            d_qmasks.append(torch.tensor(q, dtype=torch.float))
            
        d_features = torch.stack(d_features) 
        d_labels = torch.tensor(d_labels, dtype=torch.long)
        d_qmasks = torch.stack(d_qmasks)
        
        return d_features, d_labels, d_features.size(0), mask, d_qmasks, dia_id

    def __len__(self):
        return self.len

    def collate_fn(self, batch):
        features = [x[0] for x in batch]
        labels = [x[1] for x in batch]
        seq_lens = [x[2] for x in batch]
        masks = [x[3] for x in batch]
        qmasks = [x[4] for x in batch]
        ids = [x[5] for x in batch]
        
        features_padded = pad_sequence(features)
        qmasks_padded = pad_sequence(qmasks)
        labels_padded = pad_sequence(labels, batch_first=True, padding_value=-1)
        masks_padded = pad_sequence(masks, batch_first=True, padding_value=False)
        
        batch_size = len(batch)
        max_len = features_padded.size(0)
        padding_umask = torch.zeros(batch_size, max_len)
        for i, sl in enumerate(seq_lens):
            padding_umask[i, :sl] = 1
            
        final_umask = padding_umask * masks_padded.float()
        
        return features_padded, labels_padded, seq_lens, final_umask, qmasks_padded, padding_umask.float(), ids
