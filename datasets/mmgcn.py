import csv, collections, hashlib, json, pickle
from pathlib import Path
import numpy as np
import torch
from torch.utils.data import Dataset
from torch.nn.utils.rnn import pad_sequence
import os
ROOT=Path(__file__).resolve().parents[1]
META=Path(os.environ.get('CAE_PA_METADATA', 'data/MELD_metadata'))
FEATURES=Path(os.environ.get('CAE_PA_MELD', 'data/MELD_features'))
NAMES=['Neutral','Surprise','Fear','Sadness','Joy','Disgust','Anger']
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def metadata(s):
    with (META/f'{s}_sent_emo.csv').open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
def speaker_vocab():
    # Identity-only vocabulary; no labels or features involved. Same name across dialogues
    # has the same ID, including minor characters (no merging into a shared 'other').
    return {n:i for i,n in enumerate(sorted({r['Speaker'].strip() for s in ('train','dev','test') for r in metadata(s)}))}
class MELDGraph(Dataset):
    def __init__(self,split,args):
        self.split=split; self.vocab=speaker_vocab(); self.data=[]
        path=FEATURES/f'{split}.pkl'
        raw=pickle.load(path.open('rb'))
        rows=metadata(split);ref={f"{int(r['Dialogue_ID'])}_{int(r['Utterance_ID'])}":r for r in rows}
        assert len(rows)==len(ref) and set(raw)<=set(ref)
        grouped=collections.defaultdict(list)
        for k,v in raw.items():
            for key,dim in [('text_features',768),('audio_features',32),('video_features',2048)]:
                assert v[key].shape==(dim,) and np.isfinite(v[key]).all()
            grouped[int(k.split('_')[0])].append(k)
        for did,keys in sorted(grouped.items()):
            keys.sort(key=lambda k:int(k.split('_')[1]))
            self.data.append(dict(keys=keys,labels=torch.tensor([raw[k]['label'] for k in keys]),
                text=torch.tensor(np.stack([raw[k]['text_features'] for k in keys]),dtype=torch.float32),
                audio=torch.tensor(np.stack([raw[k]['audio_features'] for k in keys]),dtype=torch.float32),
                visual=torch.tensor(np.stack([raw[k]['video_features'] for k in keys]),dtype=torch.float32),
                speakers=torch.tensor([self.vocab[ref[k]['Speaker'].strip()] for k in keys])))
        self.counts=np.bincount([v['label'] for v in raw.values()],minlength=7).tolist()
        discrepancies=[dict(key=k,existing=NAMES[v['label']].lower(),official=ref[k]['Emotion']) for k,v in raw.items() if NAMES[v['label']].lower()!=ref[k]['Emotion']]
        assert discrepancies==([dict(key='717_6',existing='sadness',official='anger')] if split=='train' else [])
        self.audit=dict(split=split,utterances=len(raw),dialogues=len(self.data),counts=self.counts,
            feature_sha256=sha(path),feature_path=str(path),metadata_sha256=sha(META/f'{split}_sent_emo.csv'),
            missing_official_ids=sorted(set(ref)-set(raw)),label_discrepancies=discrepancies,
            labels_preserved=True,mask='all existing utterances; no subsampling',modal_dimensions=[768,32,2048],
            speaker_count=len(self.vocab),speaker_policy='sorted union of identity strings across CSV metadata, no labels; consistent global identities',
            max_length=max(len(d['keys']) for d in self.data))
    def __len__(self):return len(self.data)
    def __getitem__(self,i):return self.data[i]
    def collate_fn(self,items):
        result={k:pad_sequence([d[k] for d in items]) for k in ('text','audio','visual')}
        result['lengths']=[len(d['keys']) for d in items]
        result['labels']=torch.cat([d['labels'] for d in items])
        result['keys']=[k for d in items for k in d['keys']]
        result['qmask']=pad_sequence([torch.nn.functional.one_hot(d['speakers'],len(self.vocab)).float() for d in items])
        return result
