import os
import re
import ast
import joblib
import logging
import numpy as np
import pandas as pd
import torch
import random
from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler, Subset, TensorDataset
from rdkit import Chem, RDLogger
from rdkit.Chem import rdFingerprintGenerator

RDLogger.DisableLog('rdApp.*')
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

cell_line_cache = {}

def seed_worker(worker_id):
    worker_seed = torch.initial_seed() % 2**32
    np.random.seed(worker_seed)
    random.seed(worker_seed)

def standardize_cell_line(name: str) -> str:
    if not isinstance(name, str) or not name.strip(): return ""
    if name in cell_line_cache: return cell_line_cache[name]
    s = name.upper().strip()
    s = re.split(r'[/()\[\]]', s)[0].strip()
    s = re.sub(r'[-_\s]', '', s)
    if s == '7860': s = '786O'
    cell_line_cache[name] = s
    return s

def index_collate(batch):
    cell_idxs, d1_idxs, d2_idxs, labels = zip(*batch)
    
    cell_batch = torch.tensor(cell_idxs, dtype=torch.long)
    d1_batch = torch.tensor(d1_idxs, dtype=torch.long)
    d2_batch = torch.tensor(d2_idxs, dtype=torch.long)
    label_batch = torch.tensor(labels, dtype=torch.float32)
    
    return cell_batch, d1_batch, d2_batch, label_batch

class DrugCombinationDataset(Dataset):
    def __init__(self, config):
        self.config = config
        self.model_config = config.model
        self.paths_config = config.paths
        
        self.cell_name_to_idx = {}
        self.cell_expr_raw_tensor = None 
        self.gene_list = []
        self.gene_map = {}
        
        self.cached_norm_cell_features = None 
        
        self._load_expression(self.paths_config['ccle_expression'])
        

        self.register_buffer_scaler(
            mean=torch.zeros(self.model_config['gene_dim']), 
            std=torch.ones(self.model_config['gene_dim'])
        )

        self.pathway_gene_mask_tensor = None
        self.pathway_names = []
        if self.model_config['use_pathway'] and self.paths_config.get('pathway_matrix_path'):
            self._load_pathway_data(self.paths_config['pathway_matrix_path'])

        combo_df = pd.read_csv(self.paths_config['drug_comb_manifest'])
        combo_df['cell_line'] = combo_df['cell_line'].apply(standardize_cell_line)
        
        self.ppi_laplacian_tensor = None
        if self.model_config.get('use_graph_ode', True) and self.paths_config.get('ppi_laplacian_path'):
            self._load_ppi_laplacian(self.paths_config['ppi_laplacian_path'])

        self.fp_gen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=self.model_config['fp_dim'])
        self.drug_smi_to_idx = {} 

        self.all_drug_fp_tensor = None 
        
        self._prepare_drug_features_vectorized(combo_df)
        

        self._filter_and_vectorize_data(combo_df)

    def register_buffer_scaler(self, mean, std):
        self.scaler_mean = mean.float()
        self.scaler_std = std.float()

    def _load_expression(self, path):
        df = pd.read_csv(path, dtype={0: str}) 

        first_col = df.columns[0]
        df.rename(columns={first_col: 'cell_line'}, inplace=True)
  
        df['cell_line'] = df['cell_line'].apply(standardize_cell_line)
        df = df.drop_duplicates('cell_line').set_index('cell_line')

        gene_cols = sorted([c for c in df.columns if c.startswith('ENSG')])
        self.gene_list = gene_cols
        self.gene_map = {g: i for i, g in enumerate(gene_cols)}
        
        real_dim = len(gene_cols)
            
        raw_values = df[gene_cols].apply(pd.to_numeric, errors='coerce').fillna(0).values.astype(np.float32)
        
        max_val = np.max(raw_values)
        if max_val > 50: 
            raw_values = np.log1p(raw_values) 

        self.cell_expr_raw_tensor = torch.from_numpy(raw_values)
        
        for i, cell_name in enumerate(df.index):
            self.cell_name_to_idx[cell_name] = i
            
        self.available_cells = set(self.cell_name_to_idx.keys())
    def _load_pathway_data(self, path):
        pathway_df = pd.read_csv(path, converters={'gene_ensembl': ast.literal_eval})


        min_genes = self.model_config.get('min_pathway_genes', 5)
        gene_dim = self.model_config["gene_dim"]
        valid_masks, valid_names = [], []
        
        for _, row in pathway_df.iterrows():
            p_vec = np.zeros(gene_dim, dtype=np.float32)
            count = 0
            if isinstance(row['gene_ensembl'], list):
                for gene in row['gene_ensembl']:
                    if gene in self.gene_map:
                        p_vec[self.gene_map[gene]] = 1.0
                        count += 1
            if count >= min_genes:
                valid_masks.append(p_vec)
                valid_names.append(row['pathway_id'])
        
        if valid_masks:
            self.pathway_gene_mask_tensor = torch.tensor(np.array(valid_masks), dtype=torch.float32)
            self.pathway_names = valid_names


    def _load_ppi_laplacian(self, path):
        try:
            if path.endswith('.npy'):
                lap_matrix = np.load(path)
            elif path.endswith('.csv'):
                lap_matrix = pd.read_csv(path, index_col=0).values
            else:
                raise ValueError("Unsupported file format for PPI Laplacian. Use .npy or .csv")
            
            expected_dim = self.model_config['gene_dim']
            self.ppi_laplacian_tensor = torch.tensor(lap_matrix, dtype=torch.float32)
            
        except Exception as e:
            self.ppi_laplacian_tensor = None

    def get_ppi_laplacian(self):
        return self.ppi_laplacian_tensor

    def load_scaler(self, scaler_path, device='cpu'):

        scaler_dict = joblib.load(scaler_path)
        

        mean = torch.tensor(scaler_dict['mean'], dtype=torch.float32)
        std = torch.tensor(scaler_dict['std'], dtype=torch.float32)
        self.register_buffer_scaler(mean, std)
        

        self.cached_norm_cell_features = (self.cell_expr_raw_tensor - self.scaler_mean) / (self.scaler_std + 1e-5)
        self.cached_norm_cell_features = self.cached_norm_cell_features.float()
        

        if device != 'cpu':
            self.cached_norm_cell_features = self.cached_norm_cell_features.to(device)
            if self.all_drug_fp_tensor is not None:
                self.all_drug_fp_tensor = self.all_drug_fp_tensor.to(device)
        

    def _prepare_drug_features_vectorized(self, df):

        unique_drugs = sorted(pd.concat([df['drug1_smiles'], df['drug2_smiles']]).unique())

        
        fp_list = []
        
        for i, smi in enumerate(unique_drugs):
            if not isinstance(smi, str): continue
            
            if self.model_config['use_fp']:
                mol = Chem.MolFromSmiles(smi)
                if mol:
                    fp_vec = self.fp_gen.GetFingerprintAsNumPy(mol).astype(np.float32)
                    self.drug_smi_to_idx[smi] = len(fp_list)
                    fp_list.append(fp_vec)
        
        self.all_drug_fp_tensor = torch.tensor(np.stack(fp_list))



    def _filter_and_vectorize_data(self, df):

        mask_cell = df['cell_line'].isin(self.available_cells)
        valid_mask = mask_cell


        if self.model_config['use_fp']:
            available_drugs = set(self.drug_smi_to_idx.keys())
            mask_d1 = df['drug1_smiles'].isin(available_drugs)
            mask_d2 = df['drug2_smiles'].isin(available_drugs)
            valid_mask &= (mask_d1 & mask_d2)

        valid_df = df[valid_mask].reset_index(drop=True)
        dropped = len(df) - len(valid_df)

        self.labels = valid_df['classification'].values.astype(np.float32)

        self.cell_indices = np.array([self.cell_name_to_idx[c] for c in valid_df['cell_line']], dtype=np.int32)
        

        if self.model_config['use_fp']:
            d1_smiles = valid_df['drug1_smiles'].values
            d2_smiles = valid_df['drug2_smiles'].values
            self.drug1_indices = np.array([self.drug_smi_to_idx[s] for s in d1_smiles], dtype=np.int32)
            self.drug2_indices = np.array([self.drug_smi_to_idx[s] for s in d2_smiles], dtype=np.int32)
        else:
            self.drug1_indices = np.zeros(len(valid_df), dtype=np.int32)
            self.drug2_indices = np.zeros(len(valid_df), dtype=np.int32)

    def fit_scaler(self, train_idx, save_path=None):
        
        train_cell_ids = self.cell_indices[train_idx]
        unique_train_cells = np.unique(train_cell_ids)
        
        train_expr_block = self.cell_expr_raw_tensor[unique_train_cells]
        mean = train_expr_block.mean(dim=0)
        std = train_expr_block.std(dim=0)
        std[std == 0] = 1.0 
        self.register_buffer_scaler(mean, std)

        self.cached_norm_cell_features = (self.cell_expr_raw_tensor - self.scaler_mean) / (self.scaler_std + 1e-5)
        self.cached_norm_cell_features = self.cached_norm_cell_features.float()

        if save_path:
            os.makedirs(os.path.dirname(save_path), exist_ok=True)
            joblib.dump({
                'mean': mean.cpu().numpy(), 
                'std': std.cpu().numpy(), 
                'gene_list': self.gene_list
            }, save_path)

    def move_features_to_device(self, device):
        if self.cached_norm_cell_features is not None:
            self.cached_norm_cell_features = self.cached_norm_cell_features.to(device)
        if self.all_drug_fp_tensor is not None:
            self.all_drug_fp_tensor = self.all_drug_fp_tensor.to(device)

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        return (
            self.cell_indices[idx],
            self.drug1_indices[idx],
            self.drug2_indices[idx],
            self.labels[idx]
        )

    def get_pathway_mask(self, min_genes=None):
        if self.pathway_gene_mask_tensor is None:
            return None, []
        return self.pathway_gene_mask_tensor, self.pathway_names

    def get_unique_cell_dataset(self):
        if self.cached_norm_cell_features is not None:
            return TensorDataset(self.cached_norm_cell_features)
        else:
            norm = (self.cell_expr_raw_tensor - self.scaler_mean) / (self.scaler_std + 1e-5)
            return TensorDataset(norm)

def get_cv_split_indices(config, fold_idx):
    split_dir = config.paths['split_dir']
    train_path = os.path.join(split_dir, f"synergy_train_fold_{fold_idx}.txt")
    val_path = os.path.join(split_dir, f"synergy_val_fold_{fold_idx}.txt")
    
    if not os.path.exists(train_path) or not os.path.exists(val_path):
        raise FileNotFoundError(f"Split files not found for fold {fold_idx}")

    return np.loadtxt(train_path, dtype=int), np.loadtxt(val_path, dtype=int)


def create_fold_dataloaders(dataset, train_idx, val_idx, config):

    train_subset = Subset(dataset, train_idx)
    val_subset = Subset(dataset, val_idx)

    train_labels = dataset.labels[train_idx].astype(int) 
    class_counts = np.bincount(train_labels)
    
    if len(class_counts) < 2 or 0 in class_counts:
        train_sampler = None
        shuffle = True
    else:
        class_weights = 1. / class_counts
        sample_weights = np.array([class_weights[t] for t in train_labels])
        train_sampler = WeightedRandomSampler(
            weights=torch.from_numpy(sample_weights), 
            num_samples=len(sample_weights), 
            replacement=True
        )
        shuffle = False


    g = torch.Generator()
    g.manual_seed(config.seed) 
    val_g = torch.Generator()
    val_g.manual_seed(config.seed) 

    train_loader = DataLoader(
        train_subset, 
        batch_size=config.model['batch_size'], 
        sampler=train_sampler,
        shuffle=shuffle,
        num_workers=config.model['num_workers'], 
        drop_last=True, 
        generator=g,
        collate_fn=index_collate,
        pin_memory=True,
        persistent_workers=config.model['num_workers'] > 0,
        worker_init_fn=seed_worker
    )
    
    val_loader = DataLoader(
        val_subset,   
        batch_size=config.model['batch_size'],
        shuffle=False, 
        num_workers=config.model['num_workers'],
        drop_last=False, 
        generator=val_g,
        collate_fn=index_collate,
        pin_memory=True,
        persistent_workers=config.model['num_workers'] > 0,
        worker_init_fn=seed_worker
    )
    
    return train_loader, val_loader