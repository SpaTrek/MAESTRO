import torch
import os
from typing import Dict, Any

class Config:
    def __init__(self):
        self.seed = ""
    
        self.experiment_mode = '' 
        self.n_splits = 5

        self.base_shared_dir = ""
        self.scenario_output_dir =""
        os.makedirs(self.scenario_output_dir, exist_ok=True)

        self.paths: Dict[str, Any] = {
            "drug_comb_manifest": "",
            "split_dir": "",
            "output_dir": self.scenario_output_dir,
            "ccle_expression": "",
            "pathway_matrix_path": "",
            "ppi_laplacian_path": "",
        }
        
        self.update_dynamic_paths()

        self.model = {

            "device": "cuda",
            "num_workers": "",    
            "bottleneck_dim":"" ,
            "gene_dim":  "",
            "latent_dim":"",             
            "use_fp": "",
            "fp_dim":"",
            "fp_hidden":"",              
            "moe_top_k": "",
            "temperature": "",
            "moe_routing_noise_std": "",
            "balance_loss_weight": "",
            "moe_adaptive_balance": True,

            "use_pd_router": True,            
            "pd_ode_steps": "",             
            "pd_delta_t": "",
            "pd_bypass_heads": "",        
            
            "use_pathway": True,

            
            "use_graph_ode": True,       
            "graph_ode_steps": "", 

            "epochs": "",
            "batch_size": "",           
            "learning_rate": "", 
            "weight_decay": "", 
            
            "early_stop_patience": "",     
            "early_stop_min_delta": "",  

            "dropout_rate": "",            
        }
        
    def update_dynamic_paths(self):

        correct_scenario_dir = ""
        self.paths["drug_comb_manifest"] = ""
        self.paths["split_dir"] = ""

    def to_dict(self):
        return self.__dict__

config = Config()