"""
FullTraining.py
Training system that works with any dataset/model combination,
automatically handling both regression and classification tasks.
"""

import argparse
from collections import defaultdict
import copy
import glob
import json
import os
import re
import sys
import time

import torch
import torch.nn as nn
import numpy as np
from sklearn.metrics import roc_auc_score

sys.path.extend([os.path.abspath(p) for p in ["../","../../","../../data"]])

from data.DataUtils import get_dataset_loaders
from models.ModelUtils import get_model, MODEL_CONFIGS

TASK_CONFIGS = {
    'ames': {
        'task_type': 'classification',
        'metric_name': 'AUROC',
        'metric_mode': 'max',
        'loss_fn': nn.BCEWithLogitsLoss(),
    },
    'zinc': {
        'task_type': 'regression', 
        'metric_name': 'MAE',
        'metric_mode': 'min',
        'loss_fn': nn.L1Loss(),
    },
    'qm9': {
        'task_type': 'regression',
        'metric_name': 'MAE', 
        'metric_mode': 'min',
        'loss_fn': nn.L1Loss(),
    },
    'esol': {
        'task_type': 'regression',
        'metric_name': 'RMSE',
        'metric_mode': 'min',
        'loss_fn': nn.MSELoss(),
    },
    'lipophilicity': {
        'task_type': 'regression',
        'metric_name': 'RMSE',
        'metric_mode': 'min', 
        'loss_fn': nn.MSELoss(),
    }
}

with open(os.path.join(os.path.dirname(__file__), 'TrainingParams.json'), 'r') as file:
    DEFAULT_TRAINING_PARAMS = json.load(file)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


class Trainer:
    def __init__(
        self, 
        ds_name,
        model_name,
        dataset_root,
        training_params=None
    ):
        self.ds_name = ds_name.lower()
        self.model_name = model_name.lower()
        self.dataset_root = dataset_root
        self.model_dir = f"../models/trained_models/{ds_name}"
        
        if self.ds_name not in TASK_CONFIGS:
            raise ValueError(f"Unsupported dataset: {self.ds_name}")
        
        if self.model_name not in MODEL_CONFIGS:
            raise ValueError(f"Unsupported model: {self.model_name}")
            
        if self.ds_name not in MODEL_CONFIGS[self.model_name]['params']:
            raise ValueError(f"Model {self.model_name} not supported for dataset {self.ds_name}")
        
        self.task_config = TASK_CONFIGS[self.ds_name]
        self.training_params = DEFAULT_TRAINING_PARAMS[self.ds_name].copy()
        if training_params: # in case user provides training params overrides
            self.training_params.update(training_params)
        
        os.makedirs(self.model_dir, exist_ok=True)

    def set_seed(self, model_seed):
        torch.manual_seed(model_seed)
        np.random.seed(model_seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed(model_seed)
            torch.cuda.manual_seed_all(model_seed)

    def is_subgraph_model(self, model_name):
        return model_name in [
            'esan', 'subgraphgnn', 'subgraphwl', 'gnn-ak', 'gnn-ak+'
        ]

    def get_data_loaders(self, split_seed):
        loaders = get_dataset_loaders(
            ds_name = self.ds_name,
            root = self.dataset_root,
            seed = split_seed,
            batch_size = self.training_params['batch_size'],
            base_only = (not self.is_subgraph_model(self.model_name))
        )
        return loaders['train'], loaders['val'], loaders['test']

    # calculates the evaluation and fairness meassures
    def compute_metrics(
        self, 
        preds, 
        targets, 
        scaffolds,
        logits = None
    ):
        if self.task_config['task_type'] == 'classification':
            primary_metric = roc_auc_score(targets, preds)
            fairness_preds = logits if logits is not None else preds
        else:
            if self.task_config.get('metric_name', 'MAE') == 'RMSE':
                primary_metric = np.sqrt(np.mean((preds - targets) ** 2))
            else:
                primary_metric = np.mean(np.abs(preds - targets))
            fairness_preds = preds
            
        fairness_metric = self._compute_performance_disparity(fairness_preds, targets, scaffolds)
        
        return primary_metric, fairness_metric

    def _compute_performance_disparity(
        self, 
        preds, 
        targets, 
        scaffolds,
    ):
        scaffold_groups = defaultdict(lambda: {'preds': [], 'targets': []})
        for pred, target, scaffold in zip(preds, targets, scaffolds):
            scaffold_groups[scaffold]['preds'].append(pred)
            scaffold_groups[scaffold]['targets'].append(target)
        
        scaffold_losses = []
        for group_data in scaffold_groups.values():
            group_preds = torch.tensor(group_data['preds'], dtype = torch.float32)
            group_targets = torch.tensor(group_data['targets'], dtype = torch.float32)
            
            if self.task_config['task_type'] == 'classification':
                individual_losses = nn.functional.binary_cross_entropy_with_logits(
                    group_preds, group_targets, reduction='none'
                )
            else:
                if self.task_config.get('metric_name', 'MAE') == 'RMSE':
                    individual_losses = nn.functional.mse_loss(
                        group_preds, group_targets, reduction='none'
                    )
                    individual_losses = torch.sqrt(individual_losses)
                else:
                    individual_losses = nn.functional.l1_loss(
                        group_preds, group_targets, reduction='none'
                    )
            
            group_average_loss = torch.mean(individual_losses).item()
            scaffold_losses.append(group_average_loss)
        
        scaffold_losses = np.array(scaffold_losses)
        
        # Calculate macro average across scaffold groups (\bar m)
        macro_average = np.mean(scaffold_losses)
        
        # Calculate unfairness: U = max_s m_s - \bar m
        max_scaffold_loss = np.max(scaffold_losses)
        unfairness = max_scaffold_loss - macro_average
        
        return unfairness

    def run_epoch(
        self, 
        loader, 
        model, 
        optimizer = None
    ):
        if self.is_subgraph_model(self.model_name):
            return self._run_epoch_subgraph(loader, model, optimizer)
        else:
            return self._run_epoch_base(loader, model, optimizer)

    def _run_epoch_base(
        self, 
        loader, 
        model, 
        optimizer = None
    ):
        is_train = optimizer is not None
        model.train() if is_train else model.eval()
        
        criterion = self.task_config['loss_fn']
        
        all_preds, all_targets, all_scaffolds, all_logits = [], [], [], []
        total_loss, total_n = 0.0, 0
        
        for data in loader:
            data = data.to(device, non_blocking = True)
            
            logits = model(data)
            target = data.y.view(-1)
            
            if self.task_config['task_type'] == 'classification':
                target = target.float()
                loss = criterion(logits.view(-1), target)
                preds = torch.sigmoid(logits.view(-1))
                all_logits.extend(logits.view(-1).detach().cpu().numpy())
            else:
                if self.task_config.get('metric_name', 'MAE') == 'RMSE':
                    mse_loss = criterion(logits.view(-1), target)
                    loss = torch.sqrt(mse_loss)
                else:
                    loss = criterion(logits.view(-1), target)
                preds = logits.view(-1)
            
            all_preds.extend(preds.detach().cpu().numpy())
            all_targets.extend(target.detach().cpu().numpy())
            
            for gidx in data.global_idx.view(-1).tolist():
                scaf = loader.dataset.get_scaffold(gidx)
                all_scaffolds.append(scaf)
            
            if is_train:
                optimizer.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
                optimizer.step()
            
            total_loss += loss.item() * target.size(0)
            total_n += target.size(0)
        
        logits_array = np.array(all_logits) if self.task_config['task_type'] == 'classification' else None
        primary_metric, fairness_metric = self.compute_metrics(
            np.array(all_preds), np.array(all_targets), all_scaffolds, logits_array
        )
        
        return primary_metric, fairness_metric

    def _run_epoch_subgraph(
        self, 
        loader, 
        model, 
        optimizer = None
    ):
        is_train = optimizer is not None
        model.train() if is_train else model.eval()
        
        criterion = self.task_config['loss_fn']
        
        all_preds, all_targets, all_scaffolds, all_logits = [], [], [], []
        total_loss, total_n = 0.0, 0
        
        for base_batch, ego_batch in loader: # batch in loader is split into base_ds which contains original graphs and sub_ds with the subgraphs (check any <dataset>Ego.py implementation)
            base_batch = base_batch.to(device, non_blocking = True)
            ego_batch = ego_batch.to(device, non_blocking = True)
            
            logits = model(base_batch, ego_batch).view(-1)
            target = base_batch.y.view(-1)
            
            if self.task_config['task_type'] == 'classification':
                target = target.float()
                loss = criterion(logits, target)
                preds = torch.sigmoid(logits)
                all_logits.extend(logits.detach().cpu().numpy())
            else:
                if self.task_config.get('metric_name', 'MAE') == 'RMSE':
                    mse_loss = criterion(logits, target)
                    loss = torch.sqrt(mse_loss)
                else:
                    loss = criterion(logits, target)
                preds = logits
            
            all_preds.extend(preds.detach().cpu().numpy())
            all_targets.extend(target.detach().cpu().numpy())
            
            for gidx in base_batch.global_idx.view(-1).tolist():
                scaf = loader.dataset.base_ds.get_scaffold(gidx)
                all_scaffolds.append(scaf)
            
            if is_train:
                optimizer.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm = 5.0)
                optimizer.step()
            
            total_loss += loss.item() * target.size(0)
            total_n += target.size(0)
            
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        
        logits_array = np.array(all_logits) if self.task_config['task_type'] == 'classification' else None
        primary_metric, fairness_metric = self.compute_metrics(
            np.array(all_preds), np.array(all_targets), all_scaffolds, logits_array
        )
        
        return primary_metric, fairness_metric

    def train_model(
        self, 
        split_seed = 42, 
        model_seed = 42
    ):
        self.set_seed(model_seed)
        
        train_loader, val_loader, test_loader = self.get_data_loaders(split_seed)
        
        model = get_model(
            model_name = self.model_name,
            ds_name = self.ds_name,
            split_seed = split_seed,
            model_seed = model_seed,
            load_checkpoint = False
        )
        
        optimizer = torch.optim.AdamW(
            model.parameters(), 
            lr = self.training_params['lr'],
            weight_decay = self.training_params['weight_decay']
        )
        
        scheduler_mode = 'max' if self.task_config['metric_mode'] == 'max' else 'min'
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer,
            mode = scheduler_mode,
            factor = self.training_params['scheduler_factor'],
            patience = self.training_params['scheduler_patience'],
            min_lr = 1e-5
        )
        
        best_val_metric = float('-inf') if self.task_config['metric_mode'] == 'max' else float('inf')
        best_state = None
        epochs_no_improve = 0
        
        # logic to find already saved model
        model_class_name = model.name()
        pattern = os.path.join(
            self.model_dir, 
            f"{model_class_name}_*_split{split_seed}_seed{model_seed}.pth"
        )
        existing_files = glob.glob(pattern)
        
        for file_path in existing_files:
            filename = os.path.basename(file_path)
            match = re.match(
                rf"{model_class_name}_(\d+\.\d{{4}})_split{split_seed}_seed{model_seed}\.pth",
                filename
            )
            if match:
                try:
                    file_metric = float(match.group(1))
                    if self.task_config['metric_mode'] == 'max':
                        best_val_metric = max(best_val_metric, file_metric)
                    else:
                        best_val_metric = min(best_val_metric, file_metric)
                except ValueError:
                    continue
        
        for epoch in range(1, self.training_params['epochs'] + 1):
            start_time = time.time()
            
            train_metric, train_fairness = self.run_epoch(train_loader, model, optimizer)
            val_metric, val_fairness = self.run_epoch(val_loader, model)
            test_metric, test_fairness = self.run_epoch(test_loader, model)
            
            scheduler.step(val_metric)
            epoch_time = time.time() - start_time
            
            # logic to delete old checkpoints and save the new best model
            improved = False
            if self.task_config['metric_mode'] == 'max':
                improved = val_metric > best_val_metric
            else:
                improved = val_metric < best_val_metric
            
            if improved:
                print(f"\t-> New best! Val {self.task_config['metric_name']}: {val_metric:.4f} | "
                      f"Test Fairness: {test_fairness:.4f}")
                
                best_val_metric = val_metric
                best_state = copy.deepcopy(model.state_dict())
                
                for file_path in glob.glob(pattern):
                    try:
                        os.remove(file_path)
                    except Exception as e:
                        print(f"Error deleting {file_path}: {e}")
                
                filename = f"{model_class_name}_{val_metric:.4f}_split{split_seed}_seed{model_seed}.pth"
                save_path = os.path.join(self.model_dir, filename)
                torch.save(best_state, save_path)
                
                epochs_no_improve = 0
            else:
                epochs_no_improve += 1
            
            print(f"Epoch {epoch:03d} | "
                  f"Train {self.task_config['metric_name']} {train_metric:.4f} | "
                  f"Train Fairness {train_fairness:.4f} | "
                  f"Val {self.task_config['metric_name']} {val_metric:.4f} | "
                  f"Val Fairness {val_fairness:.4f} | "
                  f"Test {self.task_config['metric_name']} {test_metric:.4f} | "
                  f"Test Fairness {test_fairness:.4f} | "
                  f"Time: {epoch_time:.2f}s")
            
            if epochs_no_improve >= self.training_params['patience']:
                print(f"Early stopping at epoch {epoch} (no improvement for {self.training_params['patience']} epochs)")
                break
        
        if best_state is not None:
            model.load_state_dict(best_state)
        
        final_test_metric, final_test_fairness = self.run_epoch(test_loader, model)
        
        print(f"Finished training | "
              f"Best val {self.task_config['metric_name']}: {best_val_metric:.4f} | "
              f"Final test {self.task_config['metric_name']}: {final_test_metric:.4f} | "
              f"Final test fairness: {final_test_fairness:.4f}")
        

def _get_models_to_train(args, dataset):
    if args.models:
        models_to_train = []
        for model_name in [m.lower() for m in args.models]:
            if model_name in MODEL_CONFIGS and dataset in MODEL_CONFIGS[model_name]['params']:
                models_to_train.append(model_name)
            else:
                raise Exception(f"Model '{model_name}' not supported for dataset '{dataset}'")
    else:
        models_to_train = []
        for model_name, config in MODEL_CONFIGS.items():
            if dataset in config['params']:
                models_to_train.append(model_name)

    return models_to_train
    


def main():
    parser = argparse.ArgumentParser()
    
    parser.add_argument('--datasets', '-d', type = str, nargs = '+', required = True, choices = list(TASK_CONFIGS.keys()), help = 'Dataset(s) to train on')
    parser.add_argument('--models', '-m', type = str, nargs = '+', help = 'Models to train (if not specified, trains all available for each dataset)')
    parser.add_argument('--runs', '-r', type = int, default = 3, help = 'Number of model seeds per split')
    parser.add_argument('--splits', '-s', type = int, default = 3, help = 'Number of dataset splits')
    
    # these are params you can override if you want ot stray away from using our pre-defined ones
    parser.add_argument('--lr', type = float, help = 'Learning rate override')
    parser.add_argument('--weight_decay', '-w', type = float, help = 'Weight decay override')
    parser.add_argument('--batch_size', '-b', type = int, help = 'Batch size override')
    parser.add_argument('--epochs', '-e', type = int, help = 'Max epochs override')
    parser.add_argument('--patience', '-p', type = int, help = 'Early stopping patience override')
    
    args = parser.parse_args()
    
    # prepare training parameter overrides (if given)
    training_overrides = {}
    if args.lr is not None:
        training_overrides['lr'] = args.lr
    if args.weight_decay is not None:
        training_overrides['weight_decay'] = args.weight_decay
    if args.batch_size is not None:
        training_overrides['batch_size'] = args.batch_size
    if args.epochs is not None:
        training_overrides['epochs'] = args.epochs
    if args.patience is not None:
        training_overrides['patience'] = args.patience
    
    print(f"Training on datasets: {args.datasets}")
    
    for dataset_idx, dataset in enumerate(args.datasets):
        print(f"\n{'='*60}")
        print(f"DATASET {dataset_idx + 1}/{len(args.datasets)}: {dataset.upper()}")
        print(f"{'='*60}")
        
        models_to_train = _get_models_to_train(args, dataset)
            
        for model_idx, model_name in enumerate(models_to_train):
            print(f"\n{'-'*50}")
            print(f"MODEL {model_idx + 1}/{len(models_to_train)}: {model_name.upper()} on {dataset.upper()}")
            print(f"{'-'*50}")
            
            trainer = Trainer(
                ds_name=dataset,
                model_name=model_name,
                dataset_root=os.path.join("../../data/", dataset),
                training_params=training_overrides
            )
            
            for split_idx in range(args.splits):
                split_seed = split_idx
                
                for run in range(args.runs):
                    model_seed = run
                    
                    print(f"\n--- Dataset: {dataset} | Model: {model_name} | Split {split_seed}, Run {run} ---")
                    
                    trainer.train_model(
                        split_seed = split_seed,
                        model_seed = model_seed
                    )
                    
                    if torch.cuda.is_available():
                        torch.cuda.empty_cache()
        
        print(f"\nCompleted training on dataset: {dataset}")


if __name__ == '__main__':
    main()
