"""
Training logger for saving training records, time, results, and configurations
"""
import os
import json
import datetime
import torch
import numpy as np
from collections import defaultdict


class TrainingLogger:
    """Logger for training records"""
    
    def __init__(self, log_dir='../logs', dataset='unknown', exp_name=None):
        """
        Initialize training logger
        :param log_dir: Directory to save logs
        :param dataset: Dataset name
        :param exp_name: Experiment name (optional)
        """
        self.log_dir = log_dir
        self.dataset = dataset
        self.exp_name = exp_name or datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
        
        # Create log directory
        os.makedirs(log_dir, exist_ok=True)
        
        # Log file path
        self.log_file = os.path.join(log_dir, f'training_log_{dataset}_{self.exp_name}.json')
        self.summary_file = os.path.join(log_dir, f'summary_{dataset}_{self.exp_name}.txt')
        
        # Initialize records
        self.records = {
            'dataset': dataset,
            'exp_name': exp_name,
            'start_time': datetime.datetime.now().isoformat(),
            'config': {},
            'experiments': [],
            'summary': {}
        }
        
        # Initialize dictionaries for tracking results
        self.nmi_dic_list = defaultdict(list)
        self.ari_dic_list = defaultdict(list)
    
    def log_config(self, config):
        """Log training configuration"""
        config_dict = {}
        for key, value in vars(config).items():
            # Convert non-serializable types
            if isinstance(value, (torch.device,)):
                config_dict[key] = str(value)
            elif isinstance(value, (np.ndarray,)):
                config_dict[key] = value.tolist()
            elif isinstance(value, (torch.Tensor,)):
                config_dict[key] = value.cpu().numpy().tolist() if value.numel() > 0 else None
            else:
                try:
                    json.dumps(value)  # Test if serializable
                    config_dict[key] = value
                except (TypeError, ValueError):
                    config_dict[key] = str(value)
        
        self.records['config'] = config_dict
    
    def log_experiment(self, exp_id, train_time, best_epoch, results):
        """
        Log a single experiment
        :param exp_id: Experiment ID
        :param train_time: Training time in seconds
        :param best_epoch: Best epoch number
        :param results: Dictionary of results (ma_20, ma_40, ma_60, mi_20, etc.)
        """
        exp_record = {
            'exp_id': exp_id,
            'train_time': train_time,
            'best_epoch': best_epoch,
            'results': results,
            'timestamp': datetime.datetime.now().isoformat()
        }
        self.records['experiments'].append(exp_record)
    
    def _write_test_result(self, exp_id, ratio, test_results):
        """Write test result immediately to summary file"""
        try:
            with open(self.summary_file, 'a', encoding='utf-8') as f:
                f.write(f"[Exp {exp_id} - Ratio {ratio}] Test Results:\n")
                for key, value in test_results.items():
                    f.write(f"  {key}: {value:.4f}\n")
                f.write(f"  Timestamp: {datetime.datetime.now().isoformat()}\n\n")
                f.flush()  # Ensure immediate write
        except Exception as e:
            print(f"Warning: Failed to write test result to log file: {e}")
    
    def log_summary(self, ma_dic_list, mi_dic_list, auc_dic_list, nmi_dic_list=None, ari_dic_list=None):
        """Log summary statistics"""
        summary = {}
        
        for key in ma_dic_list.keys():
            lst = ma_dic_list[key]
            summary[key] = {
                'mean': float(np.mean(lst)),
                'std': float(np.std(lst)),
                'values': [float(x) for x in lst]
            }
        
        for key in mi_dic_list.keys():
            lst = mi_dic_list[key]
            summary[key] = {
                'mean': float(np.mean(lst)),
                'std': float(np.std(lst)),
                'values': [float(x) for x in lst]
            }
        
        for key in auc_dic_list.keys():
            lst = auc_dic_list[key]
            summary[key] = {
                'mean': float(np.mean(lst)),
                'std': float(np.std(lst)),
                'values': [float(x) for x in lst]
            }
        
        # Add NMI and ARI if provided
        if nmi_dic_list is not None:
            for key in nmi_dic_list.keys():
                lst = nmi_dic_list[key]
                summary[key] = {
                    'mean': float(np.mean(lst)),
                    'std': float(np.std(lst)),
                    'values': [float(x) for x in lst]
                }
        
        if ari_dic_list is not None:
            for key in ari_dic_list.keys():
                lst = ari_dic_list[key]
                summary[key] = {
                    'mean': float(np.mean(lst)),
                    'std': float(np.std(lst)),
                    'values': [float(x) for x in lst]
                }
        
        self.records['summary'] = summary
        self.records['end_time'] = datetime.datetime.now().isoformat()
        
        # Calculate total time
        start = datetime.datetime.fromisoformat(self.records['start_time'])
        end = datetime.datetime.fromisoformat(self.records['end_time'])
        self.records['total_time'] = (end - start).total_seconds()
    
    def save(self):
        """Save logs to file"""
        # Save JSON log
        with open(self.log_file, 'w', encoding='utf-8') as f:
            json.dump(self.records, f, indent=2, ensure_ascii=False)
        
        # Save human-readable summary (append mode to preserve test results written during training)
        # First, read existing content if file exists
        existing_content = ""
        if os.path.exists(self.summary_file):
            with open(self.summary_file, 'r', encoding='utf-8') as f:
                existing_content = f.read()
        
        with open(self.summary_file, 'w', encoding='utf-8') as f:
            # Write header
            f.write("=" * 80 + "\n")
            f.write(f"Training Log Summary\n")
            f.write("=" * 80 + "\n\n")
            f.write(f"Dataset: {self.records['dataset']}\n")
            f.write(f"Experiment Name: {self.records['exp_name']}\n")
            f.write(f"Start Time: {self.records['start_time']}\n")
            f.write(f"End Time: {self.records.get('end_time', 'N/A')}\n")
            f.write(f"Total Time: {self.records.get('total_time', 0):.2f} seconds\n")
            f.write(f"Number of Experiments: {len(self.records['experiments'])}\n\n")
            
            # Append existing test results if any
            if existing_content:
                # Extract test results section (everything after the header)
                if "[Exp" in existing_content:
                    f.write("-" * 80 + "\n")
                    f.write("Test Results (recorded during training):\n")
                    f.write("-" * 80 + "\n")
                    # Extract lines starting with [Exp
                    for line in existing_content.split('\n'):
                        if line.strip().startswith('[Exp'):
                            f.write(line + '\n')
                    f.write("\n")
            
            f.write("-" * 80 + "\n")
            f.write("Configuration:\n")
            f.write("-" * 80 + "\n")
            for key, value in self.records['config'].items():
                f.write(f"  {key}: {value}\n")
            f.write("\n")
            
            f.write("-" * 80 + "\n")
            f.write("Results Summary:\n")
            f.write("-" * 80 + "\n")
            # Group results by metric type
            metric_groups = {
                'ma': [], 'mi': [], 'auc': [], 'nmi': [], 'ari': []
            }
            for key in sorted(self.records['summary'].keys()):
                for prefix in metric_groups.keys():
                    if key.startswith(prefix):
                        metric_groups[prefix].append(key)
                        break
            
            for prefix in ['ma', 'mi', 'auc', 'nmi', 'ari']:
                for key in metric_groups[prefix]:
                    stats = self.records['summary'][key]
                    f.write(f"{key}:\n")
                    f.write(f"  Mean: {stats['mean']:.4f}\n")
                    f.write(f"  Std:  {stats['std']:.4f}\n")
                    f.write(f"  Values: {stats['values']}\n\n")
            
            f.write("-" * 80 + "\n")
            f.write("Experiment Details:\n")
            f.write("-" * 80 + "\n")
            for exp in self.records['experiments']:
                f.write(f"Exp {exp['exp_id']}:\n")
                f.write(f"  Train Time: {exp['train_time']:.2f}s\n")
                f.write(f"  Best Epoch: {exp['best_epoch']}\n")
                f.write(f"  Results: {exp['results']}\n")
                f.write(f"  Timestamp: {exp['timestamp']}\n\n")
        
        print(f"\n{'='*80}")
        print(f"Training logs saved:")
        print(f"  JSON: {self.log_file}")
        print(f"  Summary: {self.summary_file}")
        print(f"{'='*80}\n")
