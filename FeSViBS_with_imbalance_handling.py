#!/usr/bin/env python3
"""
Modified FeSViBS.py with class imbalance handling
This is a copy of your original FeSViBS.py with added imbalance handling capabilities
"""

import os 
import numpy as np
import models 
import random
from dataset import skinCancer, bloodmnisit, isic2019, other
from utils import weight_dec_global, weight_vec, calculate_statistics_lab
import argparse 
import torch as torch
from torch import nn
import math

# Import the new loss functions
from loss_functions import get_loss_function, LOSS_CONFIGS
from data_sampling import create_balanced_dataloaders, SAMPLING_CONFIGS
from evaluation_metrics import ImbalanceEvaluator
from comprehensive_fairness_metrics import ComprehensiveFairnessMetrics


def fesvibs(args):
    print(args)
    torch.manual_seed(args.seed)
    random.seed(args.seed)
    np.random.seed(args.seed)

    if args.fesvibs_arg: 
        method_flag = 'FeSViBS'
    else:
        method_flag = 'SViBS'

    if torch.cuda.is_available():
        device = f'cuda:{args.dev_id}'
    else: 
        device = 'cpu'

    if args.DP:
        std = np.sqrt(2 * np.math.log(1.25/args.delta)) / args.epsilon 
        mean=0
    else:
        mean = 0
        std = 0

    save_dir = f'{args.save_dir}' 
    if not os.path.exists(save_dir):
        os.mkdir(save_dir)    

    print(f"Logging to: {save_dir}")

    print('Getting the Dataset and Dataloader!')
    if args.dataset_name == 'HAM': 
        num_classes = 7
        _, _, traindataset, testdataset = skinCancer(input_size= args.input_size, batch_size = args.batch_size, base_dir= args.base_dir, num_workers=args.num_workers)
        num_channels = 3

    elif args.dataset_name == 'bloodmnist':
        num_classes = 8
        _, _, traindataset, testdataset = bloodmnisit(input_size= args.input_size, batch_size = args.batch_size, download= True, num_workers=args.num_workers)
        num_channels = 3

    elif args.dataset_name == 'isic2019': 
        num_classes = 8
        DATALOADERS, _, _, _, _, test_loader = isic2019(input_size= args.input_size, batch_size = args.batch_size, root_dir=args.root_dir, csv_file_path=args.csv_file_path, num_workers=args.num_workers)
        num_channels = 3

    elif args.dataset_name == 'other': 
        num_classes = args.num_classes
        DATALOADERS, test_loaders, _, client_datasets, _, test_loader = other(input_size= args.input_size, batch_size = args.batch_size, root_dir=args.root_dir, csv_file_path=args.csv_file_path, num_workers=args.num_workers, num_clients = args.num_clients, noaugmentation = args.noaugmentation)
        num_channels = 3

    # NEW: Enhanced loss function selection
    if hasattr(args, 'loss_type') and args.loss_type:
        print(f"Using loss function: {args.loss_type}")
        # Prepare loss function parameters based on loss type
        loss_params = {}
        if args.loss_type == 'weighted_ce':
            loss_params['weight_type'] = args.weight_type
        elif args.loss_type == 'focal':
            loss_params['gamma'] = args.gamma
            loss_params['alpha'] = args.focal_alpha
        elif args.loss_type == 'label_smoothing':
            loss_params['smoothing'] = args.smoothing
        
        criterion = get_loss_function(args.loss_type, **loss_params)
    else:
        print("Using default CrossEntropyLoss")
        criterion = nn.CrossEntropyLoss()

    # NEW: Enhanced data sampling
    if hasattr(args, 'sampling_strategy') and args.sampling_strategy != 'none':
        print(f"Using sampling strategy: {args.sampling_strategy}")
        # All sampling strategies need datasets, not DataLoaders
        print("Using client datasets for sampling strategy")
        DATALOADERS = create_balanced_dataloaders(
            client_datasets, 
            args.batch_size, 
            sampling_strategy=args.sampling_strategy,
            num_workers=args.num_workers,
            random_state=args.seed
        )

    # NEW: Initialize imbalance evaluator
    evaluator = ImbalanceEvaluator(num_classes=num_classes)

    fesvibs_network = models.FeSVBiS(
            ViT_name= args.model_name, num_classes= num_classes, alpha = args.alpha, device = device, segmentation = args.segmentation, prop_type = args.prop_type,
            num_clients = args.num_clients, in_channels = num_channels,
            ViT_pretrained= args.pretrained,
            initial_block= args.initial_block, final_block= args.final_block,
            resnet_dropout= args.resnet_dropout, DP=args.DP, mean= mean, std= std,
            dataset_name= args.dataset_name
            ).to(device)
    
    Split = models.SplitFeSViBS(
        num_clients=args.num_clients, device = device, network = fesvibs_network, 
        criterion = criterion, base_dir=save_dir, 
        initial_block= args.initial_block, final_block= args.final_block,
        skip_model_saving=args.skip_model_saving,
        )
    
    # Enable comprehensive fairness metrics if requested
    if args.use_comprehensive_fairness:
        Split.enable_comprehensive_fairness(args)
    
    if args.dataset_name == 'isic2019':
        Split.CLIENTS_DATALOADERS = DATALOADERS
        Split.testloader = test_loader
    elif args.dataset_name == 'other':
        Split.CLIENTS_DATALOADERS = DATALOADERS
        Split.testloaders = test_loaders
    else:
        print('Distribute Images Among Clients')
        Split.distribute_images(dataset_name=args.dataset_name, train_data= traindataset,test_data= testdataset ,batch_size = args.batch_size)  

    Split.set_optimizer(args.opt_name, lr = args.lr)
    Split.init_logs()

    print('Start Training! \n')

    for r in range(args.Epochs):
        print(f"Round {r+1} / {args.Epochs}")
        
        # Set current epoch, fold, and seed for comprehensive fairness metrics
        if Split.use_comprehensive_fairness:
            Split.current_epoch = r
            Split.current_fold = getattr(args, 'fold', None)
            Split.current_seed = getattr(args, 'seed', None)
        
        agg_weights = None
        if args.prop_type == 'dann' or args.prop_type == 'fedcial':
            Split.network.alpha = 2 / (1 + math.exp(-10 * (r / args.Epochs))) - 1
        for client_i in range(args.num_clients):
            weight_dict = Split.train_round(client_i)
            if client_i == 0: 
                agg_weights = weight_dict
            else: 
                agg_weights['blocks'] +=  weight_dict['blocks']
                agg_weights['cls'] +=  weight_dict['cls']
                agg_weights['pos_embed'] +=  weight_dict['pos_embed']
                
        agg_weights['blocks'] /= args.num_clients
        agg_weights['cls'] /= args.num_clients
        agg_weights['pos_embed'] /= args.num_clients  

        
        Split.network.vit.blocks = weight_dec_global(
            Split.network.vit.blocks,
            agg_weights['blocks'].to(device)
            )
        
        Split.network.vit.cls_token.data = agg_weights['cls'].to(device) + 0.0
        Split.network.vit.pos_embed.data = agg_weights['pos_embed'].to(device) + 0.0

        if args.fesvibs_arg and ((r+1) % args.local_round == 0 and r!= 0):
                print('========================== \t \t Federation \t \t ==========================')
                tails_weights = []
                head_weights = []
                
                if args.prop_type == 'fedcial' and args.fed_domain:
                    domain_weights = []
                    for head, tail, domain in zip(Split.network.resnet50_clients, Split.network.mlp_clients_tail, Split.network.domain_classifier):
                        head_weights.append(weight_vec(head).detach().cpu())
                        tails_weights.append(weight_vec(tail).detach().cpu())
                        domain_weights.append(weight_vec(domain).detach().cpu())
                    
                    mean_avg_tail = torch.mean(torch.stack(tails_weights), axis = 0)
                    mean_avg_head = torch.mean(torch.stack(head_weights), axis = 0)
                    mean_avg_domain = torch.mean(torch.stack(domain_weights), axis = 0)

                    for i in range(args.num_clients):
                        Split.network.mlp_clients_tail[i] = weight_dec_global(Split.network.mlp_clients_tail[i], 
                                                                            mean_avg_tail.to(device))
                        Split.network.resnet50_clients[i] = weight_dec_global(Split.network.resnet50_clients[i], 
                                                                            mean_avg_head.to(device))
                        Split.network.domain_classifier[i] = weight_dec_global(Split.network.domain_classifier[i], 
                                                                            mean_avg_domain.to(device))
                else:
                    for head, tail in zip(Split.network.resnet50_clients, Split.network.mlp_clients_tail):
                        head_weights.append(weight_vec(head).detach().cpu())
                        tails_weights.append(weight_vec(tail).detach().cpu())
                    
                    mean_avg_tail = torch.mean(torch.stack(tails_weights), axis = 0)
                    mean_avg_head = torch.mean(torch.stack(head_weights), axis = 0)
                    
                    for i in range(args.num_clients):
                        Split.network.mlp_clients_tail[i] = weight_dec_global(Split.network.mlp_clients_tail[i], 
                                                                            mean_avg_tail.to(device))
                        Split.network.resnet50_clients[i] = weight_dec_global(Split.network.resnet50_clients[i], 
                                                                            mean_avg_head.to(device))
       
        for client_i in range(args.num_clients):
            Split.fed_eval_round(client_i)
        
        # NEW: Check and save best model based on global fairness score
        # This must be called AFTER all clients are evaluated
        Split.check_and_save_best_fairness_model(current_epoch=r+1)
        
        # Report fairness metrics every 10 epochs
        if args.track_fairness_metrics and (r+1) % 10 == 0:
            if Split.use_comprehensive_fairness:
                print('=== COMPREHENSIVE FAIRNESS METRICS ===')
                print(Split.comprehensive_fairness_metrics.get_comprehensive_summary())
                
                if args.save_fairness_plots:
                    plot_path = os.path.join(save_dir, f'comprehensive_fairness_plots_epoch_{r+1}.png')
                    Split.comprehensive_fairness_metrics.plot_comprehensive_fairness_trends(save_path=plot_path, show_plots=False)
            else:
                print('=== FAIRNESS METRICS ===')
                print(Split.fairness_metrics.get_fairness_summary())
                
                if args.save_fairness_plots:
                    plot_path = os.path.join(save_dir, f'fairness_plots_epoch_{r+1}.png')
                    Split.fairness_metrics.plot_fairness_trends(save_path=plot_path)
            
        print('---------')

        if (r+1) % args.save_every_epochs == 0 and r != 0: 
            Split.save_pickles(save_dir)
        print('============================================')
    
    # Save comprehensive fairness metrics at the end
    if Split.use_comprehensive_fairness:
        print('Saving comprehensive fairness metrics...')
        comprehensive_metrics_path = os.path.join(save_dir, 'comprehensive_fairness_metrics.pkl')
        Split.comprehensive_fairness_metrics.save_comprehensive_results(comprehensive_metrics_path)
        
        # Export to CSV for analysis
        csv_path = os.path.join(save_dir, 'comprehensive_fairness_results.csv')
        Split.comprehensive_fairness_metrics.export_to_csv(csv_path)
        
        # Generate final comprehensive summary
        final_summary = Split.comprehensive_fairness_metrics.get_comprehensive_summary()
        summary_path = os.path.join(save_dir, 'final_comprehensive_fairness_summary.txt')
        with open(summary_path, 'w') as f:
            f.write(final_summary)
        
        print(f'✅ Comprehensive fairness metrics saved to: {save_dir}')
        print('Final comprehensive fairness summary:')
        print(final_summary)
    
    Split.show_report()

if __name__ == "__main__":

    # Helper function to parse boolean arguments correctly
    def str2bool(v):
        if isinstance(v, bool):
            return v
        if v.lower() in ('yes', 'true', 't', 'y', '1'):
            return True
        elif v.lower() in ('no', 'false', 'f', 'n', '0'):
            return False
        else:
            raise argparse.ArgumentTypeError('Boolean value expected.')

    parser = argparse.ArgumentParser(description='Run FeSViBS Experiments with Class Imbalance Handling')
    parser.add_argument('--dataset_name', type=str, choices=['HAM', 'bloodmnist', 'isic2019', 'other'], help='Dataset Name')
    parser.add_argument('--input_size',  type=int, default= 224, help='Input size --> (input_size, input_size), default : 224')
    parser.add_argument('--local_round',  type=int, default= 2, help='Local round before federation in FeSViBS, default : 2')
    parser.add_argument('--num_workers',  type=int, default= 8, help='Number of workers for dataloaders, default : 8')
    parser.add_argument('--initial_block',  type=int, default= 1, help='Initial Block, default : 1')
    parser.add_argument('--final_block',  type=int, default= 6, help='Final Block, default : 6')
    parser.add_argument('--num_clients',  type=int, default= 6, help='Number of Clients, default : 6')
    parser.add_argument('--model_name', type=str, default= 'vit_base_r50_s16_224', help='Model name from timm library, default: vit_base_r50_s16_224')
    parser.add_argument('--pretrained', type=str2bool, default= False, help='Pretrained weights flag, default: False')
    parser.add_argument('--fesvibs_arg', type=str2bool, default= False, help='Flag to indicate whether SViBS or FeSViBS, default: False')
    parser.add_argument('--batch_size',  type=int, default= 32, help='Batch size, default : 32')
    parser.add_argument('--Epochs',  type=int, default= 200, help='Number of Epochs, default : 200')
    parser.add_argument('--opt_name', type=str, choices=['Adam'], default = 'Adam', help='Optimizer name, only ADAM optimizer is available')
    parser.add_argument('--lr',  type=float, default= 1e-4, help='Learning rate, default : 1e-4')
    parser.add_argument('--save_every_epochs',  type=int, default= 10, help='Save metrics every this number of epochs, default: 10')
    parser.add_argument('--seed',  type=int, default= 105, help='Seed, default: 105')
    parser.add_argument('--base_dir', type=str, default= None, help='')
    parser.add_argument('--root_dir', type=str, default= None, help='')
    parser.add_argument('--csv_file_path', type=str, default=None, help='')
    parser.add_argument('--DP', type=str2bool, default= False, help='Differential Privacy , default: False')
    parser.add_argument('--epsilon',  type=float, default= 0, help='Epsilon Value for differential privacy')
    parser.add_argument('--delta',  type=float, default= 0.00001, help='Delta Value for differential privacy')
    parser.add_argument('--resnet_dropout',  type=float, default= 0.5, help='ResNet Dropout, Default: 0.5')
    parser.add_argument('--num_classes',  type=int, default= 2, help='Number of classes for other dataset, default: 2')
    parser.add_argument('--alpha',  type=float, default= 0, help='Weight of the reg loss, Default: 0')
    parser.add_argument('--dev_id',  type=int, default= 0, help='dev_id, default: 0')
    parser.add_argument('--save_dir', type=str, default= '.', help='Path to the directory where the model will be saved.')
    parser.add_argument('--segmentation', type=str2bool, default= False, help='Healthy skin segmentation with YCbCr algorithm , default: False')
    parser.add_argument('--prop_type', type=str, choices=['dann', 'circle', 'fedcial'], default = 'fedcial', help='Type of the proposed idea')
    parser.add_argument('--noaugmentation', type=str2bool, default= False, help='No data augmentation, default: False')
    parser.add_argument('--fed_domain', type=str2bool, default= False, help='No domain federation, default: False')
    parser.add_argument('--use_data_driven_fst', type=str2bool, default= False, help='Use data-driven FST assignment instead of hardcoded, default: False')
    parser.add_argument('--track_fairness_metrics', type=str2bool, default= True, help='Track fairness metrics across FST categories, default: True')
    parser.add_argument('--use_comprehensive_fairness', type=str2bool, default= False, help='Use comprehensive fairness metrics with advanced analysis, default: False')
    parser.add_argument('--save_fairness_plots', type=str2bool, default= False, help='Save fairness visualization plots, default: False')
    parser.add_argument('--fold', type=int, default= None, help='Cross-validation fold number')
    parser.add_argument('--skip_model_saving', type=str2bool, default=False, help='Skip saving model checkpoints to save storage, default: False')
    
    # NEW: Class imbalance handling arguments
    parser.add_argument('--loss_type', type=str, default=None, 
                       choices=['ce', 'weighted_ce', 'focal', 'combined', 'cost_sensitive', 'label_smoothing'],
                       help='Loss function type for class imbalance handling')
    parser.add_argument('--sampling_strategy', type=str, default='none',
                       choices=['none', 'weighted', 'balanced_batch', 'smote', 'adasyn'],
                       help='Data sampling strategy for class imbalance handling')
    
    # Loss function specific parameters
    parser.add_argument('--weight_type', type=str, default='balanced',
                       choices=['balanced', 'balanced_subsample'],
                       help='Weight type for weighted cross entropy loss')
    parser.add_argument('--gamma', type=float, default=2.0,
                       help='Gamma parameter for focal loss')
    parser.add_argument('--focal_alpha', type=float, default=1.0,
                       help='Alpha parameter for focal loss')
    parser.add_argument('--smoothing', type=float, default=0.1,
                       help='Smoothing parameter for label smoothing loss')
    
    args = parser.parse_args()

    fesvibs(args)

