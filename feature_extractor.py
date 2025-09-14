import os 
import numpy as np
import models 
import random
from dataset import skinCancer, bloodmnisit, isic2019, other
from utils import weight_dec_global, weight_vec
import argparse 
import torch as torch
from torch import nn
import math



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
        # dir_name = f"{args.model_name}_{args.lr}lr_{args.dataset_name}_{args.num_clients}Clients_{args.initial_block}to{args.final_block}Blocks_{args.batch_size}Batch__{args.epsilon,args.delta}DP_{method_flag}"
    else:
        mean = 0
        std = 0
        # dir_name = f"{args.model_name}_{args.lr}lr_{args.dataset_name}_{args.num_clients}Clients_{args.initial_block}to{args.final_block}Blocks_{args.batch_size}Batch_{method_flag}"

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
        DATALOADERS, test_loaders, _, _, _, test_loader = other(input_size= args.input_size, batch_size = args.batch_size, root_dir=args.root_dir, csv_file_path=args.csv_file_path, num_workers=args.num_workers, num_clients = args.num_clients, noaugmentation = args.noaugmentation)
        num_channels = 3

    criterion = nn.CrossEntropyLoss()

    fesvibs_network = torch.load(f'{args.save_dir}best_model.pth').to(device)
    
    Split = models.SplitFeSViBS(
        num_clients=args.num_clients, device = device, network = fesvibs_network, 
        criterion = criterion, base_dir=save_dir, 
        initial_block= args.initial_block, final_block= args.final_block,
        )
    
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


    # for client_i in range(args.num_clients):
    Split.extract_feature(0)

if __name__ == "__main__":

    parser = argparse.ArgumentParser(description='Run FeSViBS Experiments')
    parser.add_argument('--dataset_name', type=str, choices=['HAM', 'bloodmnist', 'isic2019', 'other'], help='Dataset Name')
    parser.add_argument('--input_size',  type=int, default= 224, help='Input size --> (input_size, input_size), default : 224')
    parser.add_argument('--local_round',  type=int, default= 2, help='Local round before federation in FeSViBS, default : 2')
    parser.add_argument('--num_workers',  type=int, default= 8, help='Number of workers for dataloaders, default : 8')
    parser.add_argument('--initial_block',  type=int, default= 1, help='Initial Block, default : 1')
    parser.add_argument('--final_block',  type=int, default= 6, help='Final Block, default : 6')
    parser.add_argument('--num_clients',  type=int, default= 6, help='Number of Clients, default : 6')
    parser.add_argument('--model_name', type=str, default= 'vit_base_r50_s16_224', help='Model name from timm library, default: vit_base_r50_s16_224')
    parser.add_argument('--pretrained', type=bool, default= False, help='Pretrained weights flag, default: False')
    parser.add_argument('--fesvibs_arg', type=bool, default= False, help='Flag to indicate whether SViBS or FeSViBS, default: False')
    parser.add_argument('--batch_size',  type=int, default= 32, help='Batch size, default : 32')
    parser.add_argument('--Epochs',  type=int, default= 200, help='Number of Epochs, default : 200')
    parser.add_argument('--opt_name', type=str, choices=['Adam'], default = 'Adam', help='Optimizer name, only ADAM optimizer is available')
    parser.add_argument('--lr',  type=float, default= 1e-4, help='Learning rate, default : 1e-4')
    parser.add_argument('--save_every_epochs',  type=int, default= 10, help='Save metrics every this number of epochs, default: 10')
    parser.add_argument('--seed',  type=int, default= 105, help='Seed, default: 105')
    parser.add_argument('--base_dir', type=str, default= None, help='')
    parser.add_argument('--root_dir', type=str, default= None, help='')
    parser.add_argument('--csv_file_path', type=str, default=None, help='')
    parser.add_argument('--DP', type=bool, default= False, help='Differential Privacy , default: False')
    parser.add_argument('--epsilon',  type=float, default= 0, help='Epsilon Value for differential privacy')
    parser.add_argument('--delta',  type=float, default= 0.00001, help='Delta Value for differential privacy')
    parser.add_argument('--resnet_dropout',  type=float, default= 0.5, help='ResNet Dropout, Default: 0.5')
    parser.add_argument('--num_classes',  type=int, default= 2, help='Number of classes for other dataset, default: 2')
    parser.add_argument('--alpha',  type=float, default= 0, help='Weight of the reg loss, Default: 0')
    parser.add_argument('--dev_id',  type=int, default= 0, help='dev_id, default: 0')
    parser.add_argument('--save_dir', type=str, default= '.', help='Path to the directory where the model will be saved.')
    parser.add_argument('--segmentation', type=bool, default= False, help='Healthy skin segmentation with YCbCr algorithm , default: False')
    parser.add_argument('--prop_type', type=str, choices=['dann', 'circle', 'fedcial'], default = 'none', help='Type of the proposed idea')
    parser.add_argument('--noaugmentation', type=bool, default= False, help='No data augmentation, default: False')
    parser.add_argument('--fed_domain', type=bool, default= False, help='No domain federation, default: False')
    args = parser.parse_args()

    fesvibs(args)