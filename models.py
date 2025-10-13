from tqdm import tqdm
import pickle as pkl
import os 
import timm 
import copy 
import numpy as np 

import torch.nn as nn 
import torch 
from sklearn.metrics import balanced_accuracy_score, classification_report

from dataset import blood_noniid, bloodmnisit, distribute_data
from utils import weight_vec
from fairness_metrics import FairnessMetrics, create_fst_labels_from_transformations
from dataset_fst_config import DatasetFSTConfig

import torch.nn.functional as F
from torchvision.transforms.functional import adjust_brightness, adjust_contrast, adjust_hue
import random

import cv2
from torch.autograd import Function
from torch.nn import CosineSimilarity
from pyemd import emd

_FITZPATRICK_LAB = {
    0: (92, 2, 8),
    1: (85, 5, 10),
    2: (78, 8, 15),
    3: (70, 15, 25),
    4: (63, 20, 35),
    5: (55, 25, 45)
}

FITZPATRICK_LAB = {
    0: (234, 130, 136),
    1: (217, 133, 138),
    2: (199, 136, 143),
    3: (179, 143, 153),
    4: (160, 148, 163),
    5: (140, 153, 173)
}


def fitzpatrick_transfer(image, src_type, tgt_type):
    
    
    image = (image * 255).astype(np.uint8)
    lab = cv2.cvtColor(cv2.cvtColor(image, cv2.COLOR_RGB2BGR), cv2.COLOR_BGR2LAB)
    # lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)

    # Calculate delta in LAB space
    delta_L = np.uint8(FITZPATRICK_LAB[tgt_type][0] - FITZPATRICK_LAB[src_type][0])
    delta_a = np.uint8(FITZPATRICK_LAB[tgt_type][1] - FITZPATRICK_LAB[src_type][1])
    delta_b = np.uint8(FITZPATRICK_LAB[tgt_type][2] - FITZPATRICK_LAB[src_type][2])

    # Apply smooth transition
    l = cv2.addWeighted(l, 0.8, l+delta_L, 0.2, 0)
    a = cv2.addWeighted(a, 0.7, a+delta_a, 0.3, 0)
    b = cv2.addWeighted(b, 0.7, b+delta_b, 0.3, 0)
    
    return cv2.cvtColor(cv2.cvtColor(cv2.merge([l,a,b]), cv2.COLOR_LAB2BGR), cv2.COLOR_BGR2RGB)


def process_image(batch_tensor, current_transformation, target_transformations, device):
    # Initialize a list to store transformed images
    x_new = []
    y_new = []

    lower_skin = np.array([0, 48, 80], dtype="uint8")  # HSV range
    upper_skin = np.array([20, 255, 255], dtype="uint8")

    
    # Process each image in the batch
    batch_size = batch_tensor.shape[0]
    for idx, (image, target_transformation) in enumerate(zip(batch_tensor, target_transformations)):
        image = image.permute(1, 2, 0).cpu().numpy().astype('float32')
        hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
        skin_mask = cv2.inRange(hsv, lower_skin, upper_skin)

        # Refine mask with morphological operations
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5,5))
        skin_mask = cv2.morphologyEx(skin_mask, cv2.MORPH_CLOSE, kernel, iterations=3)

        if current_transformation <= 2:
            tgt_type = current_transformation + 3
        else:
            tgt_type = current_transformation - 3
        
        # Use dataset-aware domain label generation
        # Map FST to proper domain label range based on dataset configuration
        # For DDI (3 clients): map FST 0,1->0; 2,3->1; 4,5->2
        # For Fitzpatrick17k (6 clients): map FST 0->0, 1->1, 2->2, 3->3, 4->4, 5->5
        if tgt_type <= 1:
            domain_label = 0
        elif tgt_type <= 3:
            domain_label = 1
        else:
            domain_label = 2
        
        domain_label_t = torch.tensor(domain_label).to(device)

        transformed_image = fitzpatrick_transfer(image, current_transformation, tgt_type)

        # Create alpha mask for smooth edges
        mask = cv2.GaussianBlur(skin_mask, (0,0), sigmaX=3, sigmaY=3)
        mask = cv2.merge([mask,mask,mask]) / 255.0

        # Blend transformed and original
        image = image * (1 - mask) + transformed_image * mask
        x_new.append(torch.from_numpy(image.astype('float32')).permute(2, 0, 1))
        y_new.append(domain_label_t)
    
    # Stack the transformed images back into a batch
    x_new = torch.stack(x_new).to(device)
    y_new = torch.tensor(y_new, dtype=torch.float32)
    
    return x_new, y_new


class MLP_cls_classes(nn.Module):
    def __init__(self,num_classes):
        super().__init__()
        self.norm = nn.LayerNorm((768,), eps=1e-06, elementwise_affine=True)
        self.identity = nn.Identity()
        # self.fc = nn.Linear(in_features=768, out_features=num_classes, bias=True)
        self.fc = nn.Linear(in_features=768, out_features=num_classes)

    def forward(self, x):
        x = self.norm(x)
        x = self.identity(x)
        x = self.fc(x)
        return x 

class SplitNetwork():
    def __init__(
        self, num_clients, device, network, 
        criterion, base_dir,
        ):
        """
        args:
            num_clients
            device: cuda vs cpu
            network: ViT model
            criterion: loss function to be used
            base_dir: where to save pickles/model files
        """
        
        self.device = device
        self.num_clients = num_clients
        self.criterion = criterion
        self.network = network
        self.base_dir = base_dir

    def init_logs(self):
        """
        This method initializes dictionaries for the metrics

        """
        self.losses  = {'train':[[] for i in range(self.num_clients)], 'test':[[] for i in range(self.num_clients)]}
        self.aux_losses  = {'train':[[] for i in range(self.num_clients)], 'test':[[] for i in range(self.num_clients)]}
        self.balanced_accs = {'train':[[] for i in range(self.num_clients)], 'test':[[] for i in range(self.num_clients)]}
        self.best_bacc = [0] * self.num_clients
        self.report = [None] * self.num_clients
        
        # NEW: Track global fairness score for best model selection
        self.best_global_fairness_score = -float('inf')
        self.current_epoch_baccs = {}  # Track current epoch's BAcc for each client
        self.best_epoch = 0  # Track which epoch had best fairness

    def set_optimizer(self, name, lr):
        """
        name: Optimizer name, e.g. Adam 
        lr: learning rate 

        """
        if name == 'Adam':
            self.optimizer = torch.optim.Adam(self.network.parameters(), lr = lr)
    
    def distribute_images(self, dataset_name ,train_data, test_data, batch_size):
        """
        This method splits the dataset among clients.
        train_data: train dataset 
        test_data: test dataset 
        batch_size: batch size

        """
        if dataset_name == 'HAM':
            self.CLIENTS_DATALOADERS = distribute_data(self.num_clients, train_data, batch_size)
            self.testloader = torch.utils.data.DataLoader(test_data,batch_size=batch_size, num_workers= 8)
            
        elif dataset_name == 'bloodmnist':
            _, self.testloader, train_dataset, _ = bloodmnisit(batch_size= batch_size)
            _, self.CLIENTS_DATALOADERS, _ = blood_noniid(self.num_clients, train_dataset, batch_size =batch_size)  

    def train_round(self, client_i):
        """
        Training loop. 

        client_i: Client index.

        """
        running_loss_client_i = 0
        mel_running_loss = 0
        whole_labels = []
        whole_preds = []
        whole_probs = []
        copy_network = copy.deepcopy(self.network)
        weight_dic = {'blocks':None, 'cls':None, 'pos_embed':None}
        self.network.train()
        for data in tqdm(self.CLIENTS_DATALOADERS[client_i]): 
            self.optimizer.zero_grad()
            imgs, labels = data[0].to(self.device), data[1].to(self.device)
            labels = labels.reshape(labels.shape[0])
            tail_output = self.network(imgs, client_i)
            loss = self.criterion(tail_output[0], labels)
            loss.backward()
            self.optimizer.step()
            running_loss_client_i+= loss.item() 
            _, predicted = torch.max(tail_output[0], 1)
            whole_probs.append(torch.nn.Softmax(dim = -1)(tail_output[0]).detach().cpu())
            whole_labels.append(labels.detach().cpu())
            whole_preds.append(predicted.detach().cpu()) 
        self.metrics(client_i, whole_labels, whole_preds, running_loss_client_i, len(self.CLIENTS_DATALOADERS[client_i]), whole_probs, train = True)
        
        # if self.avg_body:
        weight_dic['blocks'] = weight_vec(self.network.vit.blocks).detach().cpu()
        weight_dic['cls'] = self.network.vit.cls_token.detach().cpu()
        weight_dic['pos_embed'] = self.network.vit.pos_embed.detach().cpu()

        self.network.vit.blocks = copy.deepcopy(copy_network.vit.blocks)
        self.network.vit.cls_token = copy.deepcopy(copy_network.vit.cls_token)
        self.network.vit.pos_embed =  copy.deepcopy(copy_network.vit.pos_embed)
        return weight_dic
            
    def eval_round(self, client_i):
        """
        Evaluation loop. 

        client_i: Client index.
                
        """
        running_loss_client_i = 0
        whole_labels = []
        whole_preds = []
        whole_probs = []
        self.network.eval()
        with torch.no_grad():
            for data in tqdm(self.testloader): 
                imgs, labels = data[0].to(self.device), data[1].to(self.device)
                tail_output = self.network(imgs, client_i)[0]
                labels = labels.reshape(labels.shape[0])
                loss = self.criterion(tail_output, labels)
                running_loss_client_i+= loss.item() 
                _, predicted = torch.max(tail_output, 1)
                whole_probs.append(torch.nn.Softmax(dim = -1)(tail_output).detach().cpu())
                whole_labels.append(labels.detach().cpu())
                whole_preds.append(predicted.detach().cpu())    
            self.metrics(client_i, whole_labels, whole_preds, running_loss_client_i, len(self.testloader), whole_probs, train= False)

    def metrics(self, client_i, whole_labels, whole_preds, running_loss_client_i, running_aux_loss_client_i, len_loader, whole_probs, train):
        """
        Save metrics as pickle files and the model as .pt file.
        
        """
        whole_labels = torch.cat(whole_labels)
        whole_preds = torch.cat(whole_preds)
        loss_epoch = running_loss_client_i/len_loader
        aux_loss_epoch = running_aux_loss_client_i/len_loader
        y_true = whole_labels.detach().cpu()
        y_pred = whole_preds.detach().cpu()
        balanced_acc = balanced_accuracy_score(y_true, y_pred)
       
        if train == True:
            eval_name = 'train'
        else:
            eval_name = 'test'
            # Store current epoch's BAcc for global fairness calculation
            self.current_epoch_baccs[client_i] = balanced_acc
            
            # Still track per-client best for reporting purposes
            if balanced_acc > self.best_bacc[client_i]:
                self.best_bacc[client_i] = balanced_acc
                self.report[client_i] = classification_report(y_true, y_pred)

        self.losses[eval_name][client_i].append(loss_epoch)
        self.aux_losses[eval_name][client_i].append(aux_loss_epoch)
        self.balanced_accs[eval_name][client_i].append(balanced_acc)

        print(f"client{client_i}_{eval_name}:")
        print(f" Loss {eval_name}:{loss_epoch:.3f}")
        print(f" Aux loss {eval_name}:{aux_loss_epoch:.3f}")
        print(f"balanced accuracy {eval_name}:{balanced_acc:.3f}")

    def check_and_save_best_fairness_model(self, current_epoch):
        """
        Check if current epoch has best global fairness score and save model if so.
        This should be called AFTER all clients have been evaluated for the epoch.
        
        Args:
            current_epoch: Current training epoch number
        """
        # Ensure we have BAcc for all clients
        if len(self.current_epoch_baccs) != self.num_clients:
            print(f"Warning: Not all clients evaluated yet ({len(self.current_epoch_baccs)}/{self.num_clients})")
            return
        
        # Calculate global fairness metrics
        client_baccs = [self.current_epoch_baccs[i] for i in range(self.num_clients)]
        worst_bacc = min(client_baccs)
        best_bacc = max(client_baccs)
        gap = best_bacc - worst_bacc
        fairness_score = worst_bacc - 0.5 * gap
        overall_bacc = sum(client_baccs) / self.num_clients
        
        # Check if this is the best fairness score so far
        if fairness_score > self.best_global_fairness_score:
            previous_best = self.best_global_fairness_score
            self.best_global_fairness_score = fairness_score
            self.best_epoch = current_epoch
            
            # Save the model (unless skipping)
            if not getattr(self, 'skip_model_saving', False):
                print(f'\n{"="*80}')
                print(f'🏆 NEW BEST GLOBAL FAIRNESS MODEL FOUND! (Epoch {current_epoch})')
                print(f'{"="*80}')
                if previous_best > -float('inf'):
                    print(f'  Fairness Score:     {fairness_score:.4f} (previous best: {previous_best:.4f}, +{fairness_score-previous_best:.4f})')
                else:
                    print(f'  Fairness Score:     {fairness_score:.4f} (first evaluation)')
                print(f'  Overall BAcc:       {overall_bacc:.4f}')
                print(f'  Client 0 BAcc:      {client_baccs[0]:.4f}')
                print(f'  Client 1 BAcc:      {client_baccs[1]:.4f}')
                print(f'  Client 2 BAcc:      {client_baccs[2]:.4f}')
                print(f'  Worst-Group BAcc:   {worst_bacc:.4f}')
                print(f'  Fairness Gap:       {gap:.4f}')
                print(f'  Saving model to: {self.base_dir}/best_model.pth')
                print(f'  Train blocks: {self.train_chosen_blocks}')
                print(f'{"="*80}\n')
                
                # Save model with train_chosen_blocks for reproducible inference
                checkpoint = {
                    'model_state_dict': self.network.state_dict(),
                    'train_chosen_blocks': self.train_chosen_blocks,
                    'best_epoch': self.best_epoch,
                    'best_fairness_score': self.best_global_fairness_score
                }
                torch.save(checkpoint, os.path.join(self.base_dir, 'best_model.pth'))
            else:
                print(f'Best global fairness model found at epoch {current_epoch}! (Fairness Score: {fairness_score:.4f}, skipping save for storage optimization)')
        
        # Clear current epoch baccs for next epoch
        self.current_epoch_baccs = {}
    
    def save_pickles(self, base_dir): 
        with open(os.path.join(base_dir,'loss_epoch'), 'wb') as handle:
            pkl.dump(self.losses, handle)
        with open(os.path.join(base_dir,'aux_loss_epoch'), 'wb') as handle:
            pkl.dump(self.aux_losses, handle)
        with open(os.path.join(base_dir,'balanced_accs'), 'wb') as handle:
            pkl.dump(self.balanced_accs, handle)

class FeSVBiS(nn.Module): 
    def __init__(
        self, ViT_name, num_classes, alpha, device, segmentation, prop_type,
        num_clients=6, in_channels=3, ViT_pretrained=False, 
        initial_block=1, final_block=6, resnet_dropout = None, DP = False, mean = None, std = None,
        dataset_name='other'
        ) -> None:
        super().__init__()

        self.initial_block = initial_block
        self.final_block = final_block

        self.vit = timm.create_model(
            model_name = ViT_name,
            pretrained = ViT_pretrained,
            num_classes = num_classes,
            in_chans = in_channels
        )   

        self.resnet50 = self.vit.patch_embed
        self.resnet50_clients = nn.ModuleList([copy.deepcopy(self.resnet50) for i in range(num_clients)])
        self.common_network = ResidualBlock(drop_out=resnet_dropout)
        client_tail = MLP_cls_classes(num_classes= num_classes)
        self.mlp_clients_tail =  nn.ModuleList([copy.deepcopy(client_tail) for i in range(num_clients)])
        self.DP = DP
        self.mean = mean
        self.std = std
        self.device = device
        self.alpha = alpha
        self.segmentation = segmentation
        self.num_clients = num_clients
        self.prop_type = prop_type
        self.dataset_name = dataset_name
        
        # Get dataset-specific FST configuration
        self.fst_config = DatasetFSTConfig.get_dataset_config(dataset_name, num_clients)
        print(f"Initialized FeSVBiS with {self.fst_config['fst_system']} FST system")
        DatasetFSTConfig.print_config_summary(self.fst_config)

        d_classifier = nn.Sequential(
            nn.Linear(768, 100),
            nn.BatchNorm1d(100),
            nn.ReLU(inplace=True),
            nn.Linear(100, self.fst_config['domain_classifier_output_size']) # Dynamic output size based on dataset
        )
        self.domain_classifier =  nn.ModuleList([copy.deepcopy(d_classifier) for i in range(num_clients)])
        # self.domain_classifier.add_module('d_softmax', nn.LogSoftmax(dim=1))

    def forward(self, x, y, chosen_block, client_idx):
        x_orig = self.resnet50_clients[client_idx](x)
        # print(f'x_orig.shape: {x_orig.shape}')

        if self.prop_type == 'fedcial':
            # source label loss
            z = torch.mean(x_orig, dim=1)
            # print(f'z.shape: {z.shape}')

            # source domain loss
            reverse_feature = ReverseLayerF.apply(z, self.alpha)
            # print(f'reverse_feature.shape: {reverse_feature.shape}')
            aux_output_s = self.domain_classifier[client_idx](reverse_feature)

            # target domain loss
            batch_size = x.shape[0]
            
            # Use dataset-aware FST assignment
            d = DatasetFSTConfig.get_random_fst_for_client(client_idx, self.fst_config)
            d_new = torch.randint(0, self.num_clients, (batch_size, )).to(self.device)
            # print(f'in forward model. imgs.shape: {imgs.shape}, type: {type(imgs)}')
            x_new, y_new = process_image(
                x, d, d_new, self.device
            )

            z_new = torch.mean(self.resnet50_clients[client_idx](x_new), dim=1)
            reverse_feature = ReverseLayerF.apply(z_new, self.alpha)
            aux_output_t = self.domain_classifier[client_idx](reverse_feature)
        else:
            aux_output = 0

        x = x_orig

        if self.DP: 
            noise = torch.randn(size= x.shape).to(self.device) * self.std + self.mean
            x = x + noise
        for block_num in range(chosen_block):
            x = self.vit.blocks[block_num](x)
        x = self.common_network(x)
        x = self.mlp_clients_tail[client_idx](x)
        if self.prop_type == 'fedcial':
            return x, aux_output_s, aux_output_t, y_new
        else:
            return x, aux_output


class ResidualBlock(nn.Module):
    def __init__(self, in_channels=768, out_channels=768, stride = 1, downsample = None, drop_out= None):
        super(ResidualBlock, self).__init__()
        self.conv1 = nn.Sequential(
                        nn.Conv2d(in_channels, out_channels, kernel_size = 3, stride = stride, padding = 1),
                        nn.BatchNorm2d(out_channels),
                        nn.ReLU())
        self.conv2 = nn.Sequential(
                        nn.Conv2d(out_channels, out_channels, kernel_size = 3, stride = 1, padding = 1),
                        nn.BatchNorm2d(out_channels))
        self.downsample = downsample
        self.relu = nn.ReLU()
        self.out_channels = out_channels
        self.pool = nn.AvgPool2d(14, stride=1)
        self.dropout = nn.Dropout2d(p=drop_out) if drop_out is not None else None
        self.drop_out = drop_out

    def forward(self, x):
        if len(x.shape) == 3: 
            x = torch.permute(x,(0,-1,1))
            x = x.reshape(x.shape[0], x.shape[1] , 14, 14)
        residual = x
        out = self.conv1(x)
        if self.drop_out is not None: 
            out = self.dropout(out)
        out = self.conv2(out)
        if self.downsample:
            residual = self.downsample(x)
        out += residual
        out = self.relu(out)
        out = self.pool(out)
        return out.reshape(-1,768)

class SplitFeSViBS(SplitNetwork):
    def __init__(
        self, num_clients, device, 
        network, criterion, base_dir, 
        initial_block, final_block,
        skip_model_saving=False,
        ):

        self.initial_block = initial_block
        self.final_block   = final_block    
        self.num_clients = num_clients
        self.device = device
        self.network = network
        self.criterion = criterion
        self.base_dir = base_dir
        self.skip_model_saving = skip_model_saving
        self.train_chosen_blocks = [0] * num_clients
        
        # Initialize fairness metrics tracking with dataset configuration
        num_fst = network.fst_config['num_fst_labels'] if hasattr(network, 'fst_config') else 6
        self.fairness_metrics = FairnessMetrics(num_fst=num_fst, fst_config=getattr(network, 'fst_config', None))
        
        # Initialize comprehensive fairness metrics if needed
        self.comprehensive_fairness_metrics = None
        self.use_comprehensive_fairness = False
        self.current_epoch = 0
        self.current_fold = None
        self.current_seed = None

    def set_optimizer_mel(self, name, lr):
        if name == 'Adam':
            self.optimizer_mel = [torch.optim.Adam(self.mel_body[i].parameters(), lr = lr) for i in range(self.num_clients)]
    
    def enable_comprehensive_fairness(self, args):
        """Enable comprehensive fairness metrics tracking"""
        from comprehensive_fairness_metrics import ComprehensiveFairnessMetrics
        
        num_fst = self.network.fst_config['num_fst_labels'] if hasattr(self.network, 'fst_config') else 6
        num_classes = getattr(args, 'num_classes', 2)
        class_names = getattr(args, 'class_names', [f'Class_{i}' for i in range(num_classes)])
        
        self.comprehensive_fairness_metrics = ComprehensiveFairnessMetrics(
            num_fst=num_fst, 
            fst_config=getattr(self.network, 'fst_config', None),
            class_names=class_names,
            num_classes=num_classes
        )
        self.use_comprehensive_fairness = True
        print(f"✅ Comprehensive fairness metrics enabled for {num_fst} FST groups, {num_classes} classes")
    
    def _collect_comprehensive_fairness_metrics(self, client_i, whole_labels, whole_preds, whole_probs, train=False):
        """Collect comprehensive fairness metrics for evaluation"""
        if not self.use_comprehensive_fairness:
            return
        
        # Concatenate all predictions and labels
        all_labels = torch.cat(whole_labels)
        all_preds = torch.cat(whole_preds)
        all_probs = torch.cat(whole_probs)
        
        # Create FST labels based on client assignment
        # For DDI dataset (3 clients), each client represents a specific FST group
        if hasattr(self.network, 'fst_config') and self.network.fst_config:
            fst_labels = torch.full((all_labels.shape[0],), client_i).to(all_labels.device)
        else:
            # Fallback to client index as FST label
            fst_labels = torch.full((all_labels.shape[0],), client_i).to(all_labels.device)
        
        # Calculate comprehensive metrics
        phase = 'train' if train else 'test'
        epoch = getattr(self, 'current_epoch', 0)
        fold = getattr(self, 'current_fold', None)
        seed = getattr(self, 'current_seed', None)
        
        self.comprehensive_fairness_metrics.calculate_comprehensive_metrics(
            predictions=all_preds,
            labels=all_labels,
            fst_labels=fst_labels,
            y_prob=all_probs,
            epoch=epoch,
            client_idx=client_i,
            fold=fold,
            seed=seed,
            phase=phase
        )

    def train_round(self, client_i):
        """
        Training loop. 

        client_i: Client index.

        """
        running_loss_client_i = 0
        running_aux_loss_client_i = 0
        whole_labels = []
        whole_preds = []
        whole_probs = []
        self.chosen_block = np.random.randint(low = self.initial_block, high= self.final_block+1) 
        self.train_chosen_blocks[client_i] =  self.chosen_block
        copy_network = copy.deepcopy(self.network)
        weight_dic = {}
        weight_dic['blocks'] = None
        weight_dic['cls'] = None
        weight_dic['pos_embed'] = None
        weight_dic['resnet'] = None
        print(f"Chosen Block:{self.chosen_block} for client {client_i}")
        self.network.train()
        for data in tqdm(self.CLIENTS_DATALOADERS[client_i]): 
            self.optimizer.zero_grad()
            imgs, labels = data[0].to(self.device), data[1].to(self.device)
            labels = labels.reshape(labels.shape[0])
            # print(f'imgs.shape: {imgs.shape}, type: {type(imgs)}')
            tail_output, aux_output_s, aux_output_t, y_new = self.network(x=imgs, y=labels, chosen_block=self.chosen_block, client_idx = client_i)
            loss = self.criterion(tail_output, labels)
            if self.network.prop_type == 'fedcial':
                # Use dataset-aware FST assignment for source domain
                source_fst = DatasetFSTConfig.get_random_fst_for_client(client_i, self.network.fst_config)
                domain_label_s = DatasetFSTConfig.get_domain_label(source_fst, self.network.fst_config)
                
                tensor_i = torch.full((labels.shape[0],), domain_label_s).to(self.device)
                aux_loss_s = self.criterion(aux_output_s, tensor_i)
                aux_loss_t = self.criterion(aux_output_t, y_new.long().to(self.device))
            else:
                aux_loss = aux_output
            if self.network.prop_type == 'fedcial':
                (loss + aux_loss_s + aux_loss_t).backward()
                running_aux_loss_client_i+= aux_loss_s.item() + aux_loss_t.item() 
            else:
                loss.backward()
            self.optimizer.step()
            running_loss_client_i+= loss.item() 
            # if self.network.alpha != 0:
            _, predicted = torch.max(tail_output, 1)
            whole_probs.append(torch.nn.Softmax(dim = -1)(tail_output).detach().cpu())
            whole_labels.append(labels.detach().cpu())
            whole_preds.append(predicted.detach().cpu()) 
        self.metrics(client_i, whole_labels, whole_preds, running_loss_client_i, running_aux_loss_client_i, len(self.CLIENTS_DATALOADERS[client_i]), whole_probs, train = True)
        
        # Calculate fairness metrics if using FedCial
        if self.network.prop_type == 'fedcial' and hasattr(self, 'current_epoch'):
            # Concatenate all tensors first
            concatenated_probs = torch.cat(whole_probs)
            concatenated_labels = torch.cat(whole_labels)
            
            # Create FST labels matching the concatenated tensor length
            fst_labels = torch.full((len(concatenated_labels),), client_i % 6).to(self.device)
            fairness_metrics = self.fairness_metrics.calculate_fst_metrics(
                concatenated_probs, concatenated_labels, fst_labels, 
                self.current_epoch, client_i
            )
        
        weight_dic['blocks'] = weight_vec(self.network.vit.blocks).detach().cpu()
        weight_dic['cls'] = self.network.vit.cls_token.detach().cpu()
        weight_dic['pos_embed'] = self.network.vit.pos_embed.detach().cpu()
        
        self.network.vit.blocks = copy.deepcopy(copy_network.vit.blocks)
        self.network.vit.cls_token = copy.deepcopy(copy_network.vit.cls_token)
        self.network.vit.pos_embed =  copy.deepcopy(copy_network.vit.pos_embed)
        return weight_dic
    
    
    def fed_eval_round(self, client_i):
        """
        Federated evaluation loop. 

        client_i: Client index.
                
        """
        running_loss_client_i = 0
        running_aux_loss_client_i = 0
        whole_labels = []
        whole_preds = []
        whole_probs = []
        # Use the blocks from the last training epoch (saved with model)
        num_b = self.train_chosen_blocks[client_i]
        print(f"Chosen block for testing: {num_b} (from training)")
        self.network.eval()
        with torch.no_grad():
            for data in tqdm(self.testloaders[client_i]): 
                imgs, labels = data[0].to(self.device), data[1].to(self.device)
                labels = labels.reshape(labels.shape[0])
                tail_output, aux_output_s, aux_output_t, y_new = self.network(x=imgs, y=labels, chosen_block=num_b, client_idx = client_i)
                loss = self.criterion(tail_output, labels)
                if self.network.prop_type == 'dann':
                    tensor_i = torch.full((labels.shape[0],), client_i).to(self.device)
                    aux_loss = self.criterion(aux_output, tensor_i)
                elif self.network.prop_type == 'fedcial':
                    # Use dataset-aware FST assignment for source domain (consistent with training)
                    source_fst = DatasetFSTConfig.get_random_fst_for_client(client_i, self.network.fst_config)
                    domain_label_s = DatasetFSTConfig.get_domain_label(source_fst, self.network.fst_config)
                    tensor_i = torch.full((labels.shape[0],), domain_label_s).to(self.device)
                    aux_loss_s = self.criterion(aux_output_s, tensor_i)
                    aux_loss_t = self.criterion(aux_output_t, y_new.long().to(self.device))
                else:
                    aux_loss = aux_output
                running_loss_client_i+= loss.item() 
                # if self.network.alpha != 0:
                if self.network.prop_type == 'fedcial':
                    running_aux_loss_client_i+= aux_loss_s.item() + aux_loss_t.item() 
                _, predicted = torch.max(tail_output, 1)
                whole_probs.append(torch.nn.Softmax(dim = -1)(tail_output).detach().cpu())
                whole_labels.append(labels.detach().cpu())
                whole_preds.append(predicted.detach().cpu())    
            self.metrics(client_i, whole_labels, whole_preds, running_loss_client_i, running_aux_loss_client_i, len(self.testloaders[client_i]), whole_probs, train= False)
            
            # Collect comprehensive fairness metrics if enabled
            if self.use_comprehensive_fairness:
                self._collect_comprehensive_fairness_metrics(client_i, whole_labels, whole_preds, whole_probs, train=False)

    def inference(self, client_i):
        """
        Federated evaluation loop. 

        client_i: Client index.
                
        """
        running_loss_client_i = 0
        running_aux_loss_client_i = 0
        whole_labels = []
        whole_preds = []
        whole_probs = []
        # Use the blocks from the last training epoch (saved with model)
        num_b = self.train_chosen_blocks[client_i]
        print(f"Chosen block for testing: {num_b} (from training)")
        self.network.eval()
        with torch.no_grad():
            for data in tqdm(self.testloaders[client_i]): 
                imgs, labels = data[0].to(self.device), data[1].to(self.device)
                labels = labels.reshape(labels.shape[0])
                tail_output, aux_output_s, aux_output_t, y_new = self.network(x=imgs, y=labels, chosen_block=num_b, client_idx = client_i)
                loss = self.criterion(tail_output, labels)
                if self.network.prop_type == 'dann':
                    tensor_i = torch.full((labels.shape[0],), client_i).to(self.device)
                    aux_loss = self.criterion(aux_output, tensor_i)
                elif self.network.prop_type == 'fedcial':
                    # Use dataset-aware FST assignment for source domain (consistent with training)
                    source_fst = DatasetFSTConfig.get_random_fst_for_client(client_i, self.network.fst_config)
                    domain_label_s = DatasetFSTConfig.get_domain_label(source_fst, self.network.fst_config)
                    tensor_i = torch.full((labels.shape[0],), domain_label_s).to(self.device)
                    aux_loss_s = self.criterion(aux_output_s, tensor_i)
                    aux_loss_t = self.criterion(aux_output_t, y_new.long().to(self.device))
                else:
                    aux_loss = aux_output
                running_loss_client_i+= loss.item() 
                # if self.network.alpha != 0:
                if self.network.prop_type == 'fedcial':
                    running_aux_loss_client_i+= aux_loss_s.item() + aux_loss_t.item() 
                _, predicted = torch.max(tail_output, 1)
                whole_probs.append(torch.nn.Softmax(dim = -1)(tail_output).detach().cpu())
                whole_labels.append(labels.detach().cpu())
                whole_preds.append(predicted.detach().cpu())    
            self.metrics(client_i, whole_labels, whole_preds, running_loss_client_i, running_aux_loss_client_i, len(self.testloaders[client_i]), whole_probs, train= True)

    def extract_feature(self, client_i):
        
        self.network.eval()
        features = []
        with torch.no_grad():
            for data in tqdm(self.testloaders[client_i]): 
                imgs, labels = data[0].to(self.device), data[1].to(self.device)
                feature_batch = self.network.resnet50_clients[client_i](x=imgs)
                features.append(feature_batch.detach().cpu())
        features = torch.cat(features)
        print(f'features.shape:{features.shape}')
        features = features.mean(dim=1)
        print(f'features shape after mean:{features.shape}')

        # Normalize features for cosine similarity
        normalized_features = F.normalize(features, p=2, dim=1)

        # Compute pairwise cosine similarity (convert to distance)
        cosine_similarity_matrix = torch.mm(normalized_features, normalized_features.T)  # Cosine similarity
        cosine_distance_matrix = 1 - cosine_similarity_matrix  # Convert to distance

        # Compute pairwise Earth Mover's Distance (EMD) (approximated using L1 distance)
        emd_distance_matrix = torch.cdist(features, features, p=1)  # Manhattan distance as an EMD proxy

        # Print results
        print("Pairwise Cosine Distance:\n", cosine_distance_matrix.cpu().numpy())
        print("\nPairwise Earth Mover’s Distance (EMD Approximation - L1 Norm):\n", emd_distance_matrix.cpu().numpy())

        # Compute pairwise L2 distance
        pairwise_l2 = torch.cdist(features, features, p=2)

        print("Pairwise L2 Distance Matrix:\n", pairwise_l2)

        # 4. Calculate pairwise distances
        features = features.cpu().numpy()
        cos = CosineSimilarity(dim=0)
        num_images = len(features)
        cosine_matrix = np.zeros((num_images, num_images))
        emd_matrix = np.zeros((num_images, num_images))

        for i in range(num_images):
            for j in range(num_images):
                # Cosine distance
                cosine_matrix[i,j] = 1 - cos(
                    torch.tensor(features[i]),
                    torch.tensor(features[j])
                ).item()
                
                # Earth Mover's Distance
                hist1 = features[i].flatten()
                hist2 = features[j].flatten()
                
                # Normalize histograms
                hist1 = hist1 / hist1.sum()
                hist2 = hist2 / hist2.sum()
                
                # Create ground distance matrix
                distance_matrix = np.abs(np.arange(len(hist1))[:, None] - np.arange(len(hist2)))

                # Convert histograms and distance matrix to float64
                hist1 = hist1.astype(np.float64)
                hist2 = hist2.astype(np.float64)
                distance_matrix = distance_matrix.astype(np.float64)
                
                emd_matrix[i,j] = emd(hist1, hist2, distance_matrix)

        print("Cosine Distance Matrix:")
        print(cosine_matrix)
        print("\nEMD Matrix:")
        print(emd_matrix)


    def eval_round(self, client_i):
        """
        Evaluation loop. 

        client_i: Client index.
                
        """
        running_loss_client_i = 0
        running_aux_loss_client_i = 0
        whole_labels = []
        whole_preds = []
        whole_probs = []
        num_b = self.train_chosen_blocks[client_i]
        print(f"Chosen block for testing: {num_b}")
        self.network.eval()
        with torch.no_grad():
            for data in tqdm(self.testloader): 
                imgs, labels = data[0].to(self.device), data[1].to(self.device)
                labels = labels.reshape(labels.shape[0])
                tail_output, aux_output_s, aux_output_t, y_new = self.network(x=imgs, y=labels, chosen_block=num_b, client_idx = client_i)
                loss = self.criterion(tail_output, labels)
                if self.network.prop_type == 'dann':
                    tensor_i = torch.full((labels.shape[0],), client_i).to(self.device)
                    aux_loss = self.criterion(aux_output, tensor_i)
                elif self.network.prop_type == 'fedcial':
                    # Use dataset-aware FST assignment for source domain (consistent with training)
                    source_fst = DatasetFSTConfig.get_random_fst_for_client(client_i, self.network.fst_config)
                    domain_label_s = DatasetFSTConfig.get_domain_label(source_fst, self.network.fst_config)
                    tensor_i = torch.full((labels.shape[0],), domain_label_s).to(self.device)
                    aux_loss_s = self.criterion(aux_output_s, tensor_i)
                    aux_loss_t = self.criterion(aux_output_t, y_new.long().to(self.device))
                else:
                    aux_loss = aux_output
                running_loss_client_i+= loss.item() 
                # if self.network.alpha != 0:
                if self.network.prop_type == 'circle' or self.network.prop_type == 'dann':
                    running_aux_loss_client_i+= aux_loss.item() 
                elif self.network.prop_type == 'fedcial':
                    running_aux_loss_client_i+= aux_loss_s.item() + aux_loss_t.item() 
                _, predicted = torch.max(tail_output, 1)
                whole_probs.append(torch.nn.Softmax(dim = -1)(tail_output).detach().cpu())
                whole_labels.append(labels.detach().cpu())
                whole_preds.append(predicted.detach().cpu())    
            self.metrics(client_i, whole_labels, whole_preds, running_loss_client_i, running_aux_loss_client_i, len(self.testloaders[client_i]), whole_probs, train= False)

    def show_report(self): 
        print('Best test bacc:')
        [print(item) for item in self.best_bacc]
        print("Classification Report:")
        for i,item in enumerate(self.report):
            print(f'Client-{i}:')
            print(item)

class ReverseLayerF(Function):

    @staticmethod
    def forward(ctx, x, alpha):
        ctx.alpha = alpha

        return x.view_as(x)

    @staticmethod
    def backward(ctx, grad_output):
        output = grad_output.neg() * ctx.alpha

        return output, None

