"""
Dataset-specific Fitzpatrick Skin Type (FST) configuration
Handles different FST labeling systems for different datasets
"""

class DatasetFSTConfig:
    """
    Configuration class for different dataset FST systems
    """
    
    # DDI Dataset: 3 labels (combines FST pairs)
    DDI_FST_MAPPING = {
        0: [0, 1],  # DDI Label 0 = FST I-II (Light)
        1: [2, 3],  # DDI Label 1 = FST III-IV (Medium) 
        2: [4, 5]   # DDI Label 2 = FST V-VI (Dark)
    }
    
    # Fitzpatrick17k Dataset: 6 labels (full FST spectrum)
    FITZPATRICK17K_FST_MAPPING = {
        0: [0],  # FST I
        1: [1],  # FST II
        2: [2],  # FST III
        3: [3],  # FST IV
        4: [4],  # FST V
        5: [5]   # FST VI
    }
    
    # Standard FST LAB values (from your current implementation)
    FST_LAB_VALUES = {
        0: (234, 130, 136),  # FST I-II
        1: (217, 133, 138),  # FST II-III
        2: (199, 136, 143),  # FST III-IV
        3: (179, 143, 153),  # FST IV-V
        4: (160, 148, 163),  # FST V-VI
        5: (140, 153, 173)   # FST VI
    }
    
    @classmethod
    def get_dataset_config(cls, dataset_name, num_clients):
        """
        Get FST configuration based on dataset and number of clients
        
        Args:
            dataset_name: Name of the dataset ('other' for both DDI and Fitzpatrick17k, etc.)
            num_clients: Number of clients (3 for DDI, 6 for Fitzpatrick17k)
            
        Returns:
            dict: Configuration for the dataset
        """
        if dataset_name == 'other' and num_clients == 3:
            # DDI dataset with 3 clients (uses 'other' dataset_name)
            return {
                'fst_system': 'ddi',
                'num_fst_labels': 3,
                'fst_mapping': cls.DDI_FST_MAPPING,
                'client_to_fst': {
                    0: [0, 1],  # Client 0: DDI Label 0 (FST I-II)
                    1: [2, 3],  # Client 1: DDI Label 1 (FST III-IV)
                    2: [4, 5]   # Client 2: DDI Label 2 (FST V-VI)
                },
                'domain_classifier_output_size': 3
            }
        elif dataset_name == 'other' and num_clients == 6:
            # Fitzpatrick17k dataset with 6 clients (uses 'other' dataset_name)
            return {
                'fst_system': 'fitzpatrick17k',
                'num_fst_labels': 6,
                'fst_mapping': cls.FITZPATRICK17K_FST_MAPPING,
                'client_to_fst': {
                    0: [0],  # Client 0: FST I
                    1: [1],  # Client 1: FST II
                    2: [2],  # Client 2: FST III
                    3: [3],  # Client 3: FST IV
                    4: [4],  # Client 4: FST V
                    5: [5]   # Client 5: FST VI
                },
                'domain_classifier_output_size': 6
            }
        elif dataset_name == 'isic2019':
            # ISIC2019 dataset (always 6 clients)
            return {
                'fst_system': 'isic2019',
                'num_fst_labels': 6,
                'fst_mapping': cls.FITZPATRICK17K_FST_MAPPING,
                'client_to_fst': {
                    0: [0],  # Client 0: FST I
                    1: [1],  # Client 1: FST II
                    2: [2],  # Client 2: FST III
                    3: [3],  # Client 3: FST IV
                    4: [4],  # Client 4: FST V
                    5: [5]   # Client 5: FST VI
                },
                'domain_classifier_output_size': 6
            }
        else:
            # Default configuration (fallback to 6 FST)
            return {
                'fst_system': 'default',
                'num_fst_labels': 6,
                'fst_mapping': cls.FITZPATRICK17K_FST_MAPPING,
                'client_to_fst': {i: [i] for i in range(min(num_clients, 6))},
                'domain_classifier_output_size': min(num_clients, 6)
            }
    
    @classmethod
    def get_client_fst_assignment(cls, client_idx, config):
        """
        Get FST assignment for a specific client
        
        Args:
            client_idx: Index of the client
            config: Dataset configuration
            
        Returns:
            list: List of FST indices for this client
        """
        return config['client_to_fst'].get(client_idx, [client_idx % config['num_fst_labels']])
    
    @classmethod
    def get_random_fst_for_client(cls, client_idx, config):
        """
        Get a random FST assignment for a client (for training)
        
        Args:
            client_idx: Index of the client
            config: Dataset configuration
            
        Returns:
            int: Random FST index for this client
        """
        import random
        client_fsts = cls.get_client_fst_assignment(client_idx, config)
        return random.choice(client_fsts)
    
    @classmethod
    def get_target_fst_for_transformation(cls, source_fst, config):
        """
        Get target FST for domain transformation
        
        Args:
            source_fst: Source FST index
            config: Dataset configuration
            
        Returns:
            int: Target FST index for transformation
        """
        import random
        
        if config['fst_system'] == 'ddi':
            # For DDI: transform to opposite end of spectrum
            if source_fst in [0, 1]:  # Light to dark
                return random.choice([4, 5])
            else:  # Dark to light
                return random.choice([0, 1])
        else:
            # For Fitzpatrick17k: transform to opposite end
            if source_fst <= 2:  # Light to dark
                return random.choice([4, 5])
            else:  # Dark to light
                return random.choice([0, 1])
    
    @classmethod
    def get_domain_label(cls, fst_idx, config):
        """
        Get domain label for FST index
        
        Args:
            fst_idx: FST index
            config: Dataset configuration
            
        Returns:
            int: Domain label
        """
        if config['fst_system'] == 'ddi':
            # For DDI: map FST to DDI label
            for ddi_label, fst_list in config['fst_mapping'].items():
                if fst_idx in fst_list:
                    return ddi_label
            return fst_idx % 3  # Fallback
        else:
            # For Fitzpatrick17k: use FST directly
            return fst_idx % config['num_fst_labels']
    
    @classmethod
    def print_config_summary(cls, config):
        """
        Print a summary of the FST configuration
        
        Args:
            config: Dataset configuration
        """
        print(f"=== FST Configuration Summary ===")
        print(f"FST System: {config['fst_system']}")
        print(f"Number of FST Labels: {config['num_fst_labels']}")
        print(f"Domain Classifier Output Size: {config['domain_classifier_output_size']}")
        print(f"Client to FST Mapping:")
        for client, fsts in config['client_to_fst'].items():
            print(f"  Client {client}: FST {fsts}")
        print("=" * 35)


# Example usage and testing
if __name__ == "__main__":
    # Test DDI configuration
    print("Testing DDI Configuration (3 clients):")
    ddi_config = DatasetFSTConfig.get_dataset_config('other', 3)
    DatasetFSTConfig.print_config_summary(ddi_config)
    
    # Test client assignments
    for client in range(3):
        fst = DatasetFSTConfig.get_random_fst_for_client(client, ddi_config)
        domain_label = DatasetFSTConfig.get_domain_label(fst, ddi_config)
        print(f"Client {client}: FST {fst} -> Domain Label {domain_label}")
    
    print("\n" + "="*50 + "\n")
    
    # Test Fitzpatrick17k configuration
    print("Testing Fitzpatrick17k Configuration (6 clients):")
    f17k_config = DatasetFSTConfig.get_dataset_config('other', 6)
    DatasetFSTConfig.print_config_summary(f17k_config)
    
    # Test client assignments
    for client in range(6):
        fst = DatasetFSTConfig.get_random_fst_for_client(client, f17k_config)
        domain_label = DatasetFSTConfig.get_domain_label(fst, f17k_config)
        print(f"Client {client}: FST {fst} -> Domain Label {domain_label}")
